"""FastAPI REST + Server-Sent Events (SSE) API for fraud-stream-triage."""

from __future__ import annotations

import asyncio
import json
import secrets
from datetime import UTC, datetime
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from fraud_stream_triage import __version__
from fraud_stream_triage.config import Settings
from fraud_stream_triage.engine import FraudStreamProcessor
from fraud_stream_triage.features import TransactionEvent
from fraud_stream_triage.store import ResolutionStatus
from fraud_stream_triage.stream import AttackScenario, generate_stream_batch, iter_async_stream


class TransactionRequest(BaseModel):
    """Inbound real-time transaction payload."""

    tx_id: str = Field(..., min_length=1, max_length=64)
    account_id: str = Field(..., min_length=1, max_length=64)
    merchant_category: str = Field(..., min_length=1, max_length=64)
    country: str = Field(default="TH", min_length=2, max_length=8)
    device_id: str = Field(..., min_length=1, max_length=64)
    amount_thb: float = Field(..., gt=0)
    timestamp: datetime | None = None


class SimulateStreamRequest(BaseModel):
    """Simulation request to inject streaming traffic and attack scenarios."""

    num_events: int = Field(default=25, ge=5, le=200)
    attack_scenario: AttackScenario = "VELOCITY_BURST"


class ResolveCaseRequest(BaseModel):
    """Human-in-the-Loop analyst resolution payload."""

    status: ResolutionStatus
    note: str = Field(default="", max_length=500)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the Fraud Stream Triage FastAPI app."""
    resolved = settings or Settings.from_env()
    processor = FraudStreamProcessor(resolved)

    app = FastAPI(
        title="Fraud Stream Triage API",
        description="Real-time sliding-window fraud scoring, SSE streaming, and AI incident triage.",
        version=__version__,
    )
    app.state.processor = processor

    def require_token(
        authorization: str | None = Header(default=None),
        x_api_token: str | None = Header(default=None),
    ) -> None:
        """Optional bearer-token guard: enforced only when FRAUD_API_TOKEN is configured."""
        expected = resolved.api_token
        if not expected:
            return
        supplied = x_api_token
        if authorization and authorization.lower().startswith("bearer "):
            supplied = authorization[7:].strip()
        if not supplied or not secrets.compare_digest(supplied.encode(), expected.encode()):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing or invalid API token.",
                headers={"WWW-Authenticate": "Bearer"},
            )

    protected = [Depends(require_token)]

    @app.get("/health", tags=["system"])
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "model_metrics": processor.model_metrics,
        }

    @app.post("/v1/score", tags=["scoring"], dependencies=protected)
    def score_transaction(payload: TransactionRequest) -> dict[str, Any]:
        ts = payload.timestamp or datetime.now(UTC)
        res = processor.process_event(
            TransactionEvent(
                tx_id=payload.tx_id,
                account_id=payload.account_id,
                merchant_category=payload.merchant_category,
                country=payload.country,
                device_id=payload.device_id,
                amount_thb=payload.amount_thb,
                timestamp=ts,
            )
        )
        return {
            "tx_id": res.event.tx_id,
            "decision": res.risk.decision,
            "risk_score": res.risk.risk_score,
            "ml_probability": res.risk.ml_probability,
            "reason_codes": list(res.risk.reason_codes),
            "recommended_action": res.triage.recommended_action,
            "triage_summary": res.triage.summary,
            "scoring_latency_ms": res.scoring_latency_ms,
            "total_latency_ms": res.total_latency_ms,
        }

    @app.post("/v1/stream/simulate", tags=["streaming"], dependencies=protected)
    def simulate_stream(payload: SimulateStreamRequest) -> dict[str, Any]:
        batch = generate_stream_batch(
            num_events=payload.num_events,
            attack_scenario=payload.attack_scenario,
        )
        # Simulated events carry a fixed synthetic clock; isolate them from live feature state.
        sim_engine = processor.new_simulation_engine()
        results = [processor.process_event(ev, feature_engine=sim_engine) for ev in batch]
        escalated = [r for r in results if r.risk.decision in ("REVIEW", "BLOCK")]
        return {
            "processed": len(results),
            "attack_scenario": payload.attack_scenario,
            "escalated_count": len(escalated),
            "blocked_count": sum(1 for r in results if r.risk.decision == "BLOCK"),
            "avg_scoring_latency_ms": round(sum(r.scoring_latency_ms for r in results) / len(results), 3),
            "avg_total_latency_ms": round(sum(r.total_latency_ms for r in results) / len(results), 3),
        }

    @app.get("/v1/stream/sse", tags=["streaming"], dependencies=protected)
    async def stream_sse(num_events: int = 12, attack_scenario: AttackScenario = "GEO_HOP") -> StreamingResponse:
        batch = generate_stream_batch(num_events=max(1, min(num_events, 50)), attack_scenario=attack_scenario)
        sim_engine = processor.new_simulation_engine()

        async def event_generator():
            async for ev in iter_async_stream(batch, interval_seconds=0.02):
                # Scoring may call Gemini and SQLite (blocking I/O): keep it off the event loop.
                scored = await asyncio.to_thread(processor.process_event, ev, feature_engine=sim_engine)
                data = json.dumps(
                    {
                        "tx_id": scored.event.tx_id,
                        "account_id": scored.event.account_id,
                        "amount_thb": scored.event.amount_thb,
                        "decision": scored.risk.decision,
                        "risk_score": scored.risk.risk_score,
                        "reason_codes": list(scored.risk.reason_codes),
                    }
                )
                yield f"data: {data}\n\n"

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    @app.get("/v1/cases", tags=["triage"], dependencies=protected)
    def list_cases(status_filter: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        return processor.store.list_cases(status_filter=status_filter, limit=limit)

    @app.post("/v1/cases/{tx_id}/resolve", tags=["triage"], dependencies=protected)
    def resolve_case(tx_id: str, payload: ResolveCaseRequest) -> dict[str, str]:
        ok = processor.store.resolve_case(tx_id, payload.status, note=payload.note)
        if not ok:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Case '{tx_id}' not found.")
        return {"tx_id": tx_id, "status": payload.status}

    @app.get("/v1/metrics", tags=["observability"])
    def metrics() -> dict[str, Any]:
        return {
            **processor.store.summary_metrics(),
            "model_metrics": processor.model_metrics,
        }

    return app


app = create_app()
