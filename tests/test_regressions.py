"""Regression tests for review findings (leakage, windows, triage I/O, latency, auth, caching)."""

from __future__ import annotations

import asyncio
import logging
import random
from datetime import UTC, datetime, timedelta
from pathlib import Path

from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from fraud_stream_triage import api as api_module
from fraud_stream_triage.api import create_app
from fraud_stream_triage.config import Settings
from fraud_stream_triage.engine import FraudStreamProcessor
from fraud_stream_triage.features import SlidingWindowFeatureEngine, StreamingFeatureVector, TransactionEvent
from fraud_stream_triage.scorer import RiskScore
from fraud_stream_triage.stream import generate_stream_batch
from fraud_stream_triage.triage import IncidentTriageService


def _event(i: int, ts: datetime, amount: float, account: str = "ACC-X") -> TransactionEvent:
    return TransactionEvent(
        tx_id=f"TX-{i}",
        account_id=account,
        merchant_category="GROCERIES",
        country="TH",
        device_id="DEV-1",
        amount_thb=amount,
        timestamp=ts,
    )


def test_running_window_aggregates_match_brute_force() -> None:
    """Incremental 5m count / 1h sum must equal a full rescan of history at every step."""
    rng = random.Random(7)
    engine = SlidingWindowFeatureEngine()
    ts = datetime(2026, 12, 11, 8, 0, tzinfo=UTC)
    history: list[tuple[datetime, float]] = []
    for i in range(400):
        ts = ts + timedelta(seconds=rng.choice([5, 30, 90, 400, 1800, 4000]))
        amount = round(rng.uniform(50.0, 5000.0), 2)
        feats = engine.extract_and_update(_event(i, ts, amount))
        expected_5m = sum(1 for t, _ in history if t >= ts - timedelta(minutes=5)) + 1
        expected_1h = round(sum(a for t, a in history if t >= ts - timedelta(hours=1)) + amount, 2)
        assert feats.tx_count_5m == expected_5m
        assert abs(feats.amount_sum_1h - expected_1h) < 0.011
        history.append((ts, amount))


def test_simulation_does_not_leak_into_live_scoring(tmp_path: Path) -> None:
    """Fixed-clock simulated history must not influence live /v1/score features."""
    app = create_app(Settings(db_path=tmp_path / "leak.db"))
    batch = generate_stream_batch(num_events=20, attack_scenario="GEO_HOP")
    last_sim_ts = batch[-1].timestamp
    with TestClient(app) as client:
        assert client.post("/v1/stream/simulate", json={"num_events": 20, "attack_scenario": "GEO_HOP"}).status_code
        # Same account, home country, 1 minute after the simulated GB hop.
        res = client.post(
            "/v1/score",
            json={
                "tx_id": "TX-LIVE-1",
                "account_id": "ACC-100",
                "merchant_category": "GROCERIES",
                "country": "TH",
                "device_id": "DEV-100-PRIMARY",
                "amount_thb": 300.0,
                "timestamp": (last_sim_ts + timedelta(minutes=1)).isoformat(),
            },
        )
    assert res.status_code == 200
    body = res.json()
    assert "GEO_VELOCITY_HOP" not in body["reason_codes"]
    assert body["decision"] == "ALLOW"


def test_repeated_simulations_are_independent(tmp_path: Path) -> None:
    processor = FraudStreamProcessor(Settings(db_path=tmp_path / "rep.db"))
    decisions = []
    for _ in range(2):
        engine = processor.new_simulation_engine()
        batch = generate_stream_batch(num_events=24, attack_scenario="VELOCITY_BURST")
        decisions.append([processor.process_event(ev, feature_engine=engine).risk.decision for ev in batch])
    assert decisions[0] == decisions[1]


def test_latency_reported_separately_for_scoring_and_triage(tmp_path: Path) -> None:
    class SlowClient:
        class models:  # noqa: N801 - mimic genai client shape
            @staticmethod
            def generate_content(**_kwargs):
                import time

                time.sleep(0.05)
                raise TimeoutError("simulated upstream timeout")

    processor = FraudStreamProcessor(Settings(db_path=tmp_path / "lat.db"))
    processor._triage = IncidentTriageService(client=SlowClient())
    engine = processor.new_simulation_engine()
    results = [
        processor.process_event(ev, feature_engine=engine)
        for ev in generate_stream_batch(num_events=10, attack_scenario="AMOUNT_SPIKE")
    ]
    escalated = [r for r in results if r.risk.decision != "ALLOW"]
    assert escalated
    for r in escalated:
        assert r.total_latency_ms >= 50.0
        assert r.scoring_latency_ms < r.total_latency_ms
        assert r.scoring_latency_ms < 50.0


def test_triage_failure_is_logged_and_falls_back(caplog) -> None:
    class BoomClient:
        class models:  # noqa: N801
            @staticmethod
            def generate_content(**_kwargs):
                raise RuntimeError("quota exceeded")

    service = IncidentTriageService(client=BoomClient())
    event = _event(1, datetime(2026, 12, 11, tzinfo=UTC), 9000.0)
    feats = StreamingFeatureVector(5, 9000.0, 4.0, 1, 0, 0, 1)
    risk = RiskScore(risk_score=0.9, ml_probability=0.8, decision="BLOCK", reason_codes=("HIGH_5M_VELOCITY",))
    with caplog.at_level(logging.WARNING, logger="fraud_stream_triage.triage"):
        report = service.generate_triage(event, feats, risk)
    assert report.mode == "offline"
    assert report.recommended_action == "FREEZE_CARD"
    assert any("quota exceeded" in rec.getMessage() for rec in caplog.records)


def test_gemini_client_gets_timeout() -> None:
    service = IncidentTriageService(gemini_api_key="synthetic-test-key", timeout_ms=1234)
    assert service._client._api_client._http_options.timeout == 1234


def test_sse_scores_off_event_loop(tmp_path: Path, monkeypatch) -> None:
    calls: list[str] = []
    real_to_thread = asyncio.to_thread

    async def tracking_to_thread(func, *args, **kwargs):
        calls.append(getattr(func, "__name__", "?"))
        return await real_to_thread(func, *args, **kwargs)

    monkeypatch.setattr(api_module.asyncio, "to_thread", tracking_to_thread)
    app = create_app(Settings(db_path=tmp_path / "sse.db"))
    with TestClient(app) as client:
        res = client.get("/v1/stream/sse", params={"num_events": 6, "attack_scenario": "GEO_HOP"})
    assert res.status_code == 200
    assert calls.count("process_event") == res.text.count("data:") == 6


def test_optional_api_token(tmp_path: Path) -> None:
    open_app = create_app(Settings(db_path=tmp_path / "open.db"))
    with TestClient(open_app) as client:
        assert client.get("/v1/cases").status_code == 200

    app = create_app(Settings(db_path=tmp_path / "auth.db", api_token="synthetic-token"))
    payload = {
        "tx_id": "TX-A",
        "account_id": "ACC-A",
        "merchant_category": "DINING",
        "device_id": "DEV-A",
        "amount_thb": 100.0,
    }
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.post("/v1/score", json=payload).status_code == 401
        assert client.post("/v1/cases/TX-A/resolve", json={"status": "FALSE_POSITIVE"}).status_code == 401
        assert client.get("/v1/cases", headers={"Authorization": "Bearer wrong"}).status_code == 401
        ok = client.post("/v1/score", json=payload, headers={"Authorization": "Bearer synthetic-token"})
        assert ok.status_code == 200
        assert client.get("/v1/cases", headers={"X-API-Token": "synthetic-token"}).status_code == 200


def test_streamlit_processor_built_once_across_reruns(tmp_path: Path, monkeypatch) -> None:
    from fraud_stream_triage import engine as engine_module

    built: list[int] = []
    real_cls = engine_module.FraudStreamProcessor

    class CountingProcessor(real_cls):
        def __init__(self, settings: Settings) -> None:
            built.append(1)
            super().__init__(settings)

    monkeypatch.setattr(engine_module, "FraudStreamProcessor", CountingProcessor)
    monkeypatch.setenv("FRAUD_DB_PATH", str(tmp_path / "cache.db"))
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=15)
    at.run()
    at.sidebar.button[0].click().run()
    at.run()
    assert not at.exception
    assert len(built) == 1
