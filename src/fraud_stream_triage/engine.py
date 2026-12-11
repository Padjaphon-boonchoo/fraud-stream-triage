"""Real-time fraud scoring and incident triage orchestrator."""

from __future__ import annotations

import time
from dataclasses import dataclass

from fraud_stream_triage.config import Settings
from fraud_stream_triage.features import SlidingWindowFeatureEngine, StreamingFeatureVector, TransactionEvent
from fraud_stream_triage.scorer import FraudRiskScorer, RiskScore
from fraud_stream_triage.store import FraudCaseStore, StoredEvent
from fraud_stream_triage.triage import IncidentTriageService, TriageReport


@dataclass(frozen=True)
class ProcessedTransaction:
    """Full scoring and optional triage output for a single transaction event."""

    event: TransactionEvent
    features: StreamingFeatureVector
    risk: RiskScore
    triage: TriageReport
    latency_ms: float


class FraudStreamProcessor:
    """Coordinates sliding-window feature extraction, ML/rule scoring, triage, and persistence."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._features = SlidingWindowFeatureEngine()
        self._scorer = FraudRiskScorer(
            review_threshold=settings.review_threshold,
            block_threshold=settings.block_threshold,
        )
        self._triage = IncidentTriageService(
            gemini_api_key=settings.gemini_api_key,
            gemini_model=settings.gemini_model,
        )
        self._store = FraudCaseStore(settings.db_path)

    @property
    def store(self) -> FraudCaseStore:
        """Expose persistent SQLite store."""
        return self._store

    @property
    def model_metrics(self) -> dict[str, float | int]:
        """Expose validation ROC-AUC, precision, and recall of the fitted ML scorer."""
        return self._scorer.validation_metrics

    def process_event(self, event: TransactionEvent) -> ProcessedTransaction:
        """Score a single transaction in real time and escalate REVIEW/BLOCK cases."""
        start = time.perf_counter()
        feats = self._features.extract_and_update(event)
        risk = self._scorer.score(feats)
        triage = self._triage.generate_triage(event, feats, risk)
        latency_ms = round((time.perf_counter() - start) * 1000, 3)

        self._store.record_event(
            StoredEvent(
                tx_id=event.tx_id,
                account_id=event.account_id,
                merchant_category=event.merchant_category,
                country=event.country,
                device_id=event.device_id,
                amount_thb=event.amount_thb,
                event_ts=event.timestamp.isoformat(),
                risk_score=risk.risk_score,
                ml_probability=risk.ml_probability,
                decision=risk.decision,
                reason_codes=risk.reason_codes,
                latency_ms=latency_ms,
            ),
            recommended_action=triage.recommended_action,
            triage_summary=triage.summary,
        )

        return ProcessedTransaction(
            event=event,
            features=feats,
            risk=risk,
            triage=triage,
            latency_ms=latency_ms,
        )
