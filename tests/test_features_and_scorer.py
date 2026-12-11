"""Unit tests for streaming sliding-window features and ML/rule risk scorer."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from fraud_stream_triage.features import SlidingWindowFeatureEngine, TransactionEvent
from fraud_stream_triage.scorer import FraudRiskScorer


def test_sliding_window_velocity_and_geo_hop_detection() -> None:
    engine = SlidingWindowFeatureEngine()
    t0 = datetime(2026, 12, 11, 10, 0, tzinfo=UTC)

    # Establish baseline transactions on TH primary device
    for i in range(4):
        feats = engine.extract_and_update(
            TransactionEvent(
                tx_id=f"TX-{i}",
                account_id="ACC-1",
                merchant_category="GROCERIES",
                country="TH",
                device_id="DEV-HOME",
                amount_thb=500.0 + i * 20,
                timestamp=t0 + timedelta(minutes=i * 20),
            )
        )
    assert feats.is_new_device == 0
    assert feats.is_geo_velocity_anomaly == 0

    # Geo-hop + new device + amount spike 5 minutes later
    attack = engine.extract_and_update(
        TransactionEvent(
            tx_id="TX-GEO",
            account_id="ACC-1",
            merchant_category="CRYPTO",
            country="GB",
            device_id="DEV-NEW",
            amount_thb=25000.0,
            timestamp=t0 + timedelta(minutes=65),
        )
    )
    assert attack.is_new_device == 1
    assert attack.is_geo_velocity_anomaly == 1
    assert attack.is_high_risk_mcc == 1
    assert attack.amount_zscore > 5.0

    scorer = FraudRiskScorer()
    risk = scorer.score(attack)
    assert risk.decision == "BLOCK"
    assert "GEO_VELOCITY_HOP" in risk.reason_codes
    assert scorer.validation_metrics["roc_auc"] >= 0.95


def test_benign_baseline_transaction_is_allowed() -> None:
    engine = SlidingWindowFeatureEngine()
    scorer = FraudRiskScorer()
    t0 = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)

    feats = engine.extract_and_update(
        TransactionEvent(
            tx_id="TX-SAFE",
            account_id="ACC-2",
            merchant_category="DINING",
            country="TH",
            device_id="DEV-2",
            amount_thb=350.0,
            timestamp=t0,
        )
    )
    risk = scorer.score(feats)
    assert risk.decision == "ALLOW"
