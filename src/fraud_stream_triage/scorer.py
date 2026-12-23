"""Hybrid ML + deterministic guardrail fraud risk scorer."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Literal

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from fraud_stream_triage.features import FEATURE_NAMES, StreamingFeatureVector

Decision = Literal["ALLOW", "REVIEW", "BLOCK"]


@dataclass(frozen=True)
class RiskScore:
    """Fraud risk score (ML probability + policy boost), decision, and top feature reasons.

    ``ml_probability`` is the raw (uncalibrated) LogisticRegression output.
    """

    risk_score: float
    ml_probability: float
    decision: Decision
    reason_codes: tuple[str, ...]


def _generate_training_data(n_samples: int = 1600, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Generate a deterministic, synthetic labeled streaming-feature dataset for model fitting."""
    rng = random.Random(seed)
    rows: list[list[float]] = []
    labels: list[int] = []

    for idx in range(n_samples):
        is_fraud = idx % 5 == 0  # 20% fraud prevalence
        if not is_fraud:
            tx_5m = rng.choice([1, 1, 1, 2])
            sum_1h = round(rng.uniform(150.0, 5200.0), 2)
            zscore = round(rng.gauss(0.0, 0.8), 3)
            new_dev = 1 if rng.random() < 0.05 else 0
            geo_anom = 0
            night = 1 if rng.random() < 0.07 else 0
            high_mcc = 1 if rng.random() < 0.04 else 0
            labels.append(0)
        else:
            pattern = idx % 3
            if pattern == 0:  # Velocity burst
                tx_5m = rng.randint(4, 9)
                sum_1h = round(rng.uniform(4500.0, 22000.0), 2)
                zscore = round(rng.uniform(0.5, 3.0), 3)
                new_dev = 1 if rng.random() < 0.6 else 0
                geo_anom = 0
                night = 1 if rng.random() < 0.45 else 0
                high_mcc = 1 if rng.random() < 0.5 else 0
            elif pattern == 1:  # Impossible geo-hop
                tx_5m = rng.randint(1, 3)
                sum_1h = round(rng.uniform(3000.0, 28000.0), 2)
                zscore = round(rng.uniform(1.2, 4.5), 3)
                new_dev = 1
                geo_anom = 1
                night = 1 if rng.random() < 0.5 else 0
                high_mcc = 1 if rng.random() < 0.6 else 0
            else:  # Amount spike + new device + high-risk MCC
                tx_5m = rng.randint(2, 4)
                sum_1h = round(rng.uniform(12000.0, 65000.0), 2)
                zscore = round(rng.uniform(3.2, 8.5), 3)
                new_dev = 1
                geo_anom = 0
                night = 1 if rng.random() < 0.55 else 0
                high_mcc = 1
            labels.append(1)

        rows.append([float(tx_5m), sum_1h, zscore, float(new_dev), float(geo_anom), float(night), float(high_mcc)])

    return np.asarray(rows, dtype=np.float64), np.asarray(labels, dtype=np.int64)


class FraudRiskScorer:
    """StandardScaler + LogisticRegression scorer combined with policy guardrails.

    The model is fitted on synthetic, near-separable data, so its validation metrics are a
    pipeline sanity check only and say nothing about real-world fraud detection quality.
    """

    def __init__(self, *, review_threshold: float = 0.45, block_threshold: float = 0.78) -> None:
        self._review_threshold = review_threshold
        self._block_threshold = block_threshold

        X, y = _generate_training_data(n_samples=1800, seed=42)
        split = int(0.75 * len(X))
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]

        self._pipeline: Pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=500, random_state=42)),
            ]
        )
        self._pipeline.fit(X_train, y_train)

        test_probs = self._pipeline.predict_proba(X_test)[:, 1]
        test_preds = (test_probs >= review_threshold).astype(int)
        self.validation_metrics = {
            "roc_auc": round(float(roc_auc_score(y_test, test_probs)), 4),
            "precision_at_review": round(float(precision_score(y_test, test_preds, zero_division=0)), 4),
            "recall_at_review": round(float(recall_score(y_test, test_preds, zero_division=0)), 4),
            "train_samples": split,
            "test_samples": len(X_test),
        }

    def score(self, features: StreamingFeatureVector) -> RiskScore:
        """Score a transaction feature vector and assign ALLOW / REVIEW / BLOCK."""
        arr = np.asarray([features.as_array()], dtype=np.float64)
        ml_prob = float(self._pipeline.predict_proba(arr)[0, 1])

        reasons: list[str] = []
        if features.is_geo_velocity_anomaly:
            reasons.append("GEO_VELOCITY_HOP")
        if features.tx_count_5m >= 4:
            reasons.append("HIGH_5M_VELOCITY")
        if features.amount_zscore >= 2.5:
            reasons.append("AMOUNT_SPIKE_ZSCORE")
        if features.is_new_device:
            reasons.append("UNSEEN_DEVICE")
        if features.is_high_risk_mcc:
            reasons.append("HIGH_RISK_MCC")
        if features.is_night_tx:
            reasons.append("OFF_HOURS_TX")

        # Hard policy boost when multiple critical signals co-occur
        boost = 0.0
        if features.is_geo_velocity_anomaly and features.is_new_device:
            boost += 0.22
        if features.tx_count_5m >= 5:
            boost += 0.18
        if features.amount_zscore >= 4.0 and features.is_high_risk_mcc:
            boost += 0.15

        risk_score = round(min(0.99, max(0.01, ml_prob + boost)), 4)

        if risk_score >= self._block_threshold:
            decision: Decision = "BLOCK"
        elif risk_score >= self._review_threshold:
            decision = "REVIEW"
        else:
            decision = "ALLOW"

        if not reasons:
            reasons.append(f"BASELINE_{FEATURE_NAMES[0].upper()}_NORMAL")

        return RiskScore(
            risk_score=risk_score,
            ml_probability=round(ml_prob, 4),
            decision=decision,
            reason_codes=tuple(reasons),
        )
