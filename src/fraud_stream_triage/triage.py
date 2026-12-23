"""AI Incident Triage brief generator for high-risk fraud alerts."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Literal

from google import genai
from google.genai import types

from fraud_stream_triage.features import StreamingFeatureVector, TransactionEvent
from fraud_stream_triage.scorer import RiskScore

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_TIMEOUT_MS = 8_000

RecommendedAction = Literal["FREEZE_CARD", "STEP_UP_OTP", "MONITOR"]


@dataclass(frozen=True)
class TriageReport:
    """Structured incident triage output for fraud analysts."""

    recommended_action: RecommendedAction
    summary: str
    mode: str  # "gemini" | "offline"


class IncidentTriageService:
    """Generates concise analyst investigation briefs for REVIEW and BLOCK alerts."""

    def __init__(
        self,
        *,
        gemini_api_key: str | None = None,
        gemini_model: str = "gemini-2.5-flash",
        timeout_ms: int = DEFAULT_GEMINI_TIMEOUT_MS,
        client: Any | None = None,
    ) -> None:
        if client is not None:
            self._client = client
        elif gemini_api_key:
            # Bound every Gemini request so a slow upstream cannot stall the scoring path.
            self._client = genai.Client(
                api_key=gemini_api_key,
                http_options=types.HttpOptions(timeout=timeout_ms),
            )
        else:
            self._client = None
        self._model = gemini_model

    def generate_triage(
        self,
        event: TransactionEvent,
        features: StreamingFeatureVector,
        risk: RiskScore,
    ) -> TriageReport:
        """Create an actionable triage brief for an escalated transaction."""
        if risk.decision == "BLOCK":
            action: RecommendedAction = "FREEZE_CARD"
        elif risk.decision == "REVIEW":
            action = "STEP_UP_OTP"
        else:
            action = "MONITOR"

        if self._client is not None and risk.decision in ("BLOCK", "REVIEW"):
            try:
                payload = {
                    "tx_id": event.tx_id,
                    "account_id": event.account_id,
                    "amount_thb": event.amount_thb,
                    "country": event.country,
                    "mcc": event.merchant_category,
                    "risk_score": risk.risk_score,
                    "decision": risk.decision,
                    "reasons": list(risk.reason_codes),
                    "tx_count_5m": features.tx_count_5m,
                    "amount_zscore": features.amount_zscore,
                }
                prompt = (
                    "You are a senior fraud operations analyst. Write a 2-sentence incident triage brief "
                    f"explaining why this transaction triggered {risk.decision} and recommend {action}:\n"
                    f"{json.dumps(payload)}"
                )
                resp = self._client.models.generate_content(
                    model=self._model,
                    contents=prompt,
                    config=types.GenerateContentConfig(temperature=0.1),
                )
                text = (resp.text or "").strip()
                if text:
                    return TriageReport(recommended_action=action, summary=text, mode="gemini")
            except Exception as exc:  # network, quota, timeout, or SDK errors
                logger.warning(
                    "Gemini triage failed for tx %s (%s: %s); using offline brief.",
                    event.tx_id,
                    type(exc).__name__,
                    exc,
                )

        reasons_str = ", ".join(risk.reason_codes)
        summary = (
            f"[{risk.decision}] Account {event.account_id} tx {event.tx_id} "
            f"({event.amount_thb:,.2f} THB, {event.merchant_category}, {event.country}) "
            f"scored {risk.risk_score:.2f} (5m_vel={features.tx_count_5m}, z={features.amount_zscore}). "
            f"Signals: {reasons_str}. Recommended action: {action}."
        )
        return TriageReport(recommended_action=action, summary=summary, mode="offline")
