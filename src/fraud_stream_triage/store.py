"""SQLite persistence for scored streaming events and Human-in-the-Loop fraud cases."""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

ResolutionStatus = Literal["OPEN", "CONFIRM_FRAUD", "FALSE_POSITIVE"]


@dataclass(frozen=True)
class StoredEvent:
    """Scored transaction persisted in SQLite."""

    tx_id: str
    account_id: str
    merchant_category: str
    country: str
    device_id: str
    amount_thb: float
    event_ts: str
    risk_score: float
    ml_probability: float
    decision: str
    reason_codes: tuple[str, ...]
    latency_ms: float


class FraudCaseStore:
    """Persistent SQLite store for scored events and analyst review cases."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._db_path), timeout=5.0)
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS scored_events (
                    tx_id TEXT PRIMARY KEY,
                    account_id TEXT NOT NULL,
                    merchant_category TEXT NOT NULL,
                    country TEXT NOT NULL,
                    device_id TEXT NOT NULL,
                    amount_thb REAL NOT NULL,
                    event_ts TEXT NOT NULL,
                    risk_score REAL NOT NULL,
                    ml_probability REAL NOT NULL,
                    decision TEXT NOT NULL,
                    reason_codes_json TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS fraud_cases (
                    tx_id TEXT PRIMARY KEY,
                    account_id TEXT NOT NULL,
                    amount_thb REAL NOT NULL,
                    decision TEXT NOT NULL,
                    risk_score REAL NOT NULL,
                    recommended_action TEXT NOT NULL,
                    triage_summary TEXT NOT NULL,
                    status TEXT NOT NULL,
                    analyst_note TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )

    def record_event(
        self,
        event: StoredEvent,
        *,
        recommended_action: str | None = None,
        triage_summary: str | None = None,
    ) -> None:
        """Store a scored transaction and open an analyst case if REVIEW or BLOCK."""
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO scored_events (
                    tx_id, account_id, merchant_category, country, device_id,
                    amount_thb, event_ts, risk_score, ml_probability, decision,
                    reason_codes_json, latency_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.tx_id,
                    event.account_id,
                    event.merchant_category,
                    event.country,
                    event.device_id,
                    event.amount_thb,
                    event.event_ts,
                    event.risk_score,
                    event.ml_probability,
                    event.decision,
                    json.dumps(list(event.reason_codes)),
                    event.latency_ms,
                    now,
                ),
            )
            if event.decision in ("REVIEW", "BLOCK") and recommended_action and triage_summary:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO fraud_cases (
                        tx_id, account_id, amount_thb, decision, risk_score,
                        recommended_action, triage_summary, status, analyst_note, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'OPEN', '', ?)
                    """,
                    (
                        event.tx_id,
                        event.account_id,
                        event.amount_thb,
                        event.decision,
                        event.risk_score,
                        recommended_action,
                        triage_summary,
                        now,
                    ),
                )

    def resolve_case(self, tx_id: str, status: ResolutionStatus, note: str = "") -> bool:
        """Update Human-in-the-Loop case status; returns False if tx_id not found."""
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE fraud_cases SET status = ?, analyst_note = ?, updated_at = ? WHERE tx_id = ?",
                (status, note.strip(), time.time(), tx_id),
            )
            return cur.rowcount > 0

    def list_cases(self, status_filter: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        """List fraud triage cases ordered newest-first."""
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            if status_filter:
                rows = conn.execute(
                    "SELECT * FROM fraud_cases WHERE status = ? ORDER BY updated_at DESC LIMIT ?",
                    (status_filter, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM fraud_cases ORDER BY updated_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]

    def recent_events(self, limit: int = 100) -> list[dict[str, Any]]:
        """Fetch recent scored events."""
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM scored_events ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [{**dict(r), "reason_codes": json.loads(r["reason_codes_json"])} for r in rows]

    def summary_metrics(self) -> dict[str, Any]:
        """Compute aggregate scoring & case triage KPIs."""
        with self._connect() as conn:
            ev_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_events,
                    SUM(CASE WHEN decision = 'ALLOW' THEN 1 ELSE 0 END) AS allowed,
                    SUM(CASE WHEN decision = 'REVIEW' THEN 1 ELSE 0 END) AS reviewed,
                    SUM(CASE WHEN decision = 'BLOCK' THEN 1 ELSE 0 END) AS blocked,
                    COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms
                FROM scored_events
                """
            ).fetchone()
            open_cases = conn.execute("SELECT COUNT(*) FROM fraud_cases WHERE status = 'OPEN'").fetchone()[0]

        return {
            "total_events": int(ev_row[0] or 0),
            "allowed": int(ev_row[1] or 0),
            "reviewed": int(ev_row[2] or 0),
            "blocked": int(ev_row[3] or 0),
            "open_cases": int(open_cases or 0),
            "avg_scoring_latency_ms": round(float(ev_row[4] or 0.0), 3),
        }
