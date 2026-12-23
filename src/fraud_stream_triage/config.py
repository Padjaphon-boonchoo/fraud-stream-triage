"""Runtime configuration for fraud-stream-triage."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# NOTE: in a non-editable install (e.g. the Docker image) this resolves inside the virtualenv,
# so deployments should set FRAUD_DB_PATH explicitly.
PACKAGE_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_DB_PATH = PACKAGE_ROOT / "data" / "fraud_triage.db"


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    db_path: Path = DEFAULT_DB_PATH
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-2.5-flash"
    review_threshold: float = 0.45
    block_threshold: float = 0.78
    gemini_timeout_ms: int = 8_000
    api_token: str | None = None

    @classmethod
    def from_env(
        cls,
        *,
        db_path_override: Path | None = None,
        api_key_override: str | None = None,
    ) -> Settings:
        """Build Settings from environment variables with optional overrides."""
        raw_db = os.getenv("FRAUD_DB_PATH")
        db_path = db_path_override or (Path(raw_db) if raw_db else DEFAULT_DB_PATH)
        api_key = (api_key_override or os.getenv("GEMINI_API_KEY") or "").strip() or None
        model = os.getenv("FRAUD_GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
        timeout_raw = os.getenv("FRAUD_GEMINI_TIMEOUT_MS", "").strip()
        timeout_ms = int(timeout_raw) if timeout_raw.isdigit() and int(timeout_raw) > 0 else 8_000
        api_token = os.getenv("FRAUD_API_TOKEN", "").strip() or None
        return cls(
            db_path=db_path,
            gemini_api_key=api_key,
            gemini_model=model,
            gemini_timeout_ms=timeout_ms,
            api_token=api_token,
        )
