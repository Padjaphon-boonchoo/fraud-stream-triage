# Fraud Stream Triage

Real-time **Streaming Fraud Scoring** (O(1)-amortized sliding-window features + `scikit-learn` LogisticRegression + policy guardrails), **FastAPI Server-Sent Events (SSE)**, and **AI Incident Triage with Human-in-the-Loop Case Resolution**.

[![CI](https://github.com/Padjaphon-boonchoo/fraud-stream-triage/actions/workflows/ci.yml/badge.svg)](https://github.com/Padjaphon-boonchoo/fraud-stream-triage/actions/workflows/ci.yml)

> Seventh project in my portfolio, completing the end-to-end Data & AI Engineering stack with low-latency streaming features, real-time ML scoring, SSE event delivery, and Human-in-the-Loop incident operations.

## Streaming Architecture

```mermaid
flowchart LR
    TX["Transaction Stream (Normal + Velocity / Geo-Hop / Spike)"] --> FE["Sliding-Window Feature Engine (5m count, 1h sum, Welford Z-score)"]
    FE --> ML["LogisticRegression + Policy Guardrails (ALLOW / REVIEW / BLOCK)"]
    ML -- "ALLOW" --> DB["SQLite Scored Events"]
    ML -- "REVIEW / BLOCK" --> AI["AI Incident Triage (Offline / Gemini)"]
    AI --> CASE["HITL Case Queue (CONFIRM_FRAUD / FALSE_POSITIVE)"]
    ML --> SSE["FastAPI SSE (/v1/stream/sse) & Streamlit Live Monitor"]
```

## Key Engineering Highlights

- **Point-in-Time Streaming Features**: Uses per-account 5-minute and 1-hour deques with running aggregates (expired entries are popped from the left, so each event is added and evicted once per window: O(1) amortized) plus Welford's online algorithm to compute `tx_count_5m`, `amount_sum_1h`, `amount_zscore`, `is_new_device`, and `is_geo_velocity_anomaly` without database scans per event.
- **No Simulation Leakage**: Live `POST /v1/score` traffic uses its own feature engine. Simulated batches (`/v1/stream/simulate`, `/v1/stream/sse`, the Streamlit button) run on a fixed synthetic clock, so each batch gets a fresh, isolated feature engine and never pollutes live account history.
- **Hybrid ML + Deterministic Guardrails**: Combines raw (uncalibrated) `StandardScaler + LogisticRegression` probabilities with multi-signal co-occurrence policy boosts for high recall on burst attacks.
- **Non-blocking AI Triage**: Gemini calls have a request timeout (`FRAUD_GEMINI_TIMEOUT_MS`, default 8000 ms), failures are logged and fall back to an offline brief, and the SSE stream scores events in a worker thread (`asyncio.to_thread`) so the event loop is never blocked.
- **Real-Time SSE & Human-in-the-Loop**: Exposes `GET /v1/stream/sse` for live streaming consumers alongside `/v1/cases/{tx_id}/resolve` for analyst feedback.

## Benchmark Results (`uv run fraud-eval`)

> **Synthetic-only sanity check.** The model is trained and validated on generated data whose fraud
> and normal classes are almost perfectly separable, so ROC-AUC 1.0 only shows the pipeline is wired
> correctly. It is not evidence of real-world fraud detection performance.

| Metric | Result |
|---|---|
| Held-out ML Validation ROC-AUC (`n=450`, synthetic) | **1.0000** |
| Precision / Recall at `REVIEW` Threshold (synthetic) | **1.0000 / 0.9889** |
| Attack Scenarios Blocked (`VELOCITY_BURST`, `GEO_HOP`, `AMOUNT_SPIKE`) | **3 / 3 (max risk 0.99)** |
| Avg Scoring Latency (features + ML + rules), per scenario | **0.144 - 0.169 ms** |
| Avg Total Latency incl. offline triage brief, per scenario | **0.147 - 0.173 ms** |
| Automated Test Suite (`pytest`) | **14 / 14 passed** |

Latency figures are from a single local run (Apple Silicon laptop) with the offline triage brief.
With `GEMINI_API_KEY` set, total latency for REVIEW/BLOCK events is dominated by the Gemini
round-trip; scoring latency is measured separately and is unaffected. SQLite persistence is
excluded from both numbers.

## Quickstart

```zsh
# 1. Install dependencies
uv sync

# 2. Run synthetic model sanity check & attack-scenario benchmark
uv run fraud-eval

# 3. Launch FastAPI + SSE server
uv run uvicorn fraud_stream_triage.api:app --reload

# 4. Or launch Streamlit Live Fraud Ops Monitor
uv run streamlit run app.py
```

## Configuration & Security

| Variable | Purpose |
|---|---|
| `FRAUD_DB_PATH` | SQLite path (the Docker image sets `/app/data/fraud_triage.db`) |
| `FRAUD_API_TOKEN` | Optional. When set, `/v1/score`, `/v1/stream/*`, `/v1/cases` and `/v1/cases/{tx_id}/resolve` require `Authorization: Bearer <token>` (or `X-API-Token: <token>`). `/health` and `/v1/metrics` stay open. |
| `GEMINI_API_KEY` | Optional. Enables Gemini triage briefs; otherwise an offline brief is used. |
| `FRAUD_GEMINI_TIMEOUT_MS` | Gemini request timeout in milliseconds (default `8000`). |

The Docker image binds `0.0.0.0:8000`; set `FRAUD_API_TOKEN` whenever the container is reachable
from outside your machine.

```zsh
docker build -t fraud-stream-triage .
docker run -p 8000:8000 -e FRAUD_API_TOKEN=change-me -v "$PWD/data:/app/data" fraud-stream-triage
```

## Quality Checks

```zsh
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
```
