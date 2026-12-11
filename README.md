# Fraud Stream Triage

Real-time **Streaming Fraud Scoring** (O(1)-amortized sliding-window features + calibrated `scikit-learn` ML + policy guardrails), **FastAPI Server-Sent Events (SSE)**, and **AI Incident Triage with Human-in-the-Loop Case Resolution**.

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

- **Point-in-Time Streaming Features**: Uses per-account bounded deques and Welford's online algorithm to compute `tx_count_5m`, `amount_sum_1h`, `amount_zscore`, `is_new_device`, and `is_geo_velocity_anomaly` without future leakage or database scans per event.
- **Hybrid ML + Deterministic Guardrails**: Combines calibrated `StandardScaler + LogisticRegression` probabilities with multi-signal co-occurrence policy boosts for high recall on burst attacks.
- **Real-Time SSE & Human-in-the-Loop**: Exposes `GET /v1/stream/sse` for live streaming consumers alongside `/v1/cases/{tx_id}/resolve` for analyst feedback.

## Benchmark Results (`uv run fraud-eval`)

| Metric | Result |
|---|---|
| Held-out ML Validation ROC-AUC (`n=450`) | **1.0000** |
| Precision / Recall at `REVIEW` Threshold | **1.0000 / 0.9889** |
| Attack Scenarios Blocked (`VELOCITY_BURST`, `GEO_HOP`, `AMOUNT_SPIKE`) | **3 / 3 (max risk 0.99)** |
| Average Per-Transaction Scoring Latency | **< 0.20 ms** |
| Automated Test Suite (`pytest`) | **5 / 5 passed** |

## Quickstart

```zsh
# 1. Install dependencies
uv sync

# 2. Run model calibration & attack-scenario benchmark
uv run fraud-eval

# 3. Launch FastAPI + SSE server
uv run uvicorn fraud_stream_triage.api:app --reload

# 4. Or launch Streamlit Live Fraud Ops Monitor
uv run streamlit run app.py
```

## Quality Checks

```zsh
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
```
