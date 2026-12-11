"""Integration tests for FastAPI SSE, HITL case resolution, Streamlit monitor, and benchmark."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from fraud_stream_triage.api import create_app
from fraud_stream_triage.config import Settings
from fraud_stream_triage.evaluate import run_benchmark


def test_fastapi_scoring_sse_and_hitl_workflow(tmp_path: Path) -> None:
    app = create_app(Settings(db_path=tmp_path / "fraud.db"))
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model_metrics"]["roc_auc"] >= 0.95

        sim = client.post("/v1/stream/simulate", json={"num_events": 20, "attack_scenario": "GEO_HOP"})
        assert sim.status_code == 200
        assert sim.json()["escalated_count"] >= 1

        cases = client.get("/v1/cases", params={"status_filter": "OPEN"})
        assert cases.status_code == 200
        assert len(cases.json()) >= 1
        target_tx = cases.json()[0]["tx_id"]

        resolved = client.post(
            f"/v1/cases/{target_tx}/resolve",
            json={"status": "CONFIRM_FRAUD", "note": "Confirmed geo-hop attack"},
        )
        assert resolved.status_code == 200
        assert resolved.json()["status"] == "CONFIRM_FRAUD"

        missing = client.post(
            "/v1/cases/TX-DOES-NOT-EXIST/resolve",
            json={"status": "FALSE_POSITIVE"},
        )
        assert missing.status_code == 404

        sse = client.get("/v1/stream/sse", params={"num_events": 8, "attack_scenario": "AMOUNT_SPIKE"})
        assert sse.status_code == 200
        assert "data:" in sse.text

        metrics = client.get("/v1/metrics")
        assert metrics.status_code == 200
        assert metrics.json()["total_events"] >= 28


def test_streamlit_monitor_e2e(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("FRAUD_DB_PATH", str(tmp_path / "st.db"))
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=15)
    at.run()
    assert not at.exception

    # Click 'Stream & Score Batch' in sidebar
    at.sidebar.button[0].click().run()
    assert not at.exception
    assert len(at.dataframe) >= 1


def test_fraud_eval_benchmark() -> None:
    report = run_benchmark()
    assert report["all_attack_scenarios_detected"] is True
    assert report["model_validation"]["roc_auc"] >= 0.95
