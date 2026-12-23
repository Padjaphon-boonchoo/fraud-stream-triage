"""Streamlit Live Fraud Operations & Human-in-the-Loop Triage Monitor."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from fraud_stream_triage import engine as engine_module
from fraud_stream_triage.config import Settings
from fraud_stream_triage.stream import AttackScenario, generate_stream_batch


@st.cache_resource(show_spinner="Fitting fraud scorer...")
def get_processor(db_path: str, api_key: str | None) -> engine_module.FraudStreamProcessor:
    """Build the processor (model fit + DB init) once per DB path / API key, not on every rerun."""
    settings = Settings.from_env(db_path_override=Path(db_path), api_key_override=api_key)
    return engine_module.FraudStreamProcessor(settings)


st.set_page_config(page_title="Fraud Stream Triage", layout="wide")
st.title("Real-Time Fraud Stream & AI Triage Monitor")
st.caption("Sliding-Window Streaming Features + Hybrid ML/Rule Scoring + Human-in-the-Loop Case Queue")

with st.sidebar:
    st.header("Stream Simulator")
    api_key = st.text_input("Gemini API Key (optional)", type="password")
    scenario: AttackScenario = st.selectbox(
        "Inject Attack Scenario",
        options=["VELOCITY_BURST", "GEO_HOP", "AMOUNT_SPIKE", "NONE"],
        index=0,
    )
    num_events = st.slider("Events in Burst", min_value=10, max_value=60, value=25)
    processor = get_processor(str(Settings.from_env().db_path), api_key or None)

    if st.button("Stream & Score Batch", type="primary", width="stretch"):
        events = generate_stream_batch(num_events=num_events, attack_scenario=scenario)
        sim_engine = processor.new_simulation_engine()  # simulated replay never touches live state
        for ev in events:
            processor.process_event(ev, feature_engine=sim_engine)
        st.success(f"Scored {len(events)} streaming events ({scenario}).")

    st.subheader("Model Validation")
    mm = processor.model_metrics
    st.write(f"ROC-AUC: **{mm['roc_auc']}** | Recall: **{mm['recall_at_review']}**")

metrics = processor.store.summary_metrics()
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Events Scored", metrics["total_events"])
k2.metric("Allowed", metrics["allowed"])
k3.metric("Review", metrics["reviewed"])
k4.metric("Blocked", metrics["blocked"])
k5.metric("Avg Scoring Latency", f"{metrics['avg_scoring_latency_ms']:.3f} ms")

tab_stream, tab_cases = st.tabs(["Live Event Stream", "Analyst Triage Queue (HITL)"])

with tab_stream:
    events = processor.store.recent_events(limit=100)
    if events:
        df = pd.DataFrame(events)
        fig = px.scatter(
            df,
            x="event_ts",
            y="risk_score",
            color="decision",
            size="amount_thb",
            hover_data=["tx_id", "account_id", "merchant_category", "country"],
            title="Real-Time Risk Score Stream",
        )
        st.plotly_chart(fig, width="stretch")
        st.dataframe(
            df[
                [
                    "tx_id",
                    "account_id",
                    "merchant_category",
                    "country",
                    "amount_thb",
                    "risk_score",
                    "decision",
                    "latency_ms",
                ]
            ],
            width="stretch",
        )
    else:
        st.info("No events scored yet. Click 'Stream & Score Batch' in the sidebar.")

with tab_cases:
    cases = processor.store.list_cases(limit=50)
    if not cases:
        st.info("No escalated REVIEW/BLOCK cases in queue.")
    else:
        for case in cases:
            with st.expander(
                f"{case['decision']} | {case['tx_id']} | {case['account_id']} | "
                f"{case['amount_thb']:,.2f} THB | Status: {case['status']}",
                expanded=(case["status"] == "OPEN"),
            ):
                st.write(case["triage_summary"])
                if case["status"] == "OPEN":
                    c1, c2 = st.columns(2)
                    if c1.button("Confirm Fraud", key=f"fraud_{case['tx_id']}", width="stretch"):
                        processor.store.resolve_case(case["tx_id"], "CONFIRM_FRAUD", "Confirmed via Ops Console")
                        st.rerun()
                    if c2.button("Mark False Positive", key=f"fp_{case['tx_id']}", width="stretch"):
                        processor.store.resolve_case(case["tx_id"], "FALSE_POSITIVE", "Verified benign via Ops Console")
                        st.rerun()
