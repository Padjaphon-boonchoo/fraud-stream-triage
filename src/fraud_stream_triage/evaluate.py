"""Synthetic benchmark: ML sanity metrics, attack-burst detection, and scoring/triage latency."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from fraud_stream_triage.config import Settings
from fraud_stream_triage.engine import FraudStreamProcessor
from fraud_stream_triage.stream import AttackScenario, generate_stream_batch


def run_benchmark() -> dict[str, object]:
    """Evaluate fraud detection across VELOCITY_BURST, GEO_HOP, and AMOUNT_SPIKE scenarios."""
    scenario_results: dict[str, dict[str, object]] = {}
    scenarios: tuple[AttackScenario, ...] = ("VELOCITY_BURST", "GEO_HOP", "AMOUNT_SPIKE")
    all_detected = True

    with tempfile.TemporaryDirectory() as tmpdir:
        for idx, scenario in enumerate(scenarios):
            processor = FraudStreamProcessor(Settings(db_path=Path(tmpdir) / f"{idx}.db"))
            batch = generate_stream_batch(num_events=24, attack_scenario=scenario, seed=42 + idx)
            scored = [processor.process_event(ev) for ev in batch]
            attack_events = [
                s for s in scored if "ATK" in s.event.tx_id or "GEO" in s.event.tx_id or "SPIKE" in s.event.tx_id
            ]
            escalated_attacks = [s for s in attack_events if s.risk.decision in ("REVIEW", "BLOCK")]
            # Velocity bursts escalate once 5m velocity builds up and must reach BLOCK;
            # single-shot attacks must escalate immediately.
            detected = (
                len(attack_events) > 0
                and attack_events[-1].risk.decision == "BLOCK"
                and (
                    len(escalated_attacks) == len(attack_events)
                    if scenario != "VELOCITY_BURST"
                    else len(escalated_attacks) >= 3
                )
            )
            if not detected:
                all_detected = False

            scenario_results[scenario] = {
                "attack_events": len(attack_events),
                "escalated": len(escalated_attacks),
                "burst_blocked": detected,
                "max_risk_score": max(s.risk.risk_score for s in attack_events),
                "avg_scoring_latency_ms": round(sum(s.scoring_latency_ms for s in scored) / len(scored), 3),
                "avg_total_latency_ms": round(sum(s.total_latency_ms for s in scored) / len(scored), 3),
            }

        model_metrics = processor.model_metrics

    return {
        "model_validation": model_metrics,
        "all_attack_scenarios_detected": all_detected,
        "scenarios": scenario_results,
    }


def main() -> None:
    """CLI entrypoint printing fraud detection benchmark results as JSON."""
    print(json.dumps(run_benchmark(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
