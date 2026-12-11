"""Deterministic & async transaction stream simulator with fraud attack burst injection."""

from __future__ import annotations

import asyncio
import random
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Literal

from fraud_stream_triage.features import TransactionEvent

AttackScenario = Literal["NONE", "VELOCITY_BURST", "GEO_HOP", "AMOUNT_SPIKE"]

SAFE_MCCS: tuple[str, ...] = ("GROCERIES", "DINING", "UTILITIES", "TRANSPORT", "PHARMACY")


def generate_stream_batch(
    *,
    num_events: int = 25,
    attack_scenario: AttackScenario = "NONE",
    seed: int = 42,
    start_time: datetime | None = None,
) -> list[TransactionEvent]:
    """Generate an ordered stream of normal transactions plus optional fraud bursts."""
    rng = random.Random(seed)
    base_ts = start_time or datetime(2026, 12, 11, 14, 0, tzinfo=UTC)
    accounts = [f"ACC-{100 + i}" for i in range(6)]
    events: list[TransactionEvent] = []

    # Warm up normal account history first so total length matches num_events
    attack_len = {"NONE": 0, "VELOCITY_BURST": 6, "GEO_HOP": 1, "AMOUNT_SPIKE": 1}[attack_scenario]
    cursor = base_ts
    normal_count = max(1, num_events - attack_len)
    for i in range(normal_count):
        acc = accounts[i % len(accounts)]
        cursor = cursor + timedelta(seconds=rng.randint(20, 90))
        events.append(
            TransactionEvent(
                tx_id=f"TX-{uuid.uuid4().hex[:10].upper()}",
                account_id=acc,
                merchant_category=rng.choice(SAFE_MCCS),
                country="TH",
                device_id=f"DEV-{acc[-3:]}-PRIMARY",
                amount_thb=round(rng.uniform(180.0, 1950.0), 2),
                timestamp=cursor,
            )
        )

    target_acc = "ACC-100"
    if attack_scenario == "VELOCITY_BURST":
        for j in range(6):
            cursor = cursor + timedelta(seconds=12 + j)
            events.append(
                TransactionEvent(
                    tx_id=f"TX-ATK-{j + 1:02d}-{uuid.uuid4().hex[:6].upper()}",
                    account_id=target_acc,
                    merchant_category="GIFT_CARDS",
                    country="TH",
                    device_id="DEV-NEW-BOT-09",
                    amount_thb=round(rng.uniform(900.0, 1500.0), 2),
                    timestamp=cursor,
                )
            )
    elif attack_scenario == "GEO_HOP":
        # Impossible travel from TH to GB within 10 minutes on an unseen device
        cursor = cursor + timedelta(minutes=8)
        events.append(
            TransactionEvent(
                tx_id=f"TX-GEO-{uuid.uuid4().hex[:8].upper()}",
                account_id=target_acc,
                merchant_category="CRYPTO",
                country="GB",
                device_id="DEV-FOREIGN-99",
                amount_thb=24500.0,
                timestamp=cursor,
            )
        )
    elif attack_scenario == "AMOUNT_SPIKE":
        cursor = cursor + timedelta(minutes=3)
        events.append(
            TransactionEvent(
                tx_id=f"TX-SPIKE-{uuid.uuid4().hex[:8].upper()}",
                account_id=target_acc,
                merchant_category="WIRE_TRANSFER",
                country="TH",
                device_id="DEV-UNSEEN-77",
                amount_thb=58000.0,
                timestamp=cursor,
            )
        )

    return events


async def iter_async_stream(
    events: list[TransactionEvent],
    *,
    interval_seconds: float = 0.05,
) -> AsyncIterator[TransactionEvent]:
    """Yield transaction events asynchronously for SSE streaming."""
    for ev in events:
        yield ev
        if interval_seconds > 0:
            await asyncio.sleep(interval_seconds)
