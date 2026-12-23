"""Real-time per-account sliding-window streaming feature engine."""

from __future__ import annotations

import math
import threading
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone


@dataclass(frozen=True)
class TransactionEvent:
    """Inbound payment/card transaction event."""

    tx_id: str
    account_id: str
    merchant_category: str
    country: str
    device_id: str
    amount_thb: float
    timestamp: datetime


@dataclass(frozen=True)
class StreamingFeatureVector:
    """Real-time features computed for a single transaction against account history."""

    tx_count_5m: int
    amount_sum_1h: float
    amount_zscore: float
    is_new_device: int
    is_geo_velocity_anomaly: int
    is_night_tx: int
    is_high_risk_mcc: int

    def as_array(self) -> list[float]:
        """Return ordered numeric feature vector for ML scoring."""
        return [
            float(self.tx_count_5m),
            float(self.amount_sum_1h),
            float(self.amount_zscore),
            float(self.is_new_device),
            float(self.is_geo_velocity_anomaly),
            float(self.is_night_tx),
            float(self.is_high_risk_mcc),
        ]


FEATURE_NAMES: tuple[str, ...] = (
    "tx_count_5m",
    "amount_sum_1h",
    "amount_zscore",
    "is_new_device",
    "is_geo_velocity_anomaly",
    "is_night_tx",
    "is_high_risk_mcc",
)

HIGH_RISK_MCCS: frozenset[str] = frozenset({"CRYPTO", "GAMING", "GIFT_CARDS", "WIRE_TRANSFER"})


@dataclass
class _AccountState:
    window_1h: deque[tuple[datetime, float]]
    window_5m: deque[datetime]
    seen_devices: set[str]
    sum_1h: float = 0.0
    last_country: str | None = None
    last_ts: datetime | None = None
    count_total: int = 0
    mean_amount: float = 0.0
    m2_amount: float = 0.0


class SlidingWindowFeatureEngine:
    """Thread-safe O(1)-amortized streaming feature calculator using Welford stats & deques.

    Each window keeps a running aggregate (count via ``len`` of its own deque, a running sum
    for the 1h amount window) and only pops expired entries from the left, so every event is
    appended and evicted at most once per window. Events per account are expected in
    non-decreasing timestamp order.
    """

    def __init__(self) -> None:
        self._accounts: dict[str, _AccountState] = defaultdict(
            lambda: _AccountState(window_1h=deque(), window_5m=deque(), seen_devices=set())
        )
        self._lock = threading.Lock()

    def extract_and_update(self, event: TransactionEvent) -> StreamingFeatureVector:
        """Compute point-in-time streaming features BEFORE mutating account state, then update."""
        ts = event.timestamp if event.timestamp.tzinfo else event.timestamp.replace(tzinfo=UTC)
        cutoff_1h = ts - timedelta(hours=1)
        cutoff_5m = ts - timedelta(minutes=5)

        with self._lock:
            state = self._accounts[event.account_id]

            while state.window_1h and state.window_1h[0][0] < cutoff_1h:
                _, expired_amt = state.window_1h.popleft()
                state.sum_1h -= expired_amt
            if not state.window_1h:
                state.sum_1h = 0.0  # reset float drift whenever the window empties
            while state.window_5m and state.window_5m[0] < cutoff_5m:
                state.window_5m.popleft()

            tx_count_5m = len(state.window_5m) + 1
            amount_sum_1h = round(state.sum_1h + event.amount_thb, 2)

            if state.count_total >= 3:
                variance = state.m2_amount / max(1, state.count_total - 1)
                std = max(250.0, math.sqrt(variance))
                amount_zscore = round((event.amount_thb - state.mean_amount) / std, 3)
            else:
                amount_zscore = round(max(0.0, (event.amount_thb - 1500.0) / 1500.0), 3)

            is_new_device = int(bool(state.seen_devices) and event.device_id not in state.seen_devices)

            is_geo_anomaly = 0
            if state.last_country is not None and state.last_ts is not None:
                minutes_since_last = (ts - state.last_ts).total_seconds() / 60.0
                if event.country != state.last_country and 0.0 <= minutes_since_last <= 120.0:
                    is_geo_anomaly = 1

            # Thailand local time UTC+7 hour check (00:00 - 05:00)
            local_hour = (ts.astimezone(timezone(timedelta(hours=7)))).hour
            is_night_tx = int(0 <= local_hour <= 5)
            is_high_risk_mcc = int(event.merchant_category.upper() in HIGH_RISK_MCCS)

            # Update Welford running baseline & bounded sliding state
            state.window_1h.append((ts, event.amount_thb))
            state.sum_1h += event.amount_thb
            state.window_5m.append(ts)
            state.seen_devices.add(event.device_id)
            state.last_country = event.country
            state.last_ts = ts

            state.count_total += 1
            delta = event.amount_thb - state.mean_amount
            state.mean_amount += delta / state.count_total
            delta2 = event.amount_thb - state.mean_amount
            state.m2_amount += delta * delta2

        return StreamingFeatureVector(
            tx_count_5m=tx_count_5m,
            amount_sum_1h=amount_sum_1h,
            amount_zscore=amount_zscore,
            is_new_device=is_new_device,
            is_geo_velocity_anomaly=is_geo_anomaly,
            is_night_tx=is_night_tx,
            is_high_risk_mcc=is_high_risk_mcc,
        )
