"""Generates realistic baseline and observed order events and config logs."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from agent.schemas import ORDER_EVENTS_SCHEMA

CITIES = ["Chennai", "Bengaluru", "Mumbai"]
PAYMENT_METHODS = ["upi", "card", "cod"]
STATUSES = ["delivered", "delivered", "delivered", "delivered", "cancelled", "failed"]


def generate_period_events(
    start_time: datetime,
    num_hours: int,
    orders_per_hour_per_city: int,
    seed: int,
    source_version: str = "v2.1.0",
) -> pa.Table:
    """Generate order events for a given time period with independent random noise."""
    rng = np.random.default_rng(seed)
    rows: Dict[str, List] = {field.name: [] for field in ORDER_EVENTS_SCHEMA}

    total_seconds = num_hours * 3600
    for city in CITIES:
        n_orders = int(
            rng.poisson(orders_per_hour_per_city * num_hours)
        )
        n_orders = max(n_orders, orders_per_hour_per_city * num_hours // 2)

        offsets_sec = rng.uniform(0, total_seconds, size=n_orders)
        # Normal ingestion lateness: 1 to 120 seconds
        lateness_sec = rng.exponential(scale=15.0, size=n_orders).clip(1.0, 120.0)

        order_values = rng.lognormal(mean=5.8, sigma=0.35, size=n_orders).round(2)
        prep_times = rng.normal(loc=12.0, scale=3.0, size=n_orders).clip(3.0, 35.0).round(2)
        driver_waits = rng.normal(loc=4.0, scale=1.5, size=n_orders).clip(0.5, 15.0).round(2)
        transit_times = rng.normal(loc=14.0, scale=4.0, size=n_orders).clip(4.0, 40.0).round(2)
        delivery_times = (prep_times + driver_waits + transit_times).round(2)

        rest_ids = rng.integers(100, 250, size=n_orders)
        pay_choices = rng.choice(PAYMENT_METHODS, size=n_orders, p=[0.6, 0.25, 0.15])
        status_choices = rng.choice(STATUSES, size=n_orders)

        for i in range(n_orders):
            ev_time = start_time + timedelta(seconds=float(offsets_sec[i]))
            arr_time = ev_time + timedelta(seconds=float(lateness_sec[i]))
            d_time = float(delivery_times[i])

            rows["event_id"].append(str(uuid.UUID(int=int(rng.integers(0, 2**63)))))
            rows["order_id"].append(f"ORD-{city[:3].upper()}-{seed}-{i:06d}")
            rows["event_time"].append(ev_time)
            rows["arrival_time"].append(arr_time)
            rows["city"].append(city)
            rows["restaurant_id"].append(f"REST-{city[:3].upper()}-{int(rest_ids[i])}")
            rows["order_value"].append(float(order_values[i]))
            rows["delivery_time_min"].append(d_time)
            rows["prep_time_min"].append(float(prep_times[i]))
            rows["driver_wait_min"].append(float(driver_waits[i]))
            rows["status"].append(str(status_choices[i]))
            rows["payment_method"].append(str(pay_choices[i]))
            rows["is_delayed"].append(d_time > 40.0)
            rows["source_version"].append(source_version)

    return pa.Table.from_pydict(rows, schema=ORDER_EVENTS_SCHEMA)


def generate_decoy_config_logs(start_time: datetime, seed: int) -> List[Dict]:
    """Generate harmless decoy config log entries."""
    rng = np.random.default_rng(seed)
    decoys = [
        {
            "timestamp": (start_time + timedelta(minutes=12)).isoformat(),
            "service": "web-frontend",
            "action": "feature_flag_update",
            "detail": "Enabled promo_banner_v3 for 25% of users",
        },
        {
            "timestamp": (start_time + timedelta(minutes=37)).isoformat(),
            "service": "menu-cache",
            "action": "config_update",
            "detail": "Adjusted redis_ttl_seconds from 300 to 360",
        },
        {
            "timestamp": (start_time + timedelta(minutes=65)).isoformat(),
            "service": "notification-worker",
            "action": "log_level_change",
            "detail": "Set log_level=INFO on push-notifier",
        },
    ]
    rng.shuffle(decoys)
    return decoys


def generate_live_platform(
    output_dir: Path,
    seed: int = 42,
    num_hours: int = 4,
    orders_per_hour_per_city: int = 120,
    baseline_start: Optional[datetime] = None,
    observed_start: Optional[datetime] = None,
) -> Dict[str, Path]:
    """Write baseline.parquet, observed.parquet (different periods & seeds), and config_logs.jsonl."""
    output_dir.mkdir(parents=True, exist_ok=True)
    b_start = baseline_start or datetime(2026, 12, 21, 10, 0, 0, tzinfo=timezone.utc)
    o_start = observed_start or datetime(2026, 12, 22, 10, 0, 0, tzinfo=timezone.utc)

    baseline_table = generate_period_events(
        start_time=b_start,
        num_hours=num_hours,
        orders_per_hour_per_city=orders_per_hour_per_city,
        seed=seed,
    )
    observed_table = generate_period_events(
        start_time=o_start,
        num_hours=num_hours,
        orders_per_hour_per_city=orders_per_hour_per_city,
        seed=seed + 10_000,
    )

    baseline_path = output_dir / "baseline.parquet"
    observed_path = output_dir / "observed.parquet"
    config_path = output_dir / "config_logs.jsonl"

    pq.write_table(baseline_table, baseline_path)
    pq.write_table(observed_table, observed_path)

    decoys = generate_decoy_config_logs(o_start, seed=seed + 20_000)
    with config_path.open("w", encoding="utf-8") as f:
        for entry in decoys:
            f.write(json.dumps(entry) + "\n")

    return {
        "baseline": baseline_path,
        "observed": observed_path,
        "config_logs": config_path,
    }
