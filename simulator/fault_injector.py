"""Fault injector for Phase 1 faults: duplicate_events, unit_change, delayed_arrival.

Ground truth is always written outside the agent-readable folder.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Literal, Optional

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from agent.schemas import ORDER_EVENTS_SCHEMA

FaultType = Literal["duplicate_events", "unit_change", "delayed_arrival"]

DEFAULT_GROUND_TRUTH_DIR = Path(__file__).resolve().parents[2] / "SAASTRA_ground_truth"


def inject_fault(
    observed_path: Path,
    config_logs_path: Path,
    fault_type: FaultType,
    city: str,
    start_time: datetime,
    duration_minutes: int = 60,
    ground_truth_dir: Optional[Path] = None,
    emit_config_log: bool = True,
) -> Dict[str, Any]:
    """Inject one of the 3 Phase 1 faults into observed.parquet and record ground truth externally."""
    table = pq.read_table(observed_path)
    end_time = start_time + timedelta(minutes=duration_minutes)

    start_scalar = pa.scalar(start_time, type=pa.timestamp("ms", tz="UTC"))
    end_scalar = pa.scalar(end_time, type=pa.timestamp("ms", tz="UTC"))

    in_city = pc.equal(table["city"], city)
    in_window = pc.and_(
        pc.greater_equal(table["arrival_time"], start_scalar),
        pc.less(table["arrival_time"], end_scalar),
    )
    mask = pc.and_(in_city, in_window)

    neutral_log: Optional[Dict[str, Any]] = None

    if fault_type == "duplicate_events":
        affected = table.filter(mask)
        dup_dict = affected.to_pydict()
        # Keep same order_id, assign new event_id
        dup_dict["event_id"] = [str(uuid.uuid4()) for _ in range(len(dup_dict["event_id"]))]
        dup_table = pa.Table.from_pydict(dup_dict, schema=ORDER_EVENTS_SCHEMA)
        new_table = pa.concat_tables([table, dup_table])
        if emit_config_log:
            neutral_log = {
                "timestamp": start_time.isoformat(),
                "service": "order-ingestor",
                "action": "consumer_rebalance",
                "detail": f"Kafka consumer group rebalanced partitions for {city}",
            }

    elif fault_type == "unit_change":
        data = table.to_pydict()
        mask_list = mask.to_pylist()
        for idx, is_hit in enumerate(mask_list):
            if is_hit:
                data["order_value"][idx] = round(data["order_value"][idx] * 100.0, 2)
                data["source_version"][idx] = "v2.2.0"
        new_table = pa.Table.from_pydict(data, schema=ORDER_EVENTS_SCHEMA)
        if emit_config_log:
            neutral_log = {
                "timestamp": start_time.isoformat(),
                "service": "order-ingestor",
                "action": "producer_deploy",
                "detail": f"Deployed producer version v2.2.0 for {city}",
            }

    elif fault_type == "delayed_arrival":
        data = table.to_pydict()
        mask_list = mask.to_pylist()
        delay = timedelta(minutes=30)
        for idx, is_hit in enumerate(mask_list):
            if is_hit:
                data["arrival_time"][idx] = data["arrival_time"][idx] + delay
        new_table = pa.Table.from_pydict(data, schema=ORDER_EVENTS_SCHEMA)
        if emit_config_log:
            neutral_log = {
                "timestamp": start_time.isoformat(),
                "service": "ingestion-bridge",
                "action": "network_route_change",
                "detail": f"Updated upstream ingestion route for {city}",
            }

    else:
        raise ValueError(f"Unsupported fault_type: {fault_type}")

    pq.write_table(new_table, observed_path)

    if neutral_log is not None:
        with config_logs_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(neutral_log) + "\n")

    gt_dir = ground_truth_dir or DEFAULT_GROUND_TRUTH_DIR
    gt_dir.mkdir(parents=True, exist_ok=True)
    gt_path = gt_dir / "ground_truth.json"
    ground_truth = {
        "fault_type": fault_type,
        "city": city,
        "start_time": start_time.isoformat(),
        "end_time": end_time.isoformat(),
        "duration_minutes": duration_minutes,
        "emit_config_log": emit_config_log,
    }
    gt_path.write_text(json.dumps(ground_truth, indent=2), encoding="utf-8")
    return {"ground_truth_path": str(gt_path), "ground_truth": ground_truth}
