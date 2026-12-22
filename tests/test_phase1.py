"""Phase 1 tests: schema, simulator, fault injector, detector, and invariants."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from agent.detector import detect_anomalies
from agent.schemas import ORDER_EVENTS_SCHEMA, score_flagged_metrics
from simulator.fault_injector import inject_fault
from simulator.generator import generate_live_platform


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_parquet_schema_and_distinct_periods(tmp_path: Path) -> None:
    live_dir = tmp_path / "live_platform"
    paths = generate_live_platform(live_dir, seed=101)

    b_table = pq.read_table(paths["baseline"])
    o_table = pq.read_table(paths["observed"])

    assert b_table.schema.equals(ORDER_EVENTS_SCHEMA)
    assert o_table.schema.equals(ORDER_EVENTS_SCHEMA)
    assert "timestamp" not in b_table.column_names
    for col in ("order_id", "event_time", "arrival_time", "source_version"):
        assert col in b_table.column_names

    # Different time periods & different noise
    assert b_table["event_time"].to_pylist()[0].date() != o_table["event_time"].to_pylist()[0].date()
    assert b_table["order_value"].to_pylist()[:10] != o_table["order_value"].to_pylist()[:10]


def test_no_fault_across_20_seeds(tmp_path: Path) -> None:
    for seed in range(1, 21):
        live_dir = tmp_path / f"seed_{seed}"
        paths = generate_live_platform(live_dir, seed=seed)
        fps = detect_anomalies(paths["baseline"], paths["observed"])
        assert fps == [], f"False alarm on seed={seed}: {fps}"


@pytest.mark.parametrize(
    "fault_type,expected_metrics",
    [
        ("duplicate_events", {"order_count", "revenue"}),
        ("unit_change", {"revenue", "avg_order_value"}),
        ("delayed_arrival", {"p95_lateness"}),
    ],
)
def test_fault_injection_and_detection(
    tmp_path: Path, fault_type: str, expected_metrics: set[str]
) -> None:
    live_dir = tmp_path / "live_platform"
    gt_dir = tmp_path / "outside_ground_truth"
    paths = generate_live_platform(live_dir, seed=7)

    fault_start = datetime(2026, 12, 22, 11, 0, 0, tzinfo=timezone.utc)
    res = inject_fault(
        observed_path=paths["observed"],
        config_logs_path=paths["config_logs"],
        fault_type=fault_type,  # type: ignore[arg-type]
        city="Chennai",
        start_time=fault_start,
        duration_minutes=60,
        ground_truth_dir=gt_dir,
        emit_config_log=True,
    )

    # Ground truth is outside live_platform
    gt_path = Path(res["ground_truth_path"])
    assert gt_path.exists()
    assert live_dir not in gt_path.parents

    # Duplicate events keep same order_id
    if fault_type == "duplicate_events":
        obs = pq.read_table(paths["observed"])
        order_ids = obs["order_id"].to_pylist()
        assert len(order_ids) > len(set(order_ids))

    # config_logs has decoys and neutral wording (never names the fault)
    log_text = paths["config_logs"].read_text(encoding="utf-8")
    assert "promo_banner_v3" in log_text
    assert fault_type not in log_text

    # Detector flags expected metrics for Chennai
    fps = detect_anomalies(paths["baseline"], paths["observed"])
    chennai_metrics = {fp.metric for fp in fps if fp.city == "Chennai"}
    assert expected_metrics.issubset(chennai_metrics)


def test_fault_without_config_log_still_detected(tmp_path: Path) -> None:
    live_dir = tmp_path / "live_platform"
    gt_dir = tmp_path / "outside_ground_truth"
    paths = generate_live_platform(live_dir, seed=9)
    initial_log_lines = paths["config_logs"].read_text(encoding="utf-8").splitlines()

    fault_start = datetime(2026, 12, 22, 12, 0, 0, tzinfo=timezone.utc)
    inject_fault(
        observed_path=paths["observed"],
        config_logs_path=paths["config_logs"],
        fault_type="unit_change",
        city="Mumbai",
        start_time=fault_start,
        duration_minutes=60,
        ground_truth_dir=gt_dir,
        emit_config_log=False,
    )

    after_log_lines = paths["config_logs"].read_text(encoding="utf-8").splitlines()
    assert len(after_log_lines) == len(initial_log_lines)

    fps = detect_anomalies(paths["baseline"], paths["observed"])
    assert any(fp.city == "Mumbai" and fp.metric == "revenue" for fp in fps)


def test_source_files_unchanged_after_detector(tmp_path: Path) -> None:
    live_dir = tmp_path / "live_platform"
    paths = generate_live_platform(live_dir, seed=55)

    hashes_before = {k: _sha256(p) for k, p in paths.items()}
    detect_anomalies(paths["baseline"], paths["observed"])
    hashes_after = {k: _sha256(p) for k, p in paths.items()}

    assert hashes_before == hashes_after


def test_score_flagged_metrics_contract() -> None:
    res = score_flagged_metrics(
        flagged_metrics=["revenue", "avg_order_value"],
        baseline={"revenue": 100.0, "avg_order_value": 10.0, "order_count": 10.0},
        observed={"revenue": 200.0, "avg_order_value": 20.0, "order_count": 10.0},
        injected={"revenue": 195.0, "avg_order_value": 19.5, "order_count": 10.0},
        removed={"revenue": 102.0, "avg_order_value": 10.2, "order_count": 10.0},
    )
    assert res["F"] == pytest.approx(0.95)
    assert res["R"] == pytest.approx(0.98)
    assert res["residue"] == pytest.approx(0.02)
    assert res["confidence_score"] == pytest.approx(96.5)
