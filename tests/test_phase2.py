"""Phase 2 tests: in-memory DuckDB sandbox, parameter estimation, and Judge."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from agent.detector import detect_anomalies
from agent.judge import rank_suspects
from agent.schemas import FaultType
from simulator.fault_injector import inject_fault
from simulator.generator import generate_live_platform


def test_phase2_20_seeds_all_3_faults(tmp_path: Path) -> None:
    faults: List[FaultType] = ["duplicate_events", "unit_change", "delayed_arrival"]
    total = 0
    correct_top = 0
    rows_for_table: List[Dict[str, str]] = []

    for fault in faults:
        for seed in range(1, 21):
            live_dir = tmp_path / f"{fault}_seed_{seed}"
            gt_dir = tmp_path / f"gt_{fault}_seed_{seed}"
            paths = generate_live_platform(live_dir, seed=seed)

            fault_start = datetime(2026, 12, 22, 11, 0, 0, tzinfo=timezone.utc)
            inject_fault(
                observed_path=paths["observed"],
                config_logs_path=paths["config_logs"],
                fault_type=fault,
                city="Chennai",
                start_time=fault_start,
                duration_minutes=60,
                ground_truth_dir=gt_dir,
                emit_config_log=(seed % 2 == 1),
            )

            fps = detect_anomalies(paths["baseline"], paths["observed"])
            total += 1
            if not fps:
                print(f"[MISS] No anomalies detected for {fault} seed={seed}")
                continue

            answer, ranked = rank_suspects(
                paths["baseline"], paths["observed"], paths["config_logs"], fps
            )
            if answer == fault and ranked[0][0] == fault:
                correct_top += 1
            else:
                print(f"[MISS] {fault} seed={seed}: answer={answer}, top={ranked[0][0]}")

            # Verify wrong suspects are rejected
            for cand_ft, out in ranked:
                if cand_ft != fault:
                    assert out.decision == "unknown", (
                        f"Wrong suspect {cand_ft} was accepted for {fault} seed={seed}: {out}"
                    )

            if seed == 1:
                for cand_ft, out in ranked:
                    rows_for_table.append(
                        {
                            "fault": fault,
                            "suspect": cand_ft,
                            "F": f"{out.F:.3f}",
                            "R": f"{out.R:.3f}",
                            "conf": f"{out.confidence_score:.1f}",
                            "decision": out.decision,
                        }
                    )

    print("\n=== Phase 2 Judge Table (seed=1) ===")
    print(f"{'True Fault':<18} {'Suspect':<18} {'F':>6} {'R':>6} {'Conf':>7} {'Decision':<10}")
    print("-" * 70)
    for r in rows_for_table:
        print(
            f"{r['fault']:<18} {r['suspect']:<18} {r['F']:>6} {r['R']:>6} {r['conf']:>7} {r['decision']:<10}"
        )
    accuracy = 100.0 * correct_top / total
    print(f"\nTop-suspect accuracy: {correct_top}/{total} ({accuracy:.1f}%)")
    assert correct_top == total


def test_unsupported_fault_returns_unknown(tmp_path: Path) -> None:
    live_dir = tmp_path / "unsupported"
    paths = generate_live_platform(live_dir, seed=42, orders_per_hour_per_city=200)

    # Simulate an unsupported fault: 60% real demand drop in Chennai 11:00-12:00
    table = pq.read_table(paths["observed"])
    start_dt = datetime(2026, 12, 22, 11, 0, 0, tzinfo=timezone.utc)
    end_dt = start_dt + timedelta(minutes=60)
    start_s = pa.scalar(start_dt, type=pa.timestamp("ms", tz="UTC"))
    end_s = pa.scalar(end_dt, type=pa.timestamp("ms", tz="UTC"))

    in_target = pc.and_(
        pc.equal(table["city"], "Chennai"),
        pc.and_(
            pc.greater_equal(table["arrival_time"], start_s),
            pc.less(table["arrival_time"], end_s),
        ),
    )
    keep_mask = []
    drop_counter = 0
    for hit in in_target.to_pylist():
        if hit:
            drop_counter += 1
            keep_mask.append(drop_counter % 5 == 0)  # keep only 20% -> 80% drop
        else:
            keep_mask.append(True)

    pq.write_table(table.filter(pa.array(keep_mask)), paths["observed"])

    fps = detect_anomalies(paths["baseline"], paths["observed"])
    assert fps, "Expected demand drop to trigger detector"

    answer, _ = rank_suspects(
        paths["baseline"], paths["observed"], paths["config_logs"], fps
    )
    assert answer == "unknown"
