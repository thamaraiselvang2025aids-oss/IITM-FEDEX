"""Parameter estimator and counterfactual Judge using in-memory DuckDB."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb

from agent.detector import _compute_window_metrics
from agent.sandbox import inject, remove
from agent.schemas import (
    AnomalyFingerprint,
    FaultType,
    JudgeOutput,
    MetricScore,
    Suspect,
    score_flagged_metrics,
)


def load_config_logs(config_logs_path: Path) -> List[Dict[str, Any]]:
    if not config_logs_path.exists():
        return []
    logs = []
    for line in config_logs_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            logs.append(json.loads(line))
    return logs


def estimate_fault_parameters(
    fingerprints: List[AnomalyFingerprint],
    observed_path: Path,
    config_logs_path: Path,
) -> Dict[str, Any]:
    """Estimate city, start_time, and source_version from observed data and config logs only."""
    if not fingerprints:
        raise ValueError("Cannot estimate fault parameters without fingerprints")

    # Pick city with most/strongest fingerprints and earliest flagged start_time
    city = fingerprints[0].city
    city_fps = [fp for fp in fingerprints if fp.city == city]
    earliest_start = min(fp.start_time for fp in city_fps)

    start_dt = datetime.fromisoformat(earliest_start)
    end_dt = start_dt + timedelta(minutes=60)
    obs_str = str(observed_path).replace("\\", "/")

    con = duckdb.connect(":memory:")
    try:
        rows = con.execute(f"""
            SELECT source_version, COUNT(*) AS cnt
            FROM read_parquet('{obs_str}')
            WHERE city = '{city}'
              AND arrival_time >= TIMESTAMPTZ '{start_dt.isoformat()}'
              AND arrival_time < TIMESTAMPTZ '{end_dt.isoformat()}'
            GROUP BY source_version
            ORDER BY cnt DESC
            LIMIT 1
        """).fetchall()
        source_version = str(rows[0][0]) if rows else "v2.1.0"
    finally:
        con.close()

    return {
        "city": city,
        "start_time": earliest_start,
        "duration_minutes": 60,
        "source_version": source_version,
    }


def _baseline_city_metrics(
    con: duckdb.DuckDBPyConnection, baseline_path: Path, city: str, window_minutes: int = 60
) -> Tuple[Dict[str, float], datetime]:
    rows = [r for r in _compute_window_metrics(con, baseline_path, window_minutes) if r["city"] == city]
    metrics = ["order_count", "revenue", "avg_order_value", "p95_lateness"]
    agg = {m: sum(float(r[m]) for r in rows) / len(rows) for m in metrics}
    # Return a representative baseline window_start for inject()
    rep_start = rows[len(rows) // 2]["window_start"]
    return agg, rep_start


def _window_metrics_for(
    con: duckdb.DuckDBPyConnection,
    rel: duckdb.DuckDBPyRelation,
    city: str,
    window_start_iso: str,
    window_minutes: int = 60,
) -> Dict[str, float]:
    rel.create_view("_eval_tmp", replace=True)
    start_dt = datetime.fromisoformat(window_start_iso)
    end_dt = start_dt + timedelta(minutes=window_minutes)
    row = con.execute(f"""
        SELECT
            COUNT(*)::DOUBLE AS order_count,
            COALESCE(SUM(order_value), 0.0)::DOUBLE AS revenue,
            COALESCE(AVG(order_value), 0.0)::DOUBLE AS avg_order_value,
            COALESCE(
                QUANTILE_CONT(EXTRACT(EPOCH FROM (arrival_time - event_time)), 0.95),
                0.0
            )::DOUBLE AS p95_lateness
        FROM _eval_tmp
        WHERE city = '{city}'
          AND arrival_time >= TIMESTAMPTZ '{start_dt.isoformat()}'
          AND arrival_time < TIMESTAMPTZ '{end_dt.isoformat()}'
    """).fetchall()[0]
    return {
        "order_count": float(row[0]),
        "revenue": float(row[1]),
        "avg_order_value": float(row[2]),
        "p95_lateness": float(row[3]),
    }


def judge_suspect(
    baseline_path: Path,
    observed_path: Path,
    config_logs_path: Path,
    fingerprints: List[AnomalyFingerprint],
    suspect: Suspect,
    round_num: int = 1,
) -> JudgeOutput:
    """Evaluate a suspect via in-memory DuckDB inject() and remove()."""
    city = suspect.parameters["city"]
    obs_start_iso = suspect.parameters["start_time"]
    flagged_metrics = list(dict.fromkeys(fp.metric for fp in fingerprints if fp.city == city))
    config_logs = load_config_logs(config_logs_path)

    b_str = str(baseline_path).replace("\\", "/")
    o_str = str(observed_path).replace("\\", "/")

    con = duckdb.connect(":memory:")
    try:
        b_metrics, b_rep_start = _baseline_city_metrics(con, baseline_path, city)
        baseline_rel = con.sql(f"SELECT * FROM read_parquet('{b_str}')")
        observed_rel = con.sql(f"SELECT * FROM read_parquet('{o_str}')")

        # Align inject() target window to baseline's representative window
        inj_suspect = Suspect(
            suspect_id=suspect.suspect_id,
            fault_type=suspect.fault_type,
            parameters={**suspect.parameters, "start_time": b_rep_start.isoformat()},
            predicted_effects=suspect.predicted_effects,
        )
        injected_rel = inject(con, baseline_rel, inj_suspect)
        removed_rel = remove(con, observed_rel, suspect, config_logs)

        o_metrics = _window_metrics_for(con, observed_rel, city, obs_start_iso)
        i_metrics = _window_metrics_for(con, injected_rel, city, b_rep_start.isoformat())
        x_metrics = _window_metrics_for(con, removed_rel, city, obs_start_iso)
    finally:
        con.close()

    scores = score_flagged_metrics(flagged_metrics, b_metrics, o_metrics, i_metrics, x_metrics)
    f_val = scores["F"]
    r_val = scores["R"]
    residue_val = scores["residue"]
    conf_val = scores["confidence_score"]
    accepted = (f_val >= 0.8) and (residue_val <= 0.15)

    evidence = [
        f"Evaluated {suspect.fault_type} on {city} ({obs_start_iso}) for {flagged_metrics}.",
        f"F={f_val:.3f}, R={r_val:.3f}, residue={residue_val:.3f}, confidence={conf_val:.1f}.",
    ]

    return JudgeOutput(
        round=round_num,
        metric_scores=scores["metric_scores"],
        F=f_val,
        R=r_val,
        confidence_score=conf_val,
        residue=residue_val,
        evidence=evidence,
        decision="accept" if accepted else "unknown",  # type: ignore[arg-type]
    )


def rank_suspects(
    baseline_path: Path,
    observed_path: Path,
    config_logs_path: Path,
    fingerprints: List[AnomalyFingerprint],
) -> Tuple[str, List[Tuple[FaultType, JudgeOutput]]]:
    """Judge all 3 fault types, rank by confidence_score, and return (answer, ranked_results)."""
    params = estimate_fault_parameters(fingerprints, observed_path, config_logs_path)
    candidates: List[FaultType] = ["duplicate_events", "unit_change", "delayed_arrival"]
    results: List[Tuple[FaultType, JudgeOutput]] = []

    for idx, ft in enumerate(candidates, start=1):
        suspect = Suspect(
            suspect_id=f"susp_{idx:03d}",
            fault_type=ft,
            parameters=params,
        )
        out = judge_suspect(
            baseline_path=baseline_path,
            observed_path=observed_path,
            config_logs_path=config_logs_path,
            fingerprints=fingerprints,
            suspect=suspect,
        )
        results.append((ft, out))

    results.sort(key=lambda item: item[1].confidence_score, reverse=True)
    top_ft, top_out = results[0]
    answer = top_ft if top_out.decision == "accept" else "unknown"
    return answer, results
