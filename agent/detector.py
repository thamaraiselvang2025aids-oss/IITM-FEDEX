"""Read-only anomaly detector using in-memory DuckDB."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import duckdb

from agent.schemas import AnomalyFingerprint, MetricChange, MetricName


@dataclass
class DetectorConfig:
    min_order_count: int = 30
    window_minutes: int = 60
    thresholds_pct: Dict[MetricName, float] = None  # type: ignore[assignment]
    min_abs_p95_lateness_sec: float = 120.0

    def __post_init__(self) -> None:
        if self.thresholds_pct is None:
            self.thresholds_pct = {
                "order_count": 45.0,
                "revenue": 50.0,
                "avg_order_value": 40.0,
                "p95_lateness": 100.0,
            }


def _compute_window_metrics(
    con: duckdb.DuckDBPyConnection, parquet_path: Path, window_minutes: int
) -> List[Dict]:
    path_str = str(parquet_path).replace("\\", "/")
    query = f"""
        SELECT
            city,
            time_bucket(INTERVAL '{window_minutes} minutes', arrival_time) AS window_start,
            COUNT(*)::DOUBLE AS order_count,
            SUM(order_value)::DOUBLE AS revenue,
            AVG(order_value)::DOUBLE AS avg_order_value,
            QUANTILE_CONT(
                EXTRACT(EPOCH FROM (arrival_time - event_time)), 0.95
            )::DOUBLE AS p95_lateness
        FROM read_parquet('{path_str}')
        GROUP BY city, window_start
        ORDER BY city, window_start
    """
    rows = con.execute(query).fetchall()
    cols = ["city", "window_start", "order_count", "revenue", "avg_order_value", "p95_lateness"]
    return [dict(zip(cols, r)) for r in rows]


def detect_anomalies(
    baseline_path: Path,
    observed_path: Path,
    config: DetectorConfig | None = None,
) -> List[AnomalyFingerprint]:
    """Compare observed.parquet against baseline.parquet in-memory and return fingerprints."""
    cfg = config or DetectorConfig()
    con = duckdb.connect(":memory:")
    try:
        baseline_rows = _compute_window_metrics(con, baseline_path, cfg.window_minutes)
        observed_rows = _compute_window_metrics(con, observed_path, cfg.window_minutes)
    finally:
        con.close()

    # Aggregate baseline per city (mean across baseline windows with sufficient orders)
    city_baseline: Dict[str, Dict[str, float]] = {}
    city_counts: Dict[str, int] = {}
    metrics: List[MetricName] = ["order_count", "revenue", "avg_order_value", "p95_lateness"]

    for row in baseline_rows:
        if row["order_count"] < cfg.min_order_count:
            continue
        city = row["city"]
        if city not in city_baseline:
            city_baseline[city] = {m: 0.0 for m in metrics}
            city_counts[city] = 0
        for m in metrics:
            city_baseline[city][m] += float(row[m])
        city_counts[city] += 1

    for city, count in city_counts.items():
        for m in metrics:
            city_baseline[city][m] /= count

    fingerprints: List[AnomalyFingerprint] = []
    fp_idx = 1

    for row in observed_rows:
        if row["order_count"] < cfg.min_order_count:
            continue
        city = row["city"]
        if city not in city_baseline:
            continue

        b_metrics = city_baseline[city]
        start_iso = row["window_start"].isoformat()

        for m in metrics:
            b_val = b_metrics[m]
            o_val = float(row[m])
            abs_diff = o_val - b_val
            rel_pct = (abs(abs_diff) / b_val * 100.0) if b_val != 0 else 0.0

            if rel_pct < cfg.thresholds_pct[m]:
                continue
            if m == "p95_lateness" and abs(abs_diff) < cfg.min_abs_p95_lateness_sec:
                continue

            direction = "increase" if abs_diff > 0 else ("decrease" if abs_diff < 0 else "unchanged")
            fingerprints.append(
                AnomalyFingerprint(
                    fingerprint_id=f"fp_{fp_idx:03d}",
                    metric=m,
                    city=city,
                    start_time=start_iso,
                    baseline=round(b_val, 4),
                    observed=round(o_val, 4),
                    change=MetricChange(
                        absolute=round(abs_diff, 4),
                        relative_pct=round(rel_pct, 2),
                        direction=direction,
                    ),
                )
            )
            fp_idx += 1

    return fingerprints
