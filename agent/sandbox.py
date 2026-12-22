"""In-memory DuckDB sandbox for counterfactual fault injection and removal."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import duckdb

from agent.schemas import Suspect


def _window_bounds(suspect: Suspect) -> tuple[str, str]:
    start_str = suspect.parameters["start_time"]
    duration_min = int(suspect.parameters.get("duration_minutes", 60))
    start_dt = datetime.fromisoformat(start_str)
    end_dt = start_dt + timedelta(minutes=duration_min)
    return start_dt.isoformat(), end_dt.isoformat()


def inject(
    con: duckdb.DuckDBPyConnection,
    healthy_rel: duckdb.DuckDBPyRelation,
    suspect: Suspect,
) -> duckdb.DuckDBPyRelation:
    """Apply the suspected fault to healthy baseline data in-memory."""
    city = suspect.parameters["city"]
    start_iso, end_iso = _window_bounds(suspect)
    healthy_rel.create_view("_healthy_tmp", replace=True)

    if suspect.fault_type == "duplicate_events":
        query = f"""
            SELECT * FROM _healthy_tmp
            UNION ALL
            SELECT
                uuid()::VARCHAR AS event_id,
                order_id,
                event_time,
                arrival_time,
                city,
                restaurant_id,
                order_value,
                delivery_time_min,
                prep_time_min,
                driver_wait_min,
                status,
                payment_method,
                is_delayed,
                source_version
            FROM _healthy_tmp
            WHERE city = '{city}'
              AND arrival_time >= TIMESTAMPTZ '{start_iso}'
              AND arrival_time < TIMESTAMPTZ '{end_iso}'
        """
        return con.sql(query)

    if suspect.fault_type == "unit_change":
        scale = float(suspect.parameters.get("scale_factor", 100.0))
        target_ver = suspect.parameters.get("source_version", "v2.2.0")
        query = f"""
            SELECT
                event_id,
                order_id,
                event_time,
                arrival_time,
                city,
                restaurant_id,
                CASE
                    WHEN city = '{city}'
                     AND arrival_time >= TIMESTAMPTZ '{start_iso}'
                     AND arrival_time < TIMESTAMPTZ '{end_iso}'
                    THEN order_value * {scale}
                    ELSE order_value
                END AS order_value,
                delivery_time_min,
                prep_time_min,
                driver_wait_min,
                status,
                payment_method,
                is_delayed,
                CASE
                    WHEN city = '{city}'
                     AND arrival_time >= TIMESTAMPTZ '{start_iso}'
                     AND arrival_time < TIMESTAMPTZ '{end_iso}'
                    THEN '{target_ver}'
                    ELSE source_version
                END AS source_version
            FROM _healthy_tmp
        """
        return con.sql(query)

    if suspect.fault_type == "delayed_arrival":
        delay_min = float(suspect.parameters.get("delay_minutes", 30.0))
        delay_sec = int(round(delay_min * 60))
        query = f"""
            SELECT
                event_id,
                order_id,
                event_time,
                CASE
                    WHEN city = '{city}'
                     AND arrival_time >= TIMESTAMPTZ '{start_iso}'
                     AND arrival_time < TIMESTAMPTZ '{end_iso}'
                    THEN arrival_time + INTERVAL '{delay_sec} seconds'
                    ELSE arrival_time
                END AS arrival_time,
                city,
                restaurant_id,
                order_value,
                delivery_time_min,
                prep_time_min,
                driver_wait_min,
                status,
                payment_method,
                is_delayed,
                source_version
            FROM _healthy_tmp
        """
        return con.sql(query)

    raise ValueError(f"Unsupported fault_type: {suspect.fault_type}")


def remove(
    con: duckdb.DuckDBPyConnection,
    observed_rel: duckdb.DuckDBPyRelation,
    suspect: Suspect,
    config_logs: Optional[List[Dict[str, Any]]] = None,
) -> duckdb.DuckDBPyRelation:
    """Reverse the suspected fault from observed data using only observed data and config_logs."""
    city = suspect.parameters["city"]
    start_iso, end_iso = _window_bounds(suspect)
    observed_rel.create_view("_observed_tmp", replace=True)

    if suspect.fault_type == "duplicate_events":
        query = f"""
            SELECT
                event_id,
                order_id,
                event_time,
                arrival_time,
                city,
                restaurant_id,
                order_value,
                delivery_time_min,
                prep_time_min,
                driver_wait_min,
                status,
                payment_method,
                is_delayed,
                source_version
            FROM (
                SELECT *,
                    ROW_NUMBER() OVER (
                        PARTITION BY
                            CASE
                                WHEN city = '{city}'
                                 AND arrival_time >= TIMESTAMPTZ '{start_iso}'
                                 AND arrival_time < TIMESTAMPTZ '{end_iso}'
                                THEN order_id
                                ELSE event_id
                            END
                        ORDER BY event_id
                    ) AS _rn
                FROM _observed_tmp
            )
            WHERE _rn = 1
        """
        return con.sql(query)

    if suspect.fault_type == "unit_change":
        scale = float(suspect.parameters.get("scale_factor", 100.0))
        target_ver = suspect.parameters.get("source_version")
        ver_clause = f"AND source_version = '{target_ver}'" if target_ver else ""
        query = f"""
            SELECT
                event_id,
                order_id,
                event_time,
                arrival_time,
                city,
                restaurant_id,
                CASE
                    WHEN city = '{city}'
                     AND arrival_time >= TIMESTAMPTZ '{start_iso}'
                     AND arrival_time < TIMESTAMPTZ '{end_iso}'
                     {ver_clause}
                    THEN order_value / {scale}
                    ELSE order_value
                END AS order_value,
                delivery_time_min,
                prep_time_min,
                driver_wait_min,
                status,
                payment_method,
                is_delayed,
                source_version
            FROM _observed_tmp
        """
        return con.sql(query)

    if suspect.fault_type == "delayed_arrival":
        # Estimate delay from observed lateness in the affected window
        est_rows = con.execute(f"""
            SELECT
                MEDIAN(EXTRACT(EPOCH FROM (arrival_time - event_time))) AS med_lateness
            FROM _observed_tmp
            WHERE city = '{city}'
              AND arrival_time >= TIMESTAMPTZ '{start_iso}'
              AND arrival_time < TIMESTAMPTZ '{end_iso}'
              AND EXTRACT(EPOCH FROM (arrival_time - event_time)) > 120
        """).fetchall()
        est_row = est_rows[0] if est_rows else None
        med_lateness = float(est_row[0]) if est_row and est_row[0] is not None else 1800.0
        # Subtract excess lateness (keeping ~15s normal ingestion lateness)
        subtract_sec = max(0, int(round(med_lateness - 15.0)))
        query = f"""
            SELECT
                event_id,
                order_id,
                event_time,
                CASE
                    WHEN city = '{city}'
                     AND arrival_time >= TIMESTAMPTZ '{start_iso}'
                     AND arrival_time < TIMESTAMPTZ '{end_iso}'
                     AND EXTRACT(EPOCH FROM (arrival_time - event_time)) > 120
                    THEN arrival_time - INTERVAL '{subtract_sec} seconds'
                    ELSE arrival_time
                END AS arrival_time,
                city,
                restaurant_id,
                order_value,
                delivery_time_min,
                prep_time_min,
                driver_wait_min,
                status,
                payment_method,
                is_delayed,
                source_version
            FROM _observed_tmp
        """
        return con.sql(query)

    raise ValueError(f"Unsupported fault_type: {suspect.fault_type}")
