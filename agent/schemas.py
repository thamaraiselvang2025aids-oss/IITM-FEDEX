"""Schemas, contracts, and scoring definitions for the RCA pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Literal, Optional
import pyarrow as pa


ORDER_EVENTS_SCHEMA = pa.schema(
    [
        pa.field("event_id", pa.string(), nullable=False),
        pa.field("order_id", pa.string(), nullable=False),
        pa.field("event_time", pa.timestamp("ms", tz="UTC"), nullable=False),
        pa.field("arrival_time", pa.timestamp("ms", tz="UTC"), nullable=False),
        pa.field("city", pa.string(), nullable=False),
        pa.field("restaurant_id", pa.string(), nullable=False),
        pa.field("order_value", pa.float64(), nullable=False),
        pa.field("delivery_time_min", pa.float64(), nullable=False),
        pa.field("prep_time_min", pa.float64(), nullable=False),
        pa.field("driver_wait_min", pa.float64(), nullable=False),
        pa.field("status", pa.string(), nullable=False),
        pa.field("payment_method", pa.string(), nullable=False),
        pa.field("is_delayed", pa.bool_(), nullable=False),
        pa.field("source_version", pa.string(), nullable=False),
    ]
)

FaultType = Literal["duplicate_events", "unit_change", "delayed_arrival"]
MetricName = Literal["order_count", "revenue", "avg_order_value", "p95_lateness"]


@dataclass
class MetricChange:
    absolute: float
    relative_pct: float
    direction: Literal["increase", "decrease", "unchanged"]


@dataclass
class AnomalyFingerprint:
    fingerprint_id: str
    metric: MetricName
    city: str
    start_time: str
    baseline: float
    observed: float
    change: MetricChange

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PredictedEffect:
    metric: MetricName
    expected_direction: Literal["increase", "decrease"]
    expected_magnitude_pct: float


@dataclass
class Suspect:
    suspect_id: str
    fault_type: FaultType
    parameters: Dict[str, Any]
    predicted_effects: List[PredictedEffect] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MetricScore:
    F: float
    R: float
    residue: float
    confidence_score: float


@dataclass
class JudgeOutput:
    round: int
    metric_scores: Dict[str, MetricScore]
    F: float
    R: float
    confidence_score: float
    residue: float
    evidence: List[str]
    decision: Literal["accept", "retry_investigator"]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def clip(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def score_flagged_metrics(
    flagged_metrics: List[str],
    baseline: Dict[str, float],
    observed: Dict[str, float],
    injected: Dict[str, float],
    removed: Dict[str, float],
) -> Dict[str, Any]:
    """Compute F, R, residue, and confidence_score only for detector-flagged metrics.

    For each flagged metric:
      F = clip(1 - |O - I| / |O - B|, 0, 1)
      R = clip(1 - |X - B| / |O - B|, 0, 1)
      residue = 1 - R
      confidence_score = 100 * (F + R) / 2
    Overall F, R, residue, and confidence_score are the averages across flagged metrics.
    """
    if not flagged_metrics:
        raise ValueError("flagged_metrics must be non-empty")

    metric_scores: Dict[str, MetricScore] = {}
    for metric in flagged_metrics:
        b = baseline[metric]
        o = observed[metric]
        i = injected[metric]
        x = removed[metric]
        denom = abs(o - b)
        if denom == 0:
            raise ValueError(f"Flagged metric '{metric}' has |O - B| == 0")
        f_score = clip(1.0 - abs(o - i) / denom, 0.0, 1.0)
        r_score = clip(1.0 - abs(x - b) / denom, 0.0, 1.0)
        residue = 1.0 - r_score
        conf = 100.0 * (f_score + r_score) / 2.0
        metric_scores[metric] = MetricScore(
            F=f_score, R=r_score, residue=residue, confidence_score=conf
        )

    avg_f = sum(m.F for m in metric_scores.values()) / len(metric_scores)
    avg_r = sum(m.R for m in metric_scores.values()) / len(metric_scores)
    avg_residue = 1.0 - avg_r
    avg_conf = 100.0 * (avg_f + avg_r) / 2.0
    return {
        "metric_scores": metric_scores,
        "F": avg_f,
        "R": avg_r,
        "residue": avg_residue,
        "confidence_score": avg_conf,
    }
