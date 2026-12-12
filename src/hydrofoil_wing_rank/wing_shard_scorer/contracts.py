"""Contracts for exact rational hydrofoil wing shard scoring and Top-K ranking."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ScoringWeights:
    """Linear preference weights over normalized hydrofoil wing features."""

    w_lift_drag: float = 0.42
    w_chord_camber: float = 0.18
    w_takeoff_speed: float = 0.22
    w_shim_angle: float = 0.12
    w_cavitation_penalty: float = 0.35
    bias: float = 0.05
    version_epoch: int = 0

    def as_tuple(self) -> tuple[float, float, float, float, float]:
        return (
            float(self.w_lift_drag),
            float(self.w_chord_camber),
            float(self.w_takeoff_speed),
            float(self.w_shim_angle),
            float(self.w_cavitation_penalty),
        )

    @classmethod
    def from_tuple(
        cls,
        values: tuple[float, float, float, float, float],
        bias: float = 0.05,
        version_epoch: int = 0,
    ) -> ScoringWeights:
        return cls(
            w_lift_drag=float(values[0]),
            w_chord_camber=float(values[1]),
            w_takeoff_speed=float(values[2]),
            w_shim_angle=float(values[3]),
            w_cavitation_penalty=float(values[4]),
            bias=float(bias),
            version_epoch=int(version_epoch),
        )


@dataclass(frozen=True)
class ShardScoreSummary:
    """Exact rational reduction summary for a single candidate shard."""

    shard_id: int
    candidate_count: int
    mean_score: float
    mean_score_exact_str: str
    mean_cavitation_risk: float
    max_cavitation_risk: float
    exact_sum_numerator: int
    exact_sum_denominator: int
    batch_keys: tuple[str, ...]


@dataclass(frozen=True)
class RankedFoilEntry:
    """Single ranked hydrofoil wing entry with exact 12-decimal readout."""

    rank: int
    query_id: str
    race_class: str
    foil_sku: str
    query_seq: int
    shard_id: int
    batch_key: str
    score: float
    score_exact_str: str
    label_relevance: float
    feature_vector: tuple[float, float, float, float, float]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("feature_vector", None)
        return payload


@dataclass(frozen=True)
class TopKRankingResult:
    """Deterministic Top-K ranking output and per-shard rational summaries."""

    query_id: str
    top_k: tuple[RankedFoilEntry, ...]
    total_candidates: int
    shard_summaries: tuple[ShardScoreSummary, ...]
    version_epoch: int
    ranking_digest: str
