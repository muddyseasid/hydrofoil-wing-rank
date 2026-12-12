"""Contracts for shifted offset-invariant hydrodynamic feature normalization."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class ShiftedMomentState:
    """Exact rational shifted sufficient statistics for one feature column."""

    count: int
    anchor: Fraction
    sum_delta: Fraction
    sum_sq_delta: Fraction

    @classmethod
    def empty(cls) -> ShiftedMomentState:
        zero = Fraction(0)
        return cls(count=0, anchor=zero, sum_delta=zero, sum_sq_delta=zero)


@dataclass(frozen=True)
class BucketNormStats:
    """Published normalization statistics for a (race_class, query_id) bucket."""

    bucket_key: str
    count: int
    anchor_ld: str
    anchor_camber: str
    anchor_takeoff: str
    mean_ld: float
    std_ld: float
    mean_camber: float
    std_camber: float
    mean_takeoff: float
    std_takeoff: float
    zero_var_flags: tuple[bool, bool, bool]
    version_epoch: int


@dataclass(frozen=True)
class NormalizedFoilFeature:
    """Normalized feature vector for a validated hydrofoil candidate."""

    candidate_key: tuple[str, str, int]
    query_id: str
    race_class: str
    foil_sku: str
    query_seq: int
    shard_id: int
    batch_key: str
    z_lift_drag: float
    z_chord_camber: float
    z_takeoff_speed: float
    shim_angle_deg: float
    wind_knots: float
    cavitation_risk: float
    label_relevance: float
    version_epoch: int

    @property
    def sort_key(self) -> tuple[str, str, int, str]:
        return (self.race_class, self.foil_sku, self.query_seq, self.query_id)


@dataclass(frozen=True)
class NormBatchOutput:
    """Normalized candidate batch and per-bucket summary statistics."""

    features: tuple[NormalizedFoilFeature, ...]
    bucket_stats: dict[str, BucketNormStats]
    empty_buckets: tuple[str, ...]
    version_epoch: int
