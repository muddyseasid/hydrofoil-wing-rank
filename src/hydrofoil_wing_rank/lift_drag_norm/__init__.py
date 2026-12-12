"""Offset-invariant feature normalization for hydrofoil lift-drag profiles."""

from hydrofoil_wing_rank.lift_drag_norm.contracts import (
    BucketNormStats,
    NormBatchOutput,
    NormalizedFoilFeature,
    ShiftedMomentState,
)
from hydrofoil_wing_rank.lift_drag_norm.service import (
    LiftDragNormalizer,
    merge_shifted_moments,
)

__all__ = [
    "BucketNormStats",
    "LiftDragNormalizer",
    "NormBatchOutput",
    "NormalizedFoilFeature",
    "ShiftedMomentState",
    "merge_shifted_moments",
]
