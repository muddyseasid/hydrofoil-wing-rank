"""Pairwise margin ranking-weight micro-batch gradient accumulator."""

from hydrofoil_wing_rank.aoa_rank_accum.contracts import (
    AoAAccumConfig,
    StagedGradientSummary,
    WeightUpdateSnapshot,
)
from hydrofoil_wing_rank.aoa_rank_accum.service import AoARankAccumulator

__all__ = [
    "AoAAccumConfig",
    "AoARankAccumulator",
    "StagedGradientSummary",
    "WeightUpdateSnapshot",
]
