"""Hydrofoil carbon-wing micro-batch ranking and AoA preference alignment engine."""

from hydrofoil_wing_rank.pipeline import (
    BatchRankResponse,
    HydrofoilRankPipeline,
    load_default_config,
)

__version__ = "0.1.0"

__all__ = [
    "BatchRankResponse",
    "HydrofoilRankPipeline",
    "__version__",
    "load_default_config",
]
