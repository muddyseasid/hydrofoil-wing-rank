"""Cavitation stall drift gate, safe shard weighting, and outlier quarantine."""

from hydrofoil_wing_rank.cavitation_gate.contracts import (
    CavitationGateConfig,
    GateDecision,
    ShardHealthStatus,
    StalledFoilRecord,
)
from hydrofoil_wing_rank.cavitation_gate.service import (
    CavitationGateService,
    safe_softmax_weights,
)

__all__ = [
    "CavitationGateConfig",
    "CavitationGateService",
    "GateDecision",
    "ShardHealthStatus",
    "StalledFoilRecord",
    "safe_softmax_weights",
]
