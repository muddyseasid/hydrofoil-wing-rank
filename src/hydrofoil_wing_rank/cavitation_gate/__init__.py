"""Cavitation stall drift gate, safe shard weighting, and outlier quarantine."""

from hydrofoil_wing_rank.cavitation_gate.contracts import (
    CavitationGateConfig,
    GateDecision,
    ShardHealthStatus,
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
    "safe_softmax_weights",
]
