"""Six-mode parity verifier, fault-replay suite, stall reconciliation audit, and benchmark."""

from hydrofoil_wing_rank.wing_parity_probe.contracts import (
    BenchmarkMetrics,
    ConditionEquivalenceReport,
    FaultReplayResult,
    ParityModeReport,
    SixModeParityResult,
    StallPerfMetrics,
    StallReconcileReport,
)
from hydrofoil_wing_rank.wing_parity_probe.service import (
    WingParityProbeService,
    build_stall_sea_scenario,
    build_synthetic_regatta_candidates,
    constant_shim_profile,
    wind_large_offset_profile,
)

__all__ = [
    "BenchmarkMetrics",
    "ConditionEquivalenceReport",
    "FaultReplayResult",
    "ParityModeReport",
    "SixModeParityResult",
    "StallPerfMetrics",
    "StallReconcileReport",
    "WingParityProbeService",
    "build_stall_sea_scenario",
    "build_synthetic_regatta_candidates",
    "constant_shim_profile",
    "wind_large_offset_profile",
]
