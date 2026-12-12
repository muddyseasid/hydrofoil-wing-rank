"""Six-mode parity verifier, fault-replay suite, and O(N) memory benchmark."""

from hydrofoil_wing_rank.wing_parity_probe.contracts import (
    BenchmarkMetrics,
    FaultReplayResult,
    ParityModeReport,
    SixModeParityResult,
)
from hydrofoil_wing_rank.wing_parity_probe.service import (
    WingParityProbeService,
    build_synthetic_regatta_candidates,
)

__all__ = [
    "BenchmarkMetrics",
    "FaultReplayResult",
    "ParityModeReport",
    "SixModeParityResult",
    "WingParityProbeService",
    "build_synthetic_regatta_candidates",
]
