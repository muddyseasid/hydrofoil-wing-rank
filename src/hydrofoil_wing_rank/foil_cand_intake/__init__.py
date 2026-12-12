"""Candidate hydrofoil carbon-wing intake and deterministic shard routing."""

from hydrofoil_wing_rank.foil_cand_intake.contracts import (
    CanonicalFoilCandidate,
    IntakeConfig,
    IntakeReport,
    RawFoilCandidate,
)
from hydrofoil_wing_rank.foil_cand_intake.service import (
    FoilCandidateIntakeService,
    canonical_shard_for_key,
)

__all__ = [
    "CanonicalFoilCandidate",
    "FoilCandidateIntakeService",
    "IntakeConfig",
    "IntakeReport",
    "RawFoilCandidate",
    "canonical_shard_for_key",
]
