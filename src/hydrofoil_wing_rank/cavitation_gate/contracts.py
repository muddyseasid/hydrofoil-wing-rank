"""Contracts for ventilation/cavitation stall drift gating and shard quarantine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CavitationGateConfig:
    """Thresholds and temperature settings for shard cavitation gating."""

    stall_risk_threshold: float = 0.78
    drift_z_threshold: float = 2.5
    softmax_temperature: float = 1.0
    min_shard_weight: float = 0.05
    quarantine_consecutive_limit: int = 1
    # Candidate-level (individual foil) stall screen. ``foil_stall_risk_threshold``
    # falls back to ``stall_risk_threshold`` when left as ``None``.
    foil_stall_risk_threshold: float | None = None
    # Robust median/MAD cutoff (standardized robust z) for gross raw-feature
    # outliers; <= 0 disables the extreme-measurement rule.
    extreme_feature_z: float = 6.0
    # Minimum number of healthy eligible wings required for a stable selection.
    min_healthy_candidates: int = 1

    def validate(self) -> None:
        if not (0.0 < self.stall_risk_threshold <= 1.5):
            raise ValueError("stall_risk_threshold must be in (0, 1.5]")
        if self.drift_z_threshold <= 0.0:
            raise ValueError("drift_z_threshold must be > 0")
        if self.softmax_temperature <= 0.0:
            raise ValueError("softmax_temperature must be > 0")
        if not (0.0 <= self.min_shard_weight <= 1.0):
            raise ValueError("min_shard_weight must be in [0, 1]")
        if self.quarantine_consecutive_limit < 1:
            raise ValueError("quarantine_consecutive_limit must be >= 1")
        if self.foil_stall_risk_threshold is not None and not (
            0.0 < self.foil_stall_risk_threshold <= 1.5
        ):
            raise ValueError("foil_stall_risk_threshold must be in (0, 1.5] or None")
        if self.extreme_feature_z < 0.0:
            raise ValueError("extreme_feature_z must be >= 0")
        if self.min_healthy_candidates < 1:
            raise ValueError("min_healthy_candidates must be >= 1")

    @property
    def effective_foil_stall_threshold(self) -> float:
        """Threshold used by the per-foil stall screen (defaults to shard threshold)."""
        if self.foil_stall_risk_threshold is not None:
            return float(self.foil_stall_risk_threshold)
        return float(self.stall_risk_threshold)


@dataclass(frozen=True)
class StalledFoilRecord:
    """Candidate-level marker for one individual stalled / corrupted wing foil."""

    race_class: str
    foil_sku: str
    query_seq: int
    query_id: str
    shard_id: int
    reason: str
    cavitation_risk: float
    evidence: dict[str, float]

    @property
    def sort_key(self) -> tuple[str, str, int, str]:
        return (self.race_class, self.foil_sku, int(self.query_seq), self.query_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "race_class": self.race_class,
            "foil_sku": self.foil_sku,
            "query_seq": self.query_seq,
            "query_id": self.query_id,
            "shard_id": self.shard_id,
            "reason": self.reason,
            "cavitation_risk": self.cavitation_risk,
            "evidence": dict(self.evidence),
            "sort_key": list(self.sort_key),
        }


@dataclass(frozen=True)
class ShardHealthStatus:
    """Health and reliability weight assessment for one candidate shard."""

    shard_id: int
    mean_cavitation_risk: float
    max_cavitation_risk: float
    drift_score: float
    reliability_weight: float
    quarantined: bool
    reason: str


@dataclass(frozen=True)
class GateDecision:
    """Aggregated cavitation gate outcome for a ranking version epoch."""

    version_epoch: int
    evaluated_shards: int
    quarantined_shards: tuple[int, ...]
    shard_weights: dict[int, float]
    shard_statuses: tuple[ShardHealthStatus, ...]
    gate_passed: bool
    drift_alert: bool
    stalled_foils: tuple[StalledFoilRecord, ...] = ()

    @property
    def stalled_foil_keys(self) -> tuple[tuple[str, str, int, str], ...]:
        """Canonical sort keys of individually quarantined wing foils."""
        return tuple(record.sort_key for record in self.stalled_foils)

    @property
    def stalled_sku_set(self) -> frozenset[str]:
        """Set of stalled / corrupted foil SKUs."""
        return frozenset(record.foil_sku for record in self.stalled_foils)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_epoch": self.version_epoch,
            "evaluated_shards": self.evaluated_shards,
            "quarantined_shards": list(self.quarantined_shards),
            "shard_weights": {str(k): v for k, v in sorted(self.shard_weights.items())},
            "gate_passed": self.gate_passed,
            "drift_alert": self.drift_alert,
            "stalled_foils": [record.to_dict() for record in self.stalled_foils],
            "stalled_foil_count": len(self.stalled_foils),
            "stalled_skus": sorted(self.stalled_sku_set),
        }
