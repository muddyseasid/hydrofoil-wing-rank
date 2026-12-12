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

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_epoch": self.version_epoch,
            "evaluated_shards": self.evaluated_shards,
            "quarantined_shards": list(self.quarantined_shards),
            "shard_weights": {str(k): v for k, v in sorted(self.shard_weights.items())},
            "gate_passed": self.gate_passed,
            "drift_alert": self.drift_alert,
        }
