"""Contracts for angle-of-attack pairwise margin ranking gradient accumulation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AoAAccumConfig:
    """Hyperparameters for pairwise margin ranking weight updates."""

    margin: float = 0.25
    base_lr: float = 0.04
    regatta_decay: float = 0.1
    l2_clip_norm: float = 1.0
    weight_decay: float = 0.002
    min_relevance_gap: float = 0.05

    def validate(self) -> None:
        if self.margin <= 0.0:
            raise ValueError("margin must be > 0")
        if self.base_lr <= 0.0:
            raise ValueError("base_lr must be > 0")
        if self.regatta_decay < 0.0:
            raise ValueError("regatta_decay must be >= 0")
        if self.l2_clip_norm <= 0.0:
            raise ValueError("l2_clip_norm must be > 0")
        if self.weight_decay < 0.0:
            raise ValueError("weight_decay must be >= 0")
        if self.min_relevance_gap <= 0.0:
            raise ValueError("min_relevance_gap must be > 0")


@dataclass(frozen=True)
class StagedGradientSummary:
    """Summary of currently staged pairwise ranking gradients before commit."""

    staged_pairs: int
    active_margin_pairs: int
    staged_batches: tuple[str, ...]
    raw_l2_norm: float
    clipped_l2_norm: float
    was_clipped: bool
    grad_vector: tuple[float, float, float, float, float]
    version_epoch: int


@dataclass(frozen=True)
class WeightUpdateSnapshot:
    """Immutable snapshot of updated angle-of-attack foil preference weights."""

    step_index: int
    version_epoch: int
    effective_lr: float
    weights: tuple[float, float, float, float, float]
    grad_norm_before_clip: float
    grad_norm_after_clip: float
    pairs_used: int
    commit_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "version_epoch": self.version_epoch,
            "effective_lr": self.effective_lr,
            "weights": list(self.weights),
            "grad_norm_before_clip": self.grad_norm_before_clip,
            "grad_norm_after_clip": self.grad_norm_after_clip,
            "pairs_used": self.pairs_used,
            "commit_digest": self.commit_digest,
        }
