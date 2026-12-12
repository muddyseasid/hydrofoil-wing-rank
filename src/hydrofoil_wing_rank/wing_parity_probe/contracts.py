"""Contracts for six-mode parity verification, fault replay, and benchmarks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ParityModeReport:
    """Deterministic output digest for a single execution mode."""

    mode: str
    top_k_skus: tuple[str, ...]
    top_k_scores: tuple[str, ...]
    updated_weights: tuple[float, float, float, float, float]
    digest: str
    matches_reference: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "top_k_skus": list(self.top_k_skus),
            "top_k_scores": list(self.top_k_scores),
            "updated_weights": list(self.updated_weights),
        }


@dataclass(frozen=True)
class SixModeParityResult:
    """Result of comparing single, micro, full, shuffled, sharded, and padded modes."""

    all_matched: bool
    reference_digest: str
    candidate_count: int
    modes: tuple[ParityModeReport, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "all_matched": self.all_matched,
            "reference_digest": self.reference_digest,
            "candidate_count": self.candidate_count,
            "modes": [m.to_dict() for m in self.modes],
        }


@dataclass(frozen=True)
class FaultReplayResult:
    """Result of end-to-end parity, retraction, rollback, and quarantine replay."""

    parity_passed: bool
    idempotent_replay_ok: bool
    conflict_detected: bool
    stale_version_fenced: bool
    retraction_matches_clean: bool
    rollback_fenced_all_modules: bool
    quarantine_triggered: bool
    all_passed: bool
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BenchmarkMetrics:
    """Throughput, P95 latency, and tracemalloc O(N) memory metrics."""

    items: int
    batches: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_batch_ms: float
    peak_memory_kib: float
    bytes_per_item: float
    memory_linear_ok: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
