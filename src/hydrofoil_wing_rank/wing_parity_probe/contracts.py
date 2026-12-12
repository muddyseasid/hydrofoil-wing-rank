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


@dataclass(frozen=True)
class ConditionEquivalenceReport:
    """One operating-condition profile's containment and reconciliation verdicts."""

    profile: str
    perturbation: str
    candidate_count: int
    stall_count: int
    reference_digest: str
    reference_top_skus: tuple[str, ...]
    reference_top_scores: tuple[str, ...]
    reference_weights: tuple[float, float, float, float, float]
    contained_digest: str
    contained_top_skus: tuple[str, ...]
    contained_weights: tuple[float, float, float, float, float]
    reconciled_digest: str
    reconciled_top_skus: tuple[str, ...]
    reconciled_weights: tuple[float, float, float, float, float]
    six_mode_parity_ok: bool
    shard_digests: dict[str, str]
    flagged_skus: tuple[str, ...]
    flagged_reasons: dict[str, str]
    healthy_sibling_skus_preserved: tuple[str, ...]
    cross_condition_digest: str | None
    containment_equivalent: bool
    reconciliation_equivalent: bool
    condition_parity_ok: bool
    passed: bool
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StallPerfMetrics:
    """Adjudicated thousand-wing time and peak-memory gates."""

    items: int
    injected_stalls: int
    pipeline_elapsed_ms: float
    throughput_items_per_sec: float
    clean_reference_elapsed_ms: float
    containment_equivalent: bool
    peak_memory_kib: float
    bytes_per_item: float
    bench_elapsed_ms: float
    bench_peak_memory_kib: float
    bench_memory_linear_ok: bool
    max_pipeline_ms: float
    max_peak_memory_kib: float
    time_gate_passed: bool
    memory_gate_passed: bool
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StallReconcileReport:
    """End-to-end stall containment, rollback reconciliation, and condition evidence."""

    schema: str
    generated_at: int
    sea_area: str
    top_k: int
    profiles: tuple[ConditionEquivalenceReport, ...]
    all_profiles_passed: bool
    rollback_audit_ok: bool
    rollback_detail: dict[str, Any]
    performance: StallPerfMetrics
    clause_verdicts: dict[str, bool]
    all_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
