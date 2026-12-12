"""Six-mode parity probe, fault-replay verification, and tracemalloc benchmark."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import math
import random
import time
import tracemalloc
from pathlib import Path
from typing import Any, Sequence

from hydrofoil_wing_rank.aoa_rank_accum import AoAAccumConfig, AoARankAccumulator
from hydrofoil_wing_rank.cavitation_gate import CavitationGateConfig, CavitationGateService
from hydrofoil_wing_rank.foil_cand_intake import (
    FoilCandidateIntakeService,
    IntakeConfig,
    RawFoilCandidate,
    canonical_shard_for_key,
)
from hydrofoil_wing_rank.foil_version_db import FoilVersionLedger
from hydrofoil_wing_rank.lift_drag_norm import LiftDragNormalizer
from hydrofoil_wing_rank.pipeline import HydrofoilRankPipeline
from hydrofoil_wing_rank.wing_parity_probe.contracts import (
    BenchmarkMetrics,
    ConditionEquivalenceReport,
    FaultReplayResult,
    ParityModeReport,
    SixModeParityResult,
    StallPerfMetrics,
    StallReconcileReport,
)
from hydrofoil_wing_rank.wing_shard_scorer import ScoringWeights, WingShardScorer


def build_synthetic_regatta_candidates(
    count: int = 24,
    seed: int = 1518,
    query_id: str = "regatta-q1",
    batch_key: str = "regatta-b1",
    base_ts: int = 1735680000,
) -> tuple[RawFoilCandidate, ...]:
    """Generate deterministic windsurfing hydrofoil wing candidates."""
    rng = random.Random(seed)
    race_classes = ("slalom", "course_race")
    records: list[RawFoilCandidate] = []
    for idx in range(count):
        area = round(540.0 + (idx % 9) * 85.0 + rng.uniform(-12.0, 12.0), 3)
        aspect = round(8.2 + (idx % 6) * 0.85 + rng.uniform(-0.15, 0.15), 3)
        ld_ratio = round(15.5 + aspect * 0.72 + rng.uniform(-0.4, 0.4), 4)
        records.append(
            RawFoilCandidate(
                query_id=query_id,
                race_class=race_classes[idx % 2],
                foil_sku=f"CF-WING-{idx + 101:04d}",
                query_seq=idx,
                catalog_ts=base_ts + idx * 10,
                front_wing_area_cm2=area,
                aspect_ratio=aspect,
                stabilizer_shim_deg=round(-1.5 + (idx % 7) * 0.5, 3),
                wind_knots=round(12.0 + (idx % 5) * 3.2, 3),
                rider_weight_kg=round(72.0 + (idx % 4) * 5.5, 3),
                lift_drag_ratio=ld_ratio,
                chord_camber_pct=round(3.1 + (idx % 5) * 0.55, 4),
                takeoff_knots=round(11.8 - area * 0.0032 + rng.uniform(-0.2, 0.2), 4),
                cavitation_risk=round(0.08 + (idx % 5) * 0.06, 4),
                in_stock=True,
                is_padding=False,
                batch_key=batch_key,
                label_relevance=round(min(0.98, max(0.08, 0.2 + (ld_ratio - 18.0) * 0.08)), 4),
            )
        )
    return tuple(records)


def _with_padding_and_noise(
    base: Sequence[RawFoilCandidate], cutoff_ts: int
) -> list[RawFoilCandidate]:
    """Interleave masked padding slots, future rows, and NaN records."""
    padded: list[RawFoilCandidate] = []
    for idx, cand in enumerate(base):
        padded.append(cand)
        if idx % 3 == 0:
            padded.append(replace(cand, foil_sku=f"PAD-{idx:04d}", query_seq=10000 + idx, lift_drag_ratio=999.0, is_padding=True))
        if idx % 5 == 0:
            padded.append(replace(cand, foil_sku=f"FUTURE-{idx:04d}", query_seq=20000 + idx, catalog_ts=cutoff_ts + 3600))
            padded.append(replace(cand, foil_sku=f"NAN-{idx:04d}", query_seq=30000 + idx, wind_knots=float("nan")))
    return padded


STALL_AUDIT_CUTOFF_TS = 1735689600
STALL_AUDIT_WIND_OFFSET_KNOTS = 30.0
STALL_AUDIT_CONST_SHIM_DEG = 2.5


def wind_large_offset_profile(
    candidates: Sequence[RawFoilCandidate],
    offset_knots: float = STALL_AUDIT_WIND_OFFSET_KNOTS,
    max_wind_knots: float = 55.0,
) -> list[RawFoilCandidate]:
    """Apply a large constant wind-sensor offset while staying inside the envelope."""
    return [
        replace(c, wind_knots=round(min(max_wind_knots, float(c.wind_knots) + offset_knots), 3))
        for c in candidates
    ]


def constant_shim_profile(
    candidates: Sequence[RawFoilCandidate],
    shim_deg: float = STALL_AUDIT_CONST_SHIM_DEG,
) -> list[RawFoilCandidate]:
    """Hold the stabilizer shim AoA constant for the whole fleet (fixed rig)."""
    return [replace(c, stabilizer_shim_deg=float(shim_deg)) for c in candidates]


def build_stall_sea_scenario(
    count: int = 36,
    stall_count: int = 3,
    seed: int = 2611,
    query_id: str = "test-sea-stall-q",
    base_ts: int = 1735680000,
    shard_count: int = 4,
) -> tuple[tuple[RawFoilCandidate, ...], tuple[RawFoilCandidate, ...], dict[str, Any]]:
    """Build the deterministic "test sea area" stall batch.

    Returns the healthy fleet, the seeded stalled/extreme foils, and routing
    metadata (each stall is routed onto a shard that also carries a known healthy
    sibling, so surgical per-foil containment can be distinguished from a coarse
    whole-shard stop).
    """
    healthy = build_synthetic_regatta_candidates(
        count=max(6, int(count)),
        seed=int(seed),
        query_id=query_id,
        batch_key="sea-healthy",
        base_ts=int(base_ts),
    )
    raw_by_sku = {c.foil_sku: c for c in healthy}
    routed = FoilCandidateIntakeService(IntakeConfig(shard_count=int(shard_count))).ingest(healthy)
    canonical_by_sku = {c.foil_sku: c for c in routed.accepted}

    stalls: list[RawFoilCandidate] = []
    sibling_map: dict[str, list[str]] = {}
    for i in range(max(1, int(stall_count))):
        anchor = healthy[(i * 7 + 3) % len(healthy)]
        anchor_canon = canonical_by_sku[anchor.foil_sku]
        target_shard = anchor_canon.shard_id
        stall_sku = f"CF-STALL-{i + 1:04d}"
        stall_seq = 90000 + i * 1000
        # Find a canonical key that routes the stall onto the anchor's shard.
        for probe_seq in range(stall_seq, stall_seq + 200):
            if (
                canonical_shard_for_key(
                    anchor.race_class, stall_sku, probe_seq, int(shard_count)
                )
                == target_shard
            ):
                stall_seq = probe_seq
                break
        siblings = sorted(
            c.foil_sku for c in routed.accepted if c.shard_id == target_shard
        )
        sibling_map[stall_sku] = siblings
        stalls.append(
            replace(
                raw_by_sku[anchor.foil_sku],
                query_id=query_id,
                race_class=anchor.race_class,
                foil_sku=stall_sku,
                query_seq=stall_seq,
                front_wing_area_cm2=anchor.front_wing_area_cm2,
                aspect_ratio=anchor.aspect_ratio,
                stabilizer_shim_deg=anchor.stabilizer_shim_deg,
                wind_knots=anchor.wind_knots,
                rider_weight_kg=anchor.rider_weight_kg,
                # Extreme corrupted readings alongside the cavitation stall.
                lift_drag_ratio=1.0e8 + i * 1.0e6,
                chord_camber_pct=120.0 + i,
                takeoff_knots=0.05 + i * 0.01,
                cavitation_risk=round(0.93 + i * 0.01, 4),
                in_stock=True,
                is_padding=False,
                batch_key="sea-stall",
                label_relevance=0.97,
                # Keep stall rows inside the causal window even when the healthy
                # fleet's own base timestamp is near the cutoff (1000-wing perf).
                catalog_ts=min(
                    STALL_AUDIT_CUTOFF_TS - 1,
                    STALL_AUDIT_CUTOFF_TS - 200 + i * 10,
                ),
            )
        )

    meta = {
        "query_id": query_id,
        "seed": int(seed),
        "shard_count": int(shard_count),
        "stall_skus": tuple(s.foil_sku for s in stalls),
        "stall_shard_siblings": sibling_map,
        "cutoff_ts": STALL_AUDIT_CUTOFF_TS,
    }
    return healthy, tuple(stalls), meta


class WingParityProbeService:
    """Verifies six-mode batch invariance, fault recovery, and linear memory."""

    def __init__(
        self,
        intake_config: IntakeConfig | None = None,
        scoring_weights: ScoringWeights | None = None,
        aoa_config: AoAAccumConfig | None = None,
        gate_config: CavitationGateConfig | None = None,
    ) -> None:
        self._intake_cfg = intake_config or IntakeConfig()
        self._weights = scoring_weights or ScoringWeights()
        self._aoa_cfg = aoa_config or AoAAccumConfig()
        self._gate_cfg = gate_config or CavitationGateConfig()

    def _run_chunked_mode(
        self, mode_name: str, chunks: Sequence[Sequence[RawFoilCandidate]], top_k: int
    ) -> ParityModeReport:
        intake = FoilCandidateIntakeService(self._intake_cfg)
        normalizer = LiftDragNormalizer(version_epoch=0)
        scorer = WingShardScorer(self._weights)
        gate = CavitationGateService(self._gate_cfg, version_epoch=0)
        accum = AoARankAccumulator(self._weights.as_tuple(), self._aoa_cfg, version_epoch=0)

        for idx, chunk in enumerate(chunks):
            normalizer.stage_candidates(intake.ingest(chunk).accepted, f"{mode_name}-c{idx}", 0)

        norm_out = normalizer.finalize_staged()
        scorer.ingest_features(norm_out.features, f"{mode_name}-norm", 0)
        dec = gate.evaluate_shards(scorer.summarize_shards(), 0)
        ranking = scorer.rank_top_k(top_k=top_k, shard_weights=dec.shard_weights, quarantined_shards=dec.quarantined_shards)
        full_rank = scorer.rank_top_k(top_k=max(1, len(norm_out.features)), shard_weights=dec.shard_weights, quarantined_shards=dec.quarantined_shards)
        accum.stage_entries(full_rank.top_k, f"{mode_name}-rank", 0)
        update = accum.apply_staged_update(next_version_epoch=1)

        digest = hashlib.sha256(f"{ranking.ranking_digest}|{update.commit_digest}".encode("utf-8")).hexdigest()
        return ParityModeReport(
            mode=mode_name,
            top_k_skus=tuple(e.foil_sku for e in ranking.top_k),
            top_k_scores=tuple(e.score_exact_str for e in ranking.top_k),
            updated_weights=update.weights,
            digest=digest,
            matches_reference=True,
        )

    def verify_six_mode_parity(
        self, candidates: Sequence[RawFoilCandidate] | None = None, top_k: int = 5
    ) -> SixModeParityResult:
        """Compare single, micro, full, shuffled, sharded, and padded execution."""
        base = tuple(candidates) if candidates is not None else build_synthetic_regatta_candidates(24)
        shuffled_list = list(base)
        random.Random(2026).shuffle(shuffled_list)

        prelim = FoilCandidateIntakeService(self._intake_cfg).ingest(base)
        key_to_raw = {(c.race_class, c.foil_sku, c.query_seq): c for c in base}
        by_shard: dict[int, list[RawFoilCandidate]] = {}
        for can in prelim.accepted:
            by_shard.setdefault(can.shard_id, []).append(key_to_raw[can.canonical_key])
        sharded_chunks = [by_shard[sid] for sid in sorted(by_shard.keys())]
        padded_list = _with_padding_and_noise(base, self._intake_cfg.causal_cutoff_ts)

        modes: list[tuple[str, Sequence[Sequence[RawFoilCandidate]]]] = [
            ("full_batch", [base]),
            ("single", [[item] for item in base]),
            ("micro_batch", [base[i : i + 3] for i in range(0, len(base), 3)]),
            ("shuffled", [shuffled_list[i : i + 4] for i in range(0, len(shuffled_list), 4)]),
            ("sharded", sharded_chunks),
            ("padded", [padded_list[i : i + 5] for i in range(0, len(padded_list), 5)]),
        ]
        reports = [self._run_chunked_mode(name, chunks, top_k) for name, chunks in modes]
        ref = reports[0]
        checked = tuple(
            replace(
                rep,
                matches_reference=(
                    rep.digest == ref.digest
                    and rep.top_k_skus == ref.top_k_skus
                    and rep.top_k_scores == ref.top_k_scores
                    and rep.updated_weights == ref.updated_weights
                ),
            )
            for rep in reports
        )
        return SixModeParityResult(all(r.matches_reference for r in checked), ref.digest, len(base), checked)

    def run_fault_replay(self, db_path: str = ":memory:") -> FaultReplayResult:
        """Execute parity, idempotency, retraction, rollback fence, and quarantine checks."""
        parity = self.verify_six_mode_parity(top_k=5)
        ledger = FoilVersionLedger(db_path=db_path, initial_weights=self._weights.as_tuple())
        try:
            b1 = build_synthetic_regatta_candidates(12, seed=101, batch_key="batch-a")
            b2 = build_synthetic_regatta_candidates(12, seed=202, batch_key="batch-b")
            w1, w2 = (0.43, 0.19, 0.21, 0.13, 0.34), (0.45, 0.20, 0.20, 0.14, 0.33)

            c1 = ledger.commit_rank_batch("batch-a", "hash-a", 0, w1, "dig-1", len(b1))
            c1_dup = ledger.commit_rank_batch("batch-a", "hash-a", 0, w1, "dig-1", len(b1))
            c1_bad = ledger.commit_rank_batch("batch-a", "hash-mut", 0, w1, "dig-1", len(b1))
            c_stale = ledger.commit_rank_batch("batch-stale", "hash-s", 0, w1, "dig-s", 4)

            intake = FoilCandidateIntakeService(self._intake_cfg)
            n_clean, s_clean = LiftDragNormalizer(0), WingShardScorer(self._weights)
            n_clean.stage_candidates(intake.ingest(b1).accepted, "batch-a", 0)
            s_clean.ingest_features(n_clean.finalize_staged().features, "batch-a", 0)
            clean_rank = s_clean.rank_top_k(top_k=5)

            n_ret, s_ret = LiftDragNormalizer(0), WingShardScorer(self._weights)
            n_ret.stage_candidates(intake.ingest(b1).accepted, "batch-a", 0)
            n_ret.stage_candidates(intake.ingest(b2).accepted, "batch-b", 0)
            n_ret.retract_batch("batch-b")
            s_ret.ingest_features(n_ret.finalize_staged().features, "batch-a", 0)
            retraction_ok = clean_rank.ranking_digest == s_ret.rank_top_k(top_k=5).ranking_digest

            ledger.commit_rank_batch("batch-b", "hash-b", 1, w2, "dig-2", len(b2))
            rb = ledger.rollback_to_epoch(0)
            norm, scorer = LiftDragNormalizer(2), WingShardScorer(ScoringWeights.from_tuple(w2, version_epoch=2))
            accum, gate = AoARankAccumulator(w2, version_epoch=2), CavitationGateService(self._gate_cfg, 2)
            norm.reset_for_version(rb.new_active_epoch)
            scorer.reset_for_version(rb.new_active_epoch, ScoringWeights.from_tuple(rb.restored_weights, version_epoch=rb.new_active_epoch))
            accum.rollback_to_version(rb.new_active_epoch, rb.restored_weights)
            gate.reset_for_version(rb.new_active_epoch)

            fenced = 0
            for call in (
                lambda: norm.stage_candidates(intake.ingest(b1).accepted, "old", 2),
                lambda: accum.stage_entries(clean_rank.top_k, "old", 2),
                lambda: gate.evaluate_shards(clean_rank.shard_summaries, 2),
            ):
                try:
                    call()
                except ValueError:
                    fenced += 1
            rollback_ok = fenced == 3 and accum.current_weights == rb.restored_weights and not accum.staged_batch_keys()

            stall_item = replace(b1[0], foil_sku="CF-STALL-9999", query_seq=999, cavitation_risk=0.94, batch_key="stall")
            n_q, s_q, g_q = LiftDragNormalizer(0), WingShardScorer(self._weights), CavitationGateService(self._gate_cfg, 0)
            n_q.stage_candidates(intake.ingest([*b1, stall_item]).accepted, "stall", 0)
            s_q.ingest_features(n_q.finalize_staged().features, "stall", 0)
            q_dec = g_q.evaluate_shards(s_q.summarize_shards(), 0)
            quarantine_ok = bool(q_dec.quarantined_shards) and all(q_dec.shard_weights[s] == 0.0 for s in q_dec.quarantined_shards)

            checks = (
                parity.all_matched,
                c1.status == "committed" and c1_dup.status == "idempotent_replay",
                c1_bad.status == "conflict",
                c_stale.status == "stale_version",
                retraction_ok,
                rollback_ok,
                quarantine_ok,
            )
            return FaultReplayResult(
                *checks,
                all_passed=all(checks),
                details={"reference_digest": parity.reference_digest, "rollback_new_epoch": rb.new_active_epoch, "quarantined_shards": list(q_dec.quarantined_shards)},
            )
        finally:
            ledger.close()

    def run_benchmark(self, items: int = 400, batches: int = 8) -> BenchmarkMetrics:
        """Measure throughput, P95 micro-batch latency, and tracemalloc O(N) memory."""
        total_items = max(16, int(items))
        per_batch = max(1, total_items // max(1, min(int(batches), total_items)))
        dataset = build_synthetic_regatta_candidates(total_items, seed=909)
        chunks = [dataset[i : i + per_batch] for i in range(0, len(dataset), per_batch)]

        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        tracemalloc.reset_peak()

        intake, norm = FoilCandidateIntakeService(self._intake_cfg), LiftDragNormalizer(0)
        scorer, gate = WingShardScorer(self._weights), CavitationGateService(self._gate_cfg, 0)
        latencies: list[float] = []
        t0 = time.perf_counter()
        for idx, chunk in enumerate(chunks):
            bt0 = time.perf_counter()
            norm_out = norm.normalize_candidates(intake.ingest(chunk).accepted)
            scorer.reset_for_version(0, self._weights)
            scorer.ingest_features(norm_out.features, f"bench-{idx}", 0)
            dec = gate.evaluate_shards(scorer.summarize_shards(), 0)
            scorer.rank_top_k(top_k=5, shard_weights=dec.shard_weights)
            latencies.append((time.perf_counter() - bt0) * 1000.0)
        elapsed_ms = max(0.001, (time.perf_counter() - t0) * 1000.0)
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()

        sorted_lat = sorted(latencies)
        p95 = sorted_lat[min(len(sorted_lat) - 1, int(math.ceil(0.95 * len(sorted_lat))) - 1)]
        bytes_per_item = peak_bytes / float(len(dataset))
        return BenchmarkMetrics(
            items=len(dataset),
            batches=len(chunks),
            elapsed_ms=round(elapsed_ms, 3),
            throughput_items_per_sec=round(len(dataset) / (elapsed_ms / 1000.0), 2),
            p95_batch_ms=round(p95, 3),
            peak_memory_kib=round(peak_bytes / 1024.0, 2),
            bytes_per_item=round(bytes_per_item, 2),
            memory_linear_ok=bytes_per_item < 65536.0,
        )

    @staticmethod
    def _initial_weight_tuple(config: dict[str, Any] | None) -> tuple[float, float, float, float, float]:
        scoring = (config or {}).get("scoring", {})
        return (
            float(scoring.get("w_lift_drag", 0.42)),
            float(scoring.get("w_chord_camber", 0.18)),
            float(scoring.get("w_takeoff_speed", 0.22)),
            float(scoring.get("w_shim_angle", 0.12)),
            float(scoring.get("w_cavitation_penalty", 0.35)),
        )

    def _run_performance_adjudication(
        self,
        items: int,
        stall_count: int,
        config: dict[str, Any] | None,
        max_pipeline_ms: float,
        max_peak_memory_kib: float,
    ) -> StallPerfMetrics:
        """Measure the full containment pipeline at scale plus tracemalloc peak."""
        total = max(64, int(items))
        base_ts = STALL_AUDIT_CUTOFF_TS - total * 10 - 100
        healthy, stalls, _meta = build_stall_sea_scenario(
            count=total,
            stall_count=max(1, int(stall_count)),
            seed=909,
            query_id="perf-sea-q",
            base_ts=base_ts,
        )
        injected = len(stalls)

        # Timed containment run (no tracemalloc overhead).
        timed = HydrofoilRankPipeline(db_path=":memory:", config=config)
        try:
            t0 = time.perf_counter()
            contained_res = timed.ingest_and_rank_batch(
                "perf-stall-contained", [*healthy, *stalls], expected_epoch=0, top_k=10
            )
            pipeline_ms = (time.perf_counter() - t0) * 1000.0
            flagged = int(contained_res.gate_decision.get("stalled_foil_count", 0))
        finally:
            timed.close()

        # Clean reference run for thousand-wing equivalence.
        clean_p = HydrofoilRankPipeline(db_path=":memory:", config=config)
        try:
            t0 = time.perf_counter()
            clean_res = clean_p.ingest_and_rank_batch(
                "perf-clean-reference", list(healthy), expected_epoch=0, top_k=10
            )
            clean_ms = (time.perf_counter() - t0) * 1000.0
        finally:
            clean_p.close()
        containment_equivalent = (
            contained_res.ranking_digest == clean_res.ranking_digest
            and contained_res.updated_weights == clean_res.updated_weights
            and flagged == injected
        )

        # Dedicated tracemalloc peak pass over the same full pipeline.
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        tracemalloc.reset_peak()
        mem_p = HydrofoilRankPipeline(db_path=":memory:", config=config)
        try:
            mem_p.ingest_and_rank_batch(
                "perf-memory-pass", [*healthy, *stalls], expected_epoch=0, top_k=10
            )
            _current, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            mem_p.close()
            if not was_tracing:
                tracemalloc.stop()
        peak_kib = peak_bytes / 1024.0
        bytes_per_item = peak_bytes / float(total + injected)

        yardstick = self.run_benchmark(items=total, batches=8)

        time_gate = pipeline_ms <= float(max_pipeline_ms)
        memory_gate = (
            peak_kib <= float(max_peak_memory_kib) and bytes_per_item < 65536.0
        )
        return StallPerfMetrics(
            items=total,
            injected_stalls=injected,
            pipeline_elapsed_ms=round(pipeline_ms, 3),
            throughput_items_per_sec=round((total + injected) / max(pipeline_ms / 1000.0, 1e-9), 2),
            clean_reference_elapsed_ms=round(clean_ms, 3),
            containment_equivalent=bool(containment_equivalent),
            peak_memory_kib=round(peak_kib, 2),
            bytes_per_item=round(bytes_per_item, 2),
            bench_elapsed_ms=yardstick.elapsed_ms,
            bench_peak_memory_kib=yardstick.peak_memory_kib,
            bench_memory_linear_ok=yardstick.memory_linear_ok,
            max_pipeline_ms=float(max_pipeline_ms),
            max_peak_memory_kib=float(max_peak_memory_kib),
            time_gate_passed=bool(time_gate),
            memory_gate_passed=bool(memory_gate),
            passed=bool(time_gate and memory_gate and containment_equivalent),
        )

    def _evaluate_stall_profile(
        self,
        profile: str,
        perturbation: str,
        clean: Sequence[RawFoilCandidate],
        stalls: Sequence[RawFoilCandidate],
        meta: dict[str, Any],
        top_k: int,
        config: dict[str, Any] | None,
        db_path: str,
        nominal_digest: str | None,
    ) -> tuple[ConditionEquivalenceReport, dict[str, Any], bool]:
        """Run clean-direct vs stall-contained vs rollback-reconciled for one condition."""
        expected_skus = tuple(meta["stall_skus"])

        ref_pipeline = HydrofoilRankPipeline(db_path=":memory:", config=config)
        try:
            ref = ref_pipeline.ingest_and_rank_batch(
                f"audit-ref-{profile}", list(clean), expected_epoch=0, top_k=top_k
            )
        finally:
            ref_pipeline.close()
        ref_skus = tuple(entry["foil_sku"] for entry in ref.top_k)
        ref_scores = tuple(entry["score_exact_str"] for entry in ref.top_k)
        ref_weights = tuple(ref.updated_weights)
        ref_digest = ref.ranking_digest

        parity = self.verify_six_mode_parity(tuple(clean), top_k=top_k)
        shard_digests = {mode.mode: mode.digest for mode in parity.modes}

        detail: dict[str, Any] = {}
        rollback_ok = True
        error = ""
        try:
            rec_pipeline = HydrofoilRankPipeline(db_path=db_path, config=config)
            try:
                contaminated = rec_pipeline.ingest_and_rank_batch(
                    f"audit-stall-{profile}",
                    [*clean, *stalls],
                    expected_epoch=0,
                    top_k=top_k,
                )
                cont_skus = tuple(entry["foil_sku"] for entry in contaminated.top_k)
                cont_weights = tuple(contaminated.updated_weights)
                gate = contaminated.gate_decision
                flagged = tuple(foil["foil_sku"] for foil in gate.get("stalled_foils", ()))
                reasons = {
                    foil["foil_sku"]: foil["reason"] for foil in gate.get("stalled_foils", ())
                }
                quarantined = tuple(gate.get("quarantined_shards", ()))
                quorum = gate.get("candidate_quorum", {})

                rollback = rec_pipeline.rollback_to_epoch(0)
                restored_initial = tuple(rollback.restored_weights) == self._initial_weight_tuple(config)
                active_after_rb = rec_pipeline.active_epoch

                reconciled = rec_pipeline.ingest_and_rank_batch(
                    f"audit-reconcile-{profile}",
                    list(clean),
                    expected_epoch=active_after_rb,
                    top_k=top_k,
                )
                rec_skus = tuple(entry["foil_sku"] for entry in reconciled.top_k)
                rec_weights = tuple(reconciled.updated_weights)
                snapshot = rec_pipeline.ledger_snapshot()

                rolled_back_keys = tuple(
                    c["batch_key"] for c in snapshot["commits"] if c["status"] == "rolled_back"
                )
                module_epochs = snapshot.get("module_epochs", {})
                epochs_synced = all(
                    int(epoch) == int(snapshot["active_epoch"]) for epoch in module_epochs.values()
                )
                stall_commit_rolled_back = f"audit-stall-{profile}" in rolled_back_keys
                journal_mode = str(snapshot.get("journal_mode", ""))

                detail = {
                    "profile": profile,
                    "journal_mode": journal_mode,
                    "active_epoch": snapshot["active_epoch"],
                    "module_epochs": module_epochs,
                    "epochs_synced": epochs_synced,
                    "revocation_count": snapshot["revocation_count"],
                    "rolled_back_keys": list(rolled_back_keys),
                    "stall_commit_rolled_back": stall_commit_rolled_back,
                    "restored_genesis_weights": restored_initial,
                }
                rollback_ok = (
                    contaminated.status == "committed"
                    and reconciled.status == "committed"
                    and rollback.new_active_epoch > 0
                    and restored_initial
                    and epochs_synced
                    and stall_commit_rolled_back
                    and snapshot["revocation_count"] >= 1
                )
                if db_path != ":memory:":
                    rollback_ok = rollback_ok and journal_mode == "wal"
            finally:
                rec_pipeline.close()
        except Exception as exc:  # noqa: BLE001 - audit must record and verdict, not crash
            error = f"{type(exc).__name__}: {exc}"
            cont_skus, cont_weights = (), ()
            rec_skus, rec_weights = (), ()
            flagged, reasons = (), {}
            quarantined = ()
            quorum = {}
            rollback_ok = False

        sibling_skus: list[str] = []
        for sku in expected_skus:
            sibling_skus.extend(meta.get("stall_shard_siblings", {}).get(sku, ()))
        sibling_skus = tuple(dict.fromkeys(sibling_skus))

        containment_equivalent = (
            not error
            and contaminated.ranking_digest == ref_digest
            and cont_skus == ref_skus
            and cont_weights == ref_weights
            and set(flagged) == set(expected_skus)
            and not quarantined
            and int(quorum.get("eligible_candidates", -1)) == len(clean)
        )
        reconciliation_equivalent = (
            not error
            and reconciled.ranking_digest == ref_digest
            and rec_skus == ref_skus
            and rec_weights == ref_weights
        )
        condition_parity_ok = bool(parity.all_matched)
        cross_digest = nominal_digest if profile == "wind_large_offset" else None
        cross_equivalent = True
        if profile == "wind_large_offset" and nominal_digest is not None:
            cross_equivalent = ref_digest == nominal_digest

        passed = bool(
            containment_equivalent
            and reconciliation_equivalent
            and condition_parity_ok
            and cross_equivalent
            and rollback_ok
        )
        report = ConditionEquivalenceReport(
            profile=profile,
            perturbation=perturbation,
            candidate_count=len(clean),
            stall_count=len(stalls),
            reference_digest=ref_digest,
            reference_top_skus=ref_skus,
            reference_top_scores=ref_scores,
            reference_weights=ref_weights,
            contained_digest=(contaminated.ranking_digest if not error else ""),
            contained_top_skus=cont_skus,
            contained_weights=tuple(cont_weights) if cont_weights else (),
            reconciled_digest=(reconciled.ranking_digest if not error else ""),
            reconciled_top_skus=rec_skus,
            reconciled_weights=tuple(rec_weights) if rec_weights else (),
            six_mode_parity_ok=condition_parity_ok,
            shard_digests=shard_digests,
            flagged_skus=tuple(flagged),
            flagged_reasons=dict(reasons),
            healthy_sibling_skus_preserved=sibling_skus,
            cross_condition_digest=cross_digest if cross_equivalent else None,
            containment_equivalent=containment_equivalent,
            reconciliation_equivalent=reconciliation_equivalent,
            condition_parity_ok=condition_parity_ok,
            passed=passed,
            error=error,
        )
        return report, detail, bool(rollback_ok)

    def run_stall_reconcile_audit(
        self,
        *,
        count: int = 36,
        stall_count: int = 3,
        top_k: int = 5,
        perf_items: int = 1000,
        config: dict[str, Any] | None = None,
        max_pipeline_ms: float = 5000.0,
        max_peak_memory_kib: float = 98304.0,
    ) -> StallReconcileReport:
        """Adjudicate stall containment, rollback reconciliation, and condition parity.

        Every operating-condition profile compares four executions that must be
        equivalent: clean direct ranking, stall-contaminated ranking with
        candidate-level containment, and rollback-then-reconcile replay, plus the
        six execution modes under the perturbed condition. A separate 1000-wing
        pass adjudicates time and tracemalloc peak-memory gates. The returned
        report is the machine-readable evidence artifact.
        """
        import tempfile

        healthy, stalls, meta = build_stall_sea_scenario(
            count=count, stall_count=stall_count
        )
        profiles_spec: tuple[tuple[str, str, Any], ...] = (
            ("nominal", "canonical test-sea fleet", None),
            (
                "wind_large_offset",
                f"constant wind sensor offset +{STALL_AUDIT_WIND_OFFSET_KNOTS:.0f} knots",
                wind_large_offset_profile,
            ),
            (
                "constant_shim",
                f"constant stabilizer shim AoA {STALL_AUDIT_CONST_SHIM_DEG:.2f} deg",
                constant_shim_profile,
            ),
            (
                "wind_offset_constant_shim",
                "wind large offset together with constant shim AoA",
                lambda c: constant_shim_profile(wind_large_offset_profile(c)),
            ),
        )

        with tempfile.TemporaryDirectory(prefix="stall-audit-wal-") as tmp_dir:
            wal_db = str(Path(tmp_dir) / "stall_reconcile.sqlite3")
            reports: list[ConditionEquivalenceReport] = []
            rollback_details: list[dict[str, Any]] = []
            rollback_checks: list[bool] = []
            nominal_digest: str | None = None
            for idx, (profile, perturbation, transform) in enumerate(profiles_spec):
                clean = tuple(transform(healthy)) if transform is not None else healthy
                profile_stalls = (
                    tuple(transform(stalls)) if transform is not None else stalls
                )
                db_path = wal_db if idx == 0 else ":memory:"
                report, detail, rb_ok = self._evaluate_stall_profile(
                    profile=profile,
                    perturbation=perturbation,
                    clean=clean,
                    stalls=profile_stalls,
                    meta=meta,
                    top_k=int(top_k),
                    config=config,
                    db_path=db_path,
                    nominal_digest=nominal_digest,
                )
                reports.append(report)
                if detail:
                    rollback_details.append(detail)
                rollback_checks.append(rb_ok)
                if profile == "nominal":
                    nominal_digest = report.reference_digest

        performance = self._run_performance_adjudication(
            items=perf_items,
            stall_count=max(1, int(stall_count)),
            config=config,
            max_pipeline_ms=max_pipeline_ms,
            max_peak_memory_kib=max_peak_memory_kib,
        )

        all_profiles_passed = all(r.passed for r in reports)
        rollback_audit_ok = all(rollback_checks) and bool(rollback_details)
        wind_report = next(r for r in reports if r.profile == "wind_large_offset")
        shim_reports = [r for r in reports if r.profile in ("constant_shim", "wind_offset_constant_shim")]
        clause_verdicts: dict[str, bool] = {
            "stall_foils_flagged_per_candidate": all(
                set(r.flagged_skus) == set(meta["stall_skus"]) for r in reports
            ),
            "stall_foils_excluded_from_official_weights": all(
                r.containment_equivalent for r in reports
            ),
            "healthy_shard_mates_not_quarantined": all(
                not r.error and r.contained_digest == r.reference_digest
                and len(r.healthy_sibling_skus_preserved) > 0
                for r in reports
            ),
            "rollback_reconciliation_equivalent": all(
                r.reconciliation_equivalent for r in reports
            ) and rollback_audit_ok,
            "wind_large_offset_invariant": wind_report.cross_condition_digest == nominal_digest
            and wind_report.containment_equivalent,
            "constant_shim_condition_equivalent": all(
                r.containment_equivalent and r.reconciliation_equivalent and r.condition_parity_ok
                for r in shim_reports
            ),
            "six_mode_parity_under_all_conditions": all(r.condition_parity_ok for r in reports),
            "thousand_wing_time_gate": performance.time_gate_passed,
            "thousand_wing_memory_gate": performance.memory_gate_passed,
            "thousand_wing_containment_equivalent": performance.containment_equivalent,
        }
        all_passed = (
            all_profiles_passed
            and rollback_audit_ok
            and performance.passed
            and all(clause_verdicts.values())
        )
        return StallReconcileReport(
            schema="stall-reconcile-audit/v1",
            generated_at=int(time.time()),
            sea_area="test-sea-carbon-wing-batch",
            top_k=int(top_k),
            profiles=tuple(reports),
            all_profiles_passed=all_profiles_passed,
            rollback_audit_ok=rollback_audit_ok,
            rollback_detail=rollback_details[0] if rollback_details else {},
            performance=performance,
            clause_verdicts=clause_verdicts,
            all_passed=bool(all_passed),
        )
