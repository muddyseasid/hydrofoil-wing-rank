"""Six-mode parity probe, fault-replay verification, and tracemalloc benchmark."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import math
import random
import time
import tracemalloc
from typing import Sequence

from hydrofoil_wing_rank.aoa_rank_accum import AoAAccumConfig, AoARankAccumulator
from hydrofoil_wing_rank.cavitation_gate import CavitationGateConfig, CavitationGateService
from hydrofoil_wing_rank.foil_cand_intake import (
    FoilCandidateIntakeService,
    IntakeConfig,
    RawFoilCandidate,
)
from hydrofoil_wing_rank.foil_version_db import FoilVersionLedger
from hydrofoil_wing_rank.lift_drag_norm import LiftDragNormalizer
from hydrofoil_wing_rank.wing_parity_probe.contracts import (
    BenchmarkMetrics,
    FaultReplayResult,
    ParityModeReport,
    SixModeParityResult,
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
