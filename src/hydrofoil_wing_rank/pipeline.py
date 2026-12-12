"""End-to-end orchestration pipeline for hydrofoil carbon-wing ranking."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from hydrofoil_wing_rank.aoa_rank_accum import AoAAccumConfig, AoARankAccumulator
from hydrofoil_wing_rank.cavitation_gate import CavitationGateConfig, CavitationGateService
from hydrofoil_wing_rank.foil_cand_intake import (
    FoilCandidateIntakeService,
    IntakeConfig,
    RawFoilCandidate,
)
from hydrofoil_wing_rank.foil_version_db import FoilVersionLedger, RollbackOutcome
from hydrofoil_wing_rank.lift_drag_norm import LiftDragNormalizer
from hydrofoil_wing_rank.wing_shard_scorer import ScoringWeights, WingShardScorer


def load_default_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load default JSON configuration from config/defaults.json if present."""
    if config_path is not None:
        target = Path(config_path)
    else:
        target = Path(__file__).resolve().parents[2] / "config" / "defaults.json"
    if target.is_file():
        return dict(json.loads(target.read_text(encoding="utf-8")))
    return {
        "intake": {},
        "scoring": {"top_k": 5},
        "aoa_accum": {},
        "cavitation_gate": {},
    }


def _canonical_payload_hash(
    batch_key: str, candidates: Iterable[RawFoilCandidate]
) -> str:
    items = sorted(
        candidates,
        key=lambda c: (c.race_class, c.foil_sku, int(c.query_seq), c.query_id),
    )
    digest = hashlib.sha256()
    digest.update(f"batch={batch_key}\n".encode("utf-8"))
    for c in items:
        row = (
            f"{c.query_id}|{c.race_class}|{c.foil_sku}|{c.query_seq}|{c.catalog_ts}|"
            f"{c.front_wing_area_cm2:.6f}|{c.aspect_ratio:.6f}|{c.stabilizer_shim_deg:.6f}|"
            f"{c.lift_drag_ratio:.6f}|{c.chord_camber_pct:.6f}|{c.takeoff_knots:.6f}|"
            f"{c.cavitation_risk:.6f}|{c.in_stock}|{c.is_padding}|{c.label_relevance:.6f}\n"
        )
        digest.update(row.encode("utf-8"))
    return digest.hexdigest()


@dataclass(frozen=True)
class BatchRankResponse:
    """Structured response for a submitted micro-batch ranking operation."""

    status: str
    batch_key: str
    version_epoch: int
    accepted_count: int
    dropped_counts: dict[str, int]
    top_k: tuple[dict[str, Any], ...]
    ranking_digest: str
    updated_weights: tuple[float, float, float, float, float]
    gate_decision: dict[str, Any]
    message: str
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "batch_key": self.batch_key,
            "version_epoch": self.version_epoch,
            "accepted_count": self.accepted_count,
            "dropped_counts": self.dropped_counts,
            "top_k": list(self.top_k),
            "ranking_digest": self.ranking_digest,
            "updated_weights": list(self.updated_weights),
            "gate_decision": self.gate_decision,
            "message": self.message,
            "warnings": list(self.warnings),
        }


class HydrofoilRankPipeline:
    """Coordinated ranking pipeline spanning intake, scoring, gating, and WAL ledger."""

    def __init__(
        self,
        db_path: str = ":memory:",
        config: dict[str, Any] | None = None,
    ) -> None:
        cfg = config if config is not None else load_default_config()
        intake_raw = cfg.get("intake", {})
        scoring_raw = cfg.get("scoring", {})
        aoa_raw = cfg.get("aoa_accum", {})
        gate_raw = cfg.get("cavitation_gate", {})

        self._top_k_default = int(scoring_raw.get("top_k", 5))
        self._bias = float(scoring_raw.get("bias", 0.05))
        initial_weights = (
            float(scoring_raw.get("w_lift_drag", 0.42)),
            float(scoring_raw.get("w_chord_camber", 0.18)),
            float(scoring_raw.get("w_takeoff_speed", 0.22)),
            float(scoring_raw.get("w_shim_angle", 0.12)),
            float(scoring_raw.get("w_cavitation_penalty", 0.35)),
        )

        self._ledger = FoilVersionLedger(db_path=db_path, initial_weights=initial_weights)
        active_epoch = self._ledger.active_epoch()
        active_ver = self._ledger.get_version(active_epoch)
        cur_weights = active_ver.weights if active_ver is not None else initial_weights

        self._intake = FoilCandidateIntakeService(IntakeConfig(**intake_raw))
        self._normalizer = LiftDragNormalizer(version_epoch=active_epoch)
        self._scorer = WingShardScorer(
            ScoringWeights.from_tuple(cur_weights, bias=self._bias, version_epoch=active_epoch)
        )
        self._accum = AoARankAccumulator(
            initial_weights=cur_weights,
            config=AoAAccumConfig(**aoa_raw),
            version_epoch=active_epoch,
        )
        self._gate = CavitationGateService(
            config=CavitationGateConfig(**gate_raw),
            version_epoch=active_epoch,
        )

    def close(self) -> None:
        self._ledger.close()

    @property
    def active_epoch(self) -> int:
        return self._ledger.active_epoch()

    def ingest_and_rank_batch(
        self,
        batch_key: str,
        raw_candidates: Iterable[RawFoilCandidate],
        expected_epoch: int | None = None,
        top_k: int | None = None,
        cutoff_ts: int | None = None,
    ) -> BatchRankResponse:
        """Execute intake, normalization, scoring, gating, AoA update, and WAL commit."""
        raw_list = list(raw_candidates)
        payload_hash = _canonical_payload_hash(batch_key, raw_list)
        target_epoch = self._ledger.active_epoch() if expected_epoch is None else int(expected_epoch)
        k_val = self._top_k_default if top_k is None else int(top_k)

        report = self._intake.ingest(
            raw_list,
            cutoff_ts=cutoff_ts,
            batch_key_override=batch_key,
        )
        dropped = {
            "causal": report.dropped_causal,
            "masked": report.dropped_masked,
            "non_finite": report.dropped_non_finite,
            "bounds": report.dropped_bounds,
            "duplicate": report.dropped_duplicate,
        }

        cur_epoch = self._ledger.active_epoch()
        if target_epoch != cur_epoch:
            existing_outcome = self._ledger.commit_rank_batch(
                batch_key=batch_key,
                payload_hash=payload_hash,
                expected_epoch=target_epoch,
                next_weights=self._accum.current_weights,
                ranking_digest="stale",
                candidate_count=len(report.accepted),
            )
            return BatchRankResponse(
                status=existing_outcome.status,
                batch_key=batch_key,
                version_epoch=existing_outcome.version_epoch,
                accepted_count=len(report.accepted),
                dropped_counts=dropped,
                top_k=(),
                ranking_digest="",
                updated_weights=self._accum.current_weights,
                gate_decision={},
                message=existing_outcome.message,
            )

        # Candidate-level stall / extreme-corruption screen owned by the gate.
        # It runs on raw canonical candidates BEFORE normalization so a marked foil
        # cannot shift bucket statistics, z-scores, scores, ranks, or the official
        # AoA weights. Marked foils are removed surgically while healthy shard-mates
        # remain eligible instead of halting the whole shard/batch.
        stalled_records = self._gate.screen_candidates(report.accepted, cur_epoch)
        excluded_keys = {record.sort_key for record in stalled_records}
        healthy_accepted = tuple(
            cand for cand in report.accepted if cand.sort_key not in excluded_keys
        )

        norm_out = self._normalizer.normalize_candidates(healthy_accepted)

        self._scorer.reset_for_version(
            cur_epoch,
            ScoringWeights.from_tuple(
                self._accum.current_weights,
                bias=self._bias,
                version_epoch=cur_epoch,
            ),
        )
        self._scorer.ingest_features(
            norm_out.features, batch_key=batch_key, version_epoch=cur_epoch
        )
        gate_dec = self._gate.evaluate_shards(
            self._scorer.summarize_shards(),
            version_epoch=cur_epoch,
            commit_baseline=False,
        )
        gate_dec = replace(gate_dec, stalled_foils=stalled_records)
        top_ranking = self._scorer.rank_top_k(
            top_k=k_val,
            shard_weights=gate_dec.shard_weights,
            quarantined_shards=gate_dec.quarantined_shards,
        )
        full_ranking = self._scorer.rank_top_k(
            top_k=max(1, len(norm_out.features)),
            shard_weights=gate_dec.shard_weights,
            quarantined_shards=gate_dec.quarantined_shards,
        )

        # Compute candidate weight update on a fresh staging view before ledger commit.
        self._accum.stage_entries(full_ranking.top_k, batch_key=batch_key, version_epoch=cur_epoch)
        preview = self._accum.summarize_staged()
        pre_weights = self._accum.current_weights
        update = self._accum.apply_staged_update(next_version_epoch=cur_epoch + 1)

        outcome = self._ledger.commit_rank_batch(
            batch_key=batch_key,
            payload_hash=payload_hash,
            expected_epoch=target_epoch,
            next_weights=update.weights,
            ranking_digest=top_ranking.ranking_digest,
            candidate_count=len(report.accepted),
        )

        quorum = {
            "accepted_candidates": len(report.accepted),
            "healthy_candidates": len(healthy_accepted),
            "stalled_candidates": len(stalled_records),
            "eligible_candidates": int(top_ranking.total_candidates),
            "top_k_requested": k_val,
            "top_k_returned": len(top_ranking.top_k),
            "min_healthy_candidates": int(self._gate.config.min_healthy_candidates),
            "quorum_satisfied": (
                int(top_ranking.total_candidates)
                >= int(self._gate.config.min_healthy_candidates)
            ),
        }

        warnings: list[str] = []
        if stalled_records:
            warnings.append(
                f"stalled_foils_excluded:{len(stalled_records)}"
            )
        if not quorum["quorum_satisfied"]:
            warnings.append(
                "insufficient_healthy_candidates:"
                f"eligible={quorum['eligible_candidates']},"
                f"min_healthy={quorum['min_healthy_candidates']}"
            )
        warning_tuple = tuple(warnings)

        if outcome.status != "committed":
            # Restore in-memory accumulator fence if ledger rejected or replayed.
            self._accum.rollback_to_version(cur_epoch, pre_weights, self._accum.step_index - 1)
            return BatchRankResponse(
                status=outcome.status,
                batch_key=batch_key,
                version_epoch=outcome.version_epoch,
                accepted_count=len(report.accepted),
                dropped_counts=dropped,
                top_k=tuple(e.to_dict() for e in top_ranking.top_k),
                ranking_digest=top_ranking.ranking_digest,
                updated_weights=self._accum.current_weights,
                gate_decision={**gate_dec.to_dict(), "candidate_quorum": quorum},
                message=outcome.message,
                warnings=warning_tuple,
            )

        # Commit the healthy gate baseline exactly once from this batch's decision
        # (the preview evaluation already counted one consecutive strike per shard),
        # then advance all downstream module fences.
        self._gate.commit_healthy_baseline(gate_dec)
        self._gate.advance_version(outcome.version_epoch)
        self._normalizer.reset_for_version(outcome.version_epoch)
        self._scorer.reset_for_version(
            outcome.version_epoch,
            ScoringWeights.from_tuple(
                update.weights,
                bias=self._bias,
                version_epoch=outcome.version_epoch,
            ),
        )

        return BatchRankResponse(
            status="committed",
            batch_key=batch_key,
            version_epoch=outcome.version_epoch,
            accepted_count=len(report.accepted),
            dropped_counts=dropped,
            top_k=tuple(e.to_dict() for e in top_ranking.top_k),
            ranking_digest=top_ranking.ranking_digest,
            updated_weights=update.weights,
            gate_decision={
                **gate_dec.to_dict(),
                "staged_pairs": preview.staged_pairs,
                "candidate_quorum": quorum,
            },
            message=outcome.message,
            warnings=warning_tuple,
        )

    def revoke_batch(self, batch_key: str, reason: str = "late_retraction") -> bool:
        """Revoke a previously committed batch in ledger and clear staged buffers."""
        self._normalizer.retract_batch(batch_key)
        self._scorer.retract_batch(batch_key)
        self._accum.retract_batch(batch_key)
        return self._ledger.revoke_batch(batch_key=batch_key, reason=reason)

    def rollback_to_epoch(self, target_epoch: int) -> RollbackOutcome:
        """Atomically roll back WAL ledger and fence/reset all downstream modules."""
        outcome = self._ledger.rollback_to_epoch(target_epoch=target_epoch)
        new_epoch = outcome.new_active_epoch
        restored_weights = outcome.restored_weights

        self._normalizer.reset_for_version(new_epoch)
        self._scorer.reset_for_version(
            new_epoch,
            ScoringWeights.from_tuple(
                restored_weights,
                bias=self._bias,
                version_epoch=new_epoch,
            ),
        )
        self._accum.rollback_to_version(
            new_version_epoch=new_epoch,
            restored_weights=restored_weights,
            restored_step_index=target_epoch,
        )
        self._gate.reset_for_version(new_epoch)
        return outcome

    def ledger_snapshot(self) -> dict[str, Any]:
        """Return persisted SQLite WAL ledger state and active module epochs."""
        snap = self._ledger.ledger_snapshot()
        snap["module_epochs"] = {
            "normalizer": self._normalizer.version_epoch,
            "scorer": self._scorer.version_epoch,
            "accumulator": self._accum.version_epoch,
            "cavitation_gate": self._gate.version_epoch,
        }
        return snap
