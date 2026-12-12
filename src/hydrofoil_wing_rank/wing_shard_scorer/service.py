"""Exact Fraction rational micro-batch scorer with deterministic Top-K ranking."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from fractions import Fraction
import hashlib
from typing import Iterable

from hydrofoil_wing_rank.lift_drag_norm.contracts import NormalizedFoilFeature
from hydrofoil_wing_rank.wing_shard_scorer.contracts import (
    RankedFoilEntry,
    ScoringWeights,
    ShardScoreSummary,
    TopKRankingResult,
)

_QUANT_12 = Decimal("0.000000000001")


def _to_fraction(val: float) -> Fraction:
    return Fraction(Decimal(f"{float(val):.12f}"))


def quantize_fraction_12(val: Fraction) -> str:
    """Quantize an exact rational value to a 12-decimal canonical string."""
    with localcontext() as ctx:
        ctx.prec = 34
        dec = Decimal(val.numerator) / Decimal(val.denominator)
        return str(dec.quantize(_QUANT_12, rounding=ROUND_HALF_EVEN))


@dataclass(frozen=True)
class _ScoredCandidateRecord:
    feature: NormalizedFoilFeature
    feature_vector: tuple[float, float, float, float, float]
    exact_score: Fraction
    exact_cavitation: Fraction


class WingShardScorer:
    """Exact rational shard reducer and Top-K ranker with batch retraction."""

    def __init__(self, weights: ScoringWeights | None = None) -> None:
        self._weights = weights or ScoringWeights()
        self._version_epoch = int(self._weights.version_epoch)
        self._records_by_batch: dict[str, list[_ScoredCandidateRecord]] = {}

    @property
    def weights(self) -> ScoringWeights:
        return self._weights

    @property
    def version_epoch(self) -> int:
        return self._version_epoch

    def update_weights(self, new_weights: ScoringWeights) -> None:
        """Replace active preference weights for subsequent scoring rounds."""
        self._weights = new_weights
        self._version_epoch = int(new_weights.version_epoch)

    def reset_for_version(
        self,
        new_version_epoch: int,
        restored_weights: ScoringWeights | None = None,
    ) -> None:
        """Atomically wipe staged rational records and advance version fence."""
        self._records_by_batch.clear()
        self._version_epoch = int(new_version_epoch)
        if restored_weights is not None:
            self._weights = ScoringWeights.from_tuple(
                restored_weights.as_tuple(),
                bias=restored_weights.bias,
                version_epoch=self._version_epoch,
            )

    def _feature_vector(
        self, feat: NormalizedFoilFeature
    ) -> tuple[float, float, float, float, float]:
        shim_scaled = float(
            Decimal(f"{feat.shim_angle_deg / 6.0:.12f}").quantize(
                _QUANT_12, rounding=ROUND_HALF_EVEN
            )
        )
        return (
            feat.z_lift_drag,
            feat.z_chord_camber,
            -feat.z_takeoff_speed,
            shim_scaled,
            -feat.cavitation_risk,
        )

    def _exact_score_for_feature(self, feat: NormalizedFoilFeature) -> tuple[Fraction, tuple[float, float, float, float, float]]:
        vec = self._feature_vector(feat)
        w = self._weights
        exact_score = (
            _to_fraction(w.w_lift_drag) * _to_fraction(vec[0])
            + _to_fraction(w.w_chord_camber) * _to_fraction(vec[1])
            + _to_fraction(w.w_takeoff_speed) * _to_fraction(vec[2])
            + _to_fraction(w.w_shim_angle) * _to_fraction(vec[3])
            + _to_fraction(w.w_cavitation_penalty) * _to_fraction(vec[4])
            + _to_fraction(w.bias)
        )
        return exact_score, vec

    def ingest_features(
        self,
        features: Iterable[NormalizedFoilFeature],
        batch_key: str,
        version_epoch: int | None = None,
    ) -> int:
        """Score normalized features with exact rationals and store by batch key."""
        if version_epoch is not None and int(version_epoch) != self._version_epoch:
            raise ValueError(
                f"stale version_epoch={version_epoch}, active={self._version_epoch}"
            )
        staged: list[_ScoredCandidateRecord] = []
        for feat in features:
            if feat.version_epoch != self._version_epoch:
                raise ValueError(
                    f"feature epoch={feat.version_epoch} mismatches scorer epoch={self._version_epoch}"
                )
            exact_score, vec = self._exact_score_for_feature(feat)
            staged.append(
                _ScoredCandidateRecord(
                    feature=feat,
                    feature_vector=vec,
                    exact_score=exact_score,
                    exact_cavitation=_to_fraction(feat.cavitation_risk),
                )
            )
        if not staged:
            return 0
        bucket = self._records_by_batch.setdefault(batch_key, [])
        bucket.extend(staged)
        return len(staged)

    def retract_batch(self, batch_key: str) -> int:
        """Remove all scored entries from a late-retracted batch with zero drift."""
        removed = self._records_by_batch.pop(batch_key, [])
        return len(removed)

    def _active_canonical_records(self) -> list[_ScoredCandidateRecord]:
        dedup: dict[tuple[str, str, int, str], _ScoredCandidateRecord] = {}
        for batch_key in sorted(self._records_by_batch.keys()):
            for rec in self._records_by_batch[batch_key]:
                dedup[rec.feature.sort_key] = rec
        return [dedup[k] for k in sorted(dedup.keys())]

    def summarize_shards(self) -> tuple[ShardScoreSummary, ...]:
        """Produce exact per-shard rational reductions sorted by shard_id."""
        records = self._active_canonical_records()
        by_shard: dict[int, list[_ScoredCandidateRecord]] = {}
        for rec in records:
            by_shard.setdefault(rec.feature.shard_id, []).append(rec)

        summaries: list[ShardScoreSummary] = []
        for sid in sorted(by_shard.keys()):
            shard_recs = by_shard[sid]
            sum_score = Fraction(0)
            sum_cav = Fraction(0)
            max_cav = Fraction(0)
            batch_set: set[str] = set()
            for rec in shard_recs:
                sum_score += rec.exact_score
                sum_cav += rec.exact_cavitation
                if rec.exact_cavitation > max_cav:
                    max_cav = rec.exact_cavitation
                batch_set.add(rec.feature.batch_key)
            count = len(shard_recs)
            mean_score_frac = sum_score / Fraction(count)
            mean_cav_frac = sum_cav / Fraction(count)
            mean_score_str = quantize_fraction_12(mean_score_frac)
            summaries.append(
                ShardScoreSummary(
                    shard_id=sid,
                    candidate_count=count,
                    mean_score=float(mean_score_str),
                    mean_score_exact_str=mean_score_str,
                    mean_cavitation_risk=float(quantize_fraction_12(mean_cav_frac)),
                    max_cavitation_risk=float(quantize_fraction_12(max_cav)),
                    exact_sum_numerator=sum_score.numerator,
                    exact_sum_denominator=sum_score.denominator,
                    batch_keys=tuple(sorted(batch_set)),
                )
            )
        return tuple(summaries)

    def rank_top_k(
        self,
        query_id: str | None = None,
        top_k: int = 5,
        shard_weights: dict[int, float] | None = None,
        quarantined_shards: Iterable[int] = (),
    ) -> TopKRankingResult:
        """Compute deterministic Top-K ranking with exact rational tie-breaking."""
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        quarantined = set(quarantined_shards)
        records = self._active_canonical_records()
        filtered = [
            rec
            for rec in records
            if (query_id is None or rec.feature.query_id == query_id)
            and rec.feature.shard_id not in quarantined
        ]

        scored_pairs: list[tuple[Fraction, _ScoredCandidateRecord]] = []
        for rec in filtered:
            effective = rec.exact_score
            if shard_weights is not None and rec.feature.shard_id in shard_weights:
                mult = _to_fraction(shard_weights[rec.feature.shard_id])
                effective = effective * mult
            scored_pairs.append((effective, rec))

        # Deterministic tie-breaking on (-exact_score, race_class, foil_sku, query_seq, query_id).
        scored_pairs.sort(
            key=lambda item: (
                -item[0],
                item[1].feature.race_class,
                item[1].feature.foil_sku,
                item[1].feature.query_seq,
                item[1].feature.query_id,
            )
        )

        entries: list[RankedFoilEntry] = []
        for idx, (eff_score, rec) in enumerate(scored_pairs[:top_k], start=1):
            score_str = quantize_fraction_12(eff_score)
            entries.append(
                RankedFoilEntry(
                    rank=idx,
                    query_id=rec.feature.query_id,
                    race_class=rec.feature.race_class,
                    foil_sku=rec.feature.foil_sku,
                    query_seq=rec.feature.query_seq,
                    shard_id=rec.feature.shard_id,
                    batch_key=rec.feature.batch_key,
                    score=float(score_str),
                    score_exact_str=score_str,
                    label_relevance=rec.feature.label_relevance,
                    feature_vector=rec.feature_vector,
                )
            )

        digest_builder = hashlib.sha256()
        for entry in entries:
            line = (
                f"{entry.rank}|{entry.race_class}|{entry.foil_sku}|"
                f"{entry.query_seq}|{entry.query_id}|{entry.score_exact_str}\n"
            )
            digest_builder.update(line.encode("utf-8"))

        return TopKRankingResult(
            query_id=query_id or "*",
            top_k=tuple(entries),
            total_candidates=len(filtered),
            shard_summaries=self.summarize_shards(),
            version_epoch=self._version_epoch,
            ranking_digest=digest_builder.hexdigest(),
        )
