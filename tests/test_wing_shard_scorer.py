"""Tests for wing_shard_scorer exact rational reduction and Top-K invariance."""

from __future__ import annotations

from fractions import Fraction
import random
import unittest

from hydrofoil_wing_rank.lift_drag_norm import NormalizedFoilFeature
from hydrofoil_wing_rank.wing_shard_scorer import (
    ScoringWeights,
    WingShardScorer,
    quantize_fraction_12,
)


def _feat(
    sku: str,
    seq: int,
    z_ld: float,
    z_camber: float = 0.2,
    z_takeoff: float = -0.1,
    shim: float = 0.5,
    cav: float = 0.1,
    shard_id: int = 0,
    batch_key: str = "b1",
    epoch: int = 0,
) -> NormalizedFoilFeature:
    return NormalizedFoilFeature(
        candidate_key=("slalom", sku, seq),
        query_id="q-rank",
        race_class="slalom",
        foil_sku=sku,
        query_seq=seq,
        shard_id=shard_id,
        batch_key=batch_key,
        z_lift_drag=z_ld,
        z_chord_camber=z_camber,
        z_takeoff_speed=z_takeoff,
        shim_angle_deg=shim,
        wind_knots=18.0,
        cavitation_risk=cav,
        label_relevance=0.7,
        version_epoch=epoch,
    )


class TestWingShardScorer(unittest.TestCase):
    def test_exact_rational_parity_across_single_micro_full_and_shuffled(self) -> None:
        feats = [
            _feat(f"CF-{i:02d}", i, z_ld=-1.2 + i * 0.35, shard_id=i % 4)
            for i in range(12)
        ]
        weights = ScoringWeights(version_epoch=0)

        s_full = WingShardScorer(weights)
        s_full.ingest_features(feats, "full", version_epoch=0)
        res_full = s_full.rank_top_k(top_k=5)

        s_single = WingShardScorer(weights)
        for idx, item in enumerate(feats):
            s_single.ingest_features([item], f"s-{idx}", version_epoch=0)
        res_single = s_single.rank_top_k(top_k=5)

        shuf = list(feats)
        random.Random(15).shuffle(shuf)
        s_shuf = WingShardScorer(weights)
        for idx in range(0, len(shuf), 3):
            s_shuf.ingest_features(shuf[idx : idx + 3], f"m-{idx}", version_epoch=0)
        res_shuf = s_shuf.rank_top_k(top_k=5)

        self.assertEqual(res_full.ranking_digest, res_single.ranking_digest)
        self.assertEqual(res_full.ranking_digest, res_shuf.ranking_digest)
        self.assertEqual(
            [e.score_exact_str for e in res_full.top_k],
            [e.score_exact_str for e in res_shuf.top_k],
        )

    def test_deterministic_tie_breaking_under_identical_scores(self) -> None:
        tied = [
            _feat("CF-C", 3, z_ld=1.0),
            _feat("CF-A", 1, z_ld=1.0),
            _feat("CF-B", 2, z_ld=1.0),
        ]
        s1 = WingShardScorer()
        s1.ingest_features(tied, "b1", version_epoch=0)
        s2 = WingShardScorer()
        s2.ingest_features(list(reversed(tied)), "b1", version_epoch=0)
        r1 = s1.rank_top_k(top_k=3)
        r2 = s2.rank_top_k(top_k=3)
        self.assertEqual([e.foil_sku for e in r1.top_k], ["CF-A", "CF-B", "CF-C"])
        self.assertEqual(r1.ranking_digest, r2.ranking_digest)

    def test_late_batch_retraction_leaves_zero_rational_drift(self) -> None:
        batch_a = [_feat("CF-1", 1, 0.8, shard_id=0, batch_key="ba"), _feat("CF-2", 2, 1.4, shard_id=1, batch_key="ba")]
        batch_b = [_feat("CF-3", 3, 2.5, shard_id=0, batch_key="bb"), _feat("CF-4", 4, -0.9, shard_id=1, batch_key="bb")]

        clean = WingShardScorer()
        clean.ingest_features(batch_a, "ba", version_epoch=0)
        clean_res = clean.rank_top_k(top_k=5)

        retracted = WingShardScorer()
        retracted.ingest_features(batch_a, "ba", version_epoch=0)
        retracted.ingest_features(batch_b, "bb", version_epoch=0)
        self.assertEqual(retracted.retract_batch("bb"), 2)
        ret_res = retracted.rank_top_k(top_k=5)

        self.assertEqual(clean_res.ranking_digest, ret_res.ranking_digest)
        self.assertEqual(clean_res.shard_summaries, ret_res.shard_summaries)

    def test_quarantined_shard_excluded_and_weights_applied(self) -> None:
        feats = [
            _feat("CF-GOOD", 1, 1.0, shard_id=0),
            _feat("CF-BAD", 2, 3.0, shard_id=2, cav=0.95),
        ]
        scorer = WingShardScorer()
        scorer.ingest_features(feats, "b1", version_epoch=0)
        ranked = scorer.rank_top_k(top_k=5, shard_weights={0: 1.0, 2: 0.0}, quarantined_shards=[2])
        self.assertEqual([e.foil_sku for e in ranked.top_k], ["CF-GOOD"])

    def test_version_fence_rejects_stale_epoch_and_reset_wipes(self) -> None:
        scorer = WingShardScorer(ScoringWeights(version_epoch=2))
        stale_feat = _feat("CF-OLD", 1, 0.5, epoch=1)
        with self.assertRaises(ValueError):
            scorer.ingest_features([stale_feat], "old", version_epoch=2)
        with self.assertRaises(ValueError):
            scorer.ingest_features([_feat("CF-2", 2, 0.5, epoch=2)], "old", version_epoch=1)
        scorer.reset_for_version(3)
        self.assertEqual(scorer.version_epoch, 3)
        self.assertEqual(scorer.summarize_shards(), ())

    def test_quantize_fraction_12_is_deterministic_round_half_even(self) -> None:
        self.assertEqual(quantize_fraction_12(Fraction(1, 3)), "0.333333333333")
        self.assertEqual(quantize_fraction_12(Fraction(2, 3)), "0.666666666667")


if __name__ == "__main__":
    unittest.main()
