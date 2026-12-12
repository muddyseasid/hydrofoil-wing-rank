"""Tests for aoa_rank_accum pairwise margin gradients, clipping, and rollback."""

from __future__ import annotations

import random
import unittest

from hydrofoil_wing_rank.aoa_rank_accum import AoAAccumConfig, AoARankAccumulator
from hydrofoil_wing_rank.wing_shard_scorer import RankedFoilEntry


def _entry(
    sku: str,
    seq: int,
    score_str: str,
    rel: float,
    feat: tuple[float, float, float, float, float],
    batch_key: str = "b1",
) -> RankedFoilEntry:
    return RankedFoilEntry(
        rank=seq + 1,
        query_id="q-aoa",
        race_class="slalom",
        foil_sku=sku,
        query_seq=seq,
        shard_id=seq % 4,
        batch_key=batch_key,
        score=float(score_str),
        score_exact_str=score_str,
        label_relevance=rel,
        feature_vector=feat,
    )


class TestAoARankAccum(unittest.TestCase):
    def _sample_entries(self) -> list[RankedFoilEntry]:
        return [
            _entry("CF-1", 1, "0.400000000000", 0.90, (1.2, 0.5, 0.3, 0.2, -0.1)),
            _entry("CF-2", 2, "0.380000000000", 0.30, (-0.5, -0.2, -0.4, 0.0, -0.4)),
            _entry("CF-3", 3, "0.520000000000", 0.65, (0.4, 0.1, 0.0, -0.1, -0.2)),
            _entry("CF-4", 4, "0.100000000000", 0.15, (-1.0, -0.6, -0.8, -0.3, -0.5)),
        ]

    def test_single_micro_full_and_shuffled_staging_produce_identical_weights(self) -> None:
        entries = self._sample_entries()

        a_full = AoARankAccumulator(version_epoch=0)
        a_full.stage_entries(entries, "full", version_epoch=0)
        u_full = a_full.apply_staged_update(next_version_epoch=1)

        a_single = AoARankAccumulator(version_epoch=0)
        for idx, item in enumerate(entries):
            a_single.stage_entries([item], f"s-{idx}", version_epoch=0)
        u_single = a_single.apply_staged_update(next_version_epoch=1)

        shuf = list(entries)
        random.Random(19).shuffle(shuf)
        a_shuf = AoARankAccumulator(version_epoch=0)
        a_shuf.stage_entries(shuf[:2], "m-1", version_epoch=0)
        a_shuf.stage_entries(shuf[2:], "m-2", version_epoch=0)
        u_shuf = a_shuf.apply_staged_update(next_version_epoch=1)

        self.assertEqual(u_full.weights, u_single.weights)
        self.assertEqual(u_full.weights, u_shuf.weights)
        self.assertEqual(u_full.commit_digest, u_shuf.commit_digest)

    def test_l2_norm_clipping_caps_steep_pairwise_gradients(self) -> None:
        cfg = AoAAccumConfig(margin=0.5, l2_clip_norm=0.25)
        accum = AoARankAccumulator(config=cfg, version_epoch=0)
        steep = [
            _entry("CF-HI", 1, "0.100000000000", 0.95, (10.0, 8.0, 6.0, 4.0, -0.1)),
            _entry("CF-LO", 2, "0.200000000000", 0.05, (-10.0, -8.0, -6.0, -4.0, -0.9)),
        ]
        accum.stage_entries(steep, "steep", version_epoch=0)
        summary = accum.summarize_staged()
        self.assertTrue(summary.was_clipped)
        self.assertGreater(summary.raw_l2_norm, 0.25)
        self.assertLessEqual(summary.clipped_l2_norm, 0.250001)

    def test_regatta_decay_schedule_reduces_learning_rate_monotonically(self) -> None:
        accum = AoARankAccumulator(
            config=AoAAccumConfig(base_lr=0.1, regatta_decay=0.5),
            version_epoch=0,
        )
        entries = self._sample_entries()
        accum.stage_entries(entries, "b1", version_epoch=0)
        u1 = accum.apply_staged_update(next_version_epoch=1)
        accum.stage_entries(entries, "b2", version_epoch=1)
        u2 = accum.apply_staged_update(next_version_epoch=2)
        self.assertGreater(u1.effective_lr, u2.effective_lr)

    def test_version_fencing_rejects_stale_staged_entries(self) -> None:
        accum = AoARankAccumulator(version_epoch=3)
        with self.assertRaises(ValueError):
            accum.stage_entries(self._sample_entries(), "stale", version_epoch=2)

    def test_retract_batch_removes_revoked_gradient_contribution(self) -> None:
        entries = self._sample_entries()
        a_clean = AoARankAccumulator(version_epoch=0)
        a_clean.stage_entries(entries[:2], "keep", version_epoch=0)
        s_clean = a_clean.summarize_staged()

        a_ret = AoARankAccumulator(version_epoch=0)
        a_ret.stage_entries(entries[:2], "keep", version_epoch=0)
        a_ret.stage_entries(entries[2:], "drop", version_epoch=0)
        self.assertEqual(a_ret.retract_batch("drop"), 2)
        s_ret = a_ret.summarize_staged()
        self.assertEqual(s_clean.grad_vector, s_ret.grad_vector)

    def test_rollback_atomically_wipes_staged_buffer_and_restores_weights(self) -> None:
        orig = (0.42, 0.18, 0.22, 0.12, 0.35)
        accum = AoARankAccumulator(initial_weights=orig, version_epoch=0)
        accum.stage_entries(self._sample_entries(), "b1", version_epoch=0)
        accum.apply_staged_update(next_version_epoch=1)
        accum.stage_entries(self._sample_entries(), "uncommitted", version_epoch=1)

        wiped = accum.rollback_to_version(new_version_epoch=2, restored_weights=orig)
        self.assertEqual(wiped, 4)
        self.assertEqual(accum.staged_batch_keys(), ())
        self.assertEqual(accum.current_weights, orig)
        self.assertEqual(accum.version_epoch, 2)


if __name__ == "__main__":
    unittest.main()
