"""Tests for lift_drag_norm shifted offset-invariance and bucket edge guards."""

from __future__ import annotations

from fractions import Fraction
import random
import unittest

from hydrofoil_wing_rank.foil_cand_intake import CanonicalFoilCandidate
from hydrofoil_wing_rank.lift_drag_norm import (
    LiftDragNormalizer,
    ShiftedMomentState,
    merge_shifted_moments,
)


def _cand(
    sku: str,
    seq: int,
    ld: float,
    camber: float = 4.0,
    takeoff: float = 9.0,
    query_id: str = "q1",
    batch_key: str = "b1",
) -> CanonicalFoilCandidate:
    return CanonicalFoilCandidate(
        query_id=query_id,
        race_class="slalom",
        foil_sku=sku,
        query_seq=seq,
        catalog_ts=1735680000 + seq,
        shard_id=seq % 4,
        batch_key=batch_key,
        front_wing_area_cm2=750.0,
        aspect_ratio=10.5,
        stabilizer_shim_deg=0.5,
        wind_knots=16.0,
        rider_weight_kg=78.0,
        lift_drag_ratio=ld,
        chord_camber_pct=camber,
        takeoff_knots=takeoff,
        cavitation_risk=0.12,
        label_relevance=0.6,
    )


class TestLiftDragNorm(unittest.TestCase):
    def test_large_offset_shift_invariance_prevents_cancellation(self) -> None:
        base_vals = [1.0, 2.0, 3.0, 4.0, 5.0]
        offset = 1_000_000_000.0
        base_cands = [_cand(f"W-{i}", i, v, 3.0 + i * 0.5, 8.0 + i * 0.2) for i, v in enumerate(base_vals)]
        shifted_cands = [
            _cand(f"W-{i}", i, offset + v, offset + 3.0 + i * 0.5, offset + 8.0 + i * 0.2)
            for i, v in enumerate(base_vals)
        ]
        norm = LiftDragNormalizer()
        out_base = norm.normalize_candidates(base_cands)
        out_shift = norm.normalize_candidates(shifted_cands)
        self.assertEqual(
            [f.z_lift_drag for f in out_base.features],
            [f.z_lift_drag for f in out_shift.features],
        )
        self.assertEqual(
            [f.z_chord_camber for f in out_base.features],
            [f.z_chord_camber for f in out_shift.features],
        )
        self.assertAlmostEqual(
            out_base.bucket_stats["slalom::q1"].std_ld,
            out_shift.bucket_stats["slalom::q1"].std_ld,
            places=12,
        )

    def test_zero_variance_and_single_item_buckets_guard_safely(self) -> None:
        flat = [_cand(f"FLAT-{i}", i, ld=20.0, camber=4.0, takeoff=9.0) for i in range(4)]
        out = LiftDragNormalizer().normalize_candidates(flat)
        stats = out.bucket_stats["slalom::q1"]
        self.assertEqual(stats.zero_var_flags, (True, True, True))
        self.assertEqual(stats.std_ld, 0.0)
        self.assertTrue(all(f.z_lift_drag == 0.0 for f in out.features))

    def test_empty_query_bucket_reported_without_crash(self) -> None:
        out = LiftDragNormalizer().normalize_candidates(
            [_cand("W-1", 1, 18.0)],
            expected_buckets=("slalom::q1", "course_race::empty-q"),
        )
        self.assertEqual(out.empty_buckets, ("course_race::empty-q",))

    def test_single_micro_full_and_shuffled_staging_parity(self) -> None:
        cands = [_cand(f"W-{i:02d}", i, 15.0 + i * 1.25, 3.0 + i * 0.3, 11.0 - i * 0.2) for i in range(9)]
        full = LiftDragNormalizer().normalize_candidates(cands)

        n_single = LiftDragNormalizer()
        for idx, c in enumerate(cands):
            n_single.stage_candidates([c], batch_key=f"s-{idx}", version_epoch=0)
        out_single = n_single.finalize_staged()

        shuffled = list(cands)
        random.Random(77).shuffle(shuffled)
        n_shuf = LiftDragNormalizer()
        for idx in range(0, len(shuffled), 3):
            n_shuf.stage_candidates(shuffled[idx : idx + 3], batch_key=f"m-{idx}", version_epoch=0)
        out_shuf = n_shuf.finalize_staged()

        self.assertEqual(full.features, out_single.features)
        self.assertEqual(full.features, out_shuf.features)

    def test_exact_shifted_moment_merge_across_different_anchors(self) -> None:
        left_vals = [Fraction(1000000001), Fraction(1000000003)]
        right_vals = [Fraction(1000000005), Fraction(1000000007)]
        s_left = ShiftedMomentState(
            count=2,
            anchor=left_vals[0],
            sum_delta=sum(v - left_vals[0] for v in left_vals),
            sum_sq_delta=sum((v - left_vals[0]) ** 2 for v in left_vals),
        )
        s_right = ShiftedMomentState(
            count=2,
            anchor=right_vals[0],
            sum_delta=sum(v - right_vals[0] for v in right_vals),
            sum_sq_delta=sum((v - right_vals[0]) ** 2 for v in right_vals),
        )
        merged = merge_shifted_moments(s_left, s_right)
        self.assertEqual(merged.count, 4)
        self.assertEqual(merged.anchor, Fraction(1000000001))
        self.assertEqual(merged.sum_delta, Fraction(12))
        self.assertEqual(merged.sum_sq_delta, Fraction(56))

    def test_retraction_and_version_fencing_on_rollback(self) -> None:
        norm = LiftDragNormalizer(version_epoch=1)
        a = [_cand("W-A1", 1, 18.0, batch_key="ba"), _cand("W-A2", 2, 22.0, batch_key="ba")]
        b = [_cand("W-B1", 3, 40.0, batch_key="bb")]
        norm.stage_candidates(a, "ba", version_epoch=1)
        norm.stage_candidates(b, "bb", version_epoch=1)
        self.assertEqual(norm.retract_batch("bb"), 1)
        retracted_out = norm.finalize_staged()
        clean_out = LiftDragNormalizer(version_epoch=1).normalize_candidates(a)
        self.assertEqual(retracted_out.features, clean_out.features)

        norm.reset_for_version(2)
        with self.assertRaises(ValueError):
            norm.stage_candidates(a, "ba-late", version_epoch=1)


if __name__ == "__main__":
    unittest.main()
