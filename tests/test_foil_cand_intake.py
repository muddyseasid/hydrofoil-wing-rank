"""Tests for foil_cand_intake causal cutoff, masking, validation, and shard routing."""

from __future__ import annotations

import math
import unittest

from hydrofoil_wing_rank.foil_cand_intake import (
    FoilCandidateIntakeService,
    IntakeConfig,
    RawFoilCandidate,
    canonical_shard_for_key,
)


def _make_raw(
    sku: str = "CF-900",
    seq: int = 1,
    ts: int = 1735680000,
    **overrides: object,
) -> RawFoilCandidate:
    base = {
        "query_id": "q-slalom",
        "race_class": "slalom",
        "foil_sku": sku,
        "query_seq": seq,
        "catalog_ts": ts,
        "front_wing_area_cm2": 720.0,
        "aspect_ratio": 10.5,
        "stabilizer_shim_deg": 0.5,
        "wind_knots": 18.0,
        "rider_weight_kg": 78.0,
        "lift_drag_ratio": 21.4,
        "chord_camber_pct": 4.2,
        "takeoff_knots": 9.1,
        "cavitation_risk": 0.14,
        "in_stock": True,
        "is_padding": False,
        "batch_key": "b-1",
        "label_relevance": 0.8,
    }
    base.update(overrides)
    return RawFoilCandidate(**base)


class TestFoilCandIntake(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = FoilCandidateIntakeService(
            IntakeConfig(causal_cutoff_ts=1735681000, shard_count=4)
        )

    def test_causal_cutoff_drops_future_catalog_entries(self) -> None:
        items = [_make_raw("CF-1", 1, ts=1735681000), _make_raw("CF-2", 2, ts=1735681001)]
        report = self.svc.ingest(items)
        self.assertEqual(len(report.accepted), 1)
        self.assertEqual(report.accepted[0].foil_sku, "CF-1")
        self.assertEqual(report.dropped_causal, 1)

    def test_padding_and_out_of_stock_slots_are_masked(self) -> None:
        items = [
            _make_raw("CF-OK", 1),
            _make_raw("CF-PAD", 2, is_padding=True),
            _make_raw("CF-OOS", 3, in_stock=False),
        ]
        report = self.svc.ingest(items)
        self.assertEqual([c.foil_sku for c in report.accepted], ["CF-OK"])
        self.assertEqual(report.dropped_masked, 2)

    def test_non_finite_measurements_are_rejected(self) -> None:
        items = [
            _make_raw("CF-OK", 1),
            _make_raw("CF-NAN", 2, lift_drag_ratio=float("nan")),
            _make_raw("CF-INF", 3, wind_knots=float("inf")),
            _make_raw("CF-NINF", 4, takeoff_knots=-math.inf),
        ]
        report = self.svc.ingest(items)
        self.assertEqual(len(report.accepted), 1)
        self.assertEqual(report.dropped_non_finite, 3)

    def test_physical_bounds_reject_invalid_specs(self) -> None:
        items = [
            _make_raw("CF-OK", 1),
            _make_raw("CF-TINY", 2, front_wing_area_cm2=80.0),
            _make_raw("CF-GALE", 3, wind_knots=90.0),
            _make_raw("CF-SHIM", 4, stabilizer_shim_deg=12.0),
        ]
        report = self.svc.ingest(items)
        self.assertEqual(len(report.accepted), 1)
        self.assertEqual(report.dropped_bounds, 3)

    def test_canonical_shard_routing_and_permutation_invariance(self) -> None:
        items = [_make_raw(f"CF-{i}", i) for i in range(10)]
        r_fwd = self.svc.ingest(items)
        r_rev = self.svc.ingest(list(reversed(items)))
        self.assertEqual(r_fwd.accepted, r_rev.accepted)
        self.assertEqual(r_fwd.shard_histogram, r_rev.shard_histogram)
        for cand in r_fwd.accepted:
            expected = canonical_shard_for_key(
                cand.race_class, cand.foil_sku, cand.query_seq, 4
            )
            self.assertEqual(cand.shard_id, expected)

    def test_duplicate_key_keeps_earliest_causal_record(self) -> None:
        older = _make_raw("CF-DUP", 7, ts=1735680100, lift_drag_ratio=19.5)
        newer = _make_raw("CF-DUP", 7, ts=1735680500, lift_drag_ratio=24.0)
        report = self.svc.ingest([newer, older])
        self.assertEqual(len(report.accepted), 1)
        self.assertEqual(report.dropped_duplicate, 1)
        self.assertEqual(report.accepted[0].catalog_ts, 1735680100)
        self.assertEqual(report.accepted[0].lift_drag_ratio, 19.5)


if __name__ == "__main__":
    unittest.main()
