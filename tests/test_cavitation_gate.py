"""Tests for cavitation_gate drift detection, safe weighting, and quarantine."""

from __future__ import annotations

import math
import unittest

from hydrofoil_wing_rank.cavitation_gate import (
    CavitationGateConfig,
    CavitationGateService,
    safe_softmax_weights,
)
from hydrofoil_wing_rank.wing_shard_scorer import ShardScoreSummary


def _shard(
    sid: int,
    mean_score: float = 0.5,
    mean_cav: float = 0.15,
    max_cav: float = 0.25,
) -> ShardScoreSummary:
    return ShardScoreSummary(
        shard_id=sid,
        candidate_count=6,
        mean_score=mean_score,
        mean_score_exact_str=f"{mean_score:.12f}",
        mean_cavitation_risk=mean_cav,
        max_cavitation_risk=max_cav,
        exact_sum_numerator=3,
        exact_sum_denominator=1,
        batch_keys=("b1",),
    )


class TestCavitationGate(unittest.TestCase):
    def test_extreme_logits_do_not_overflow_or_underflow(self) -> None:
        weights_hi = safe_softmax_weights({0: 1000.0, 1: 999.0, 2: -1000.0})
        self.assertTrue(all(math.isfinite(w) for w in weights_hi.values()))
        self.assertAlmostEqual(sum(weights_hi.values()), 1.0, places=12)
        self.assertEqual(weights_hi[2], 0.0)

        weights_lo = safe_softmax_weights({0: -1000.0, 1: -1001.0, 2: -1002.0})
        self.assertTrue(all(math.isfinite(w) for w in weights_lo.values()))
        self.assertAlmostEqual(sum(weights_lo.values()), 1.0, places=12)

    def test_healthy_shard_weights_sum_to_one_and_prefer_lower_cavitation(self) -> None:
        gate = CavitationGateService(version_epoch=0)
        dec = gate.evaluate_shards(
            [_shard(0, 0.6, 0.10, 0.15), _shard(1, 0.6, 0.40, 0.45)],
            version_epoch=0,
        )
        self.assertTrue(dec.gate_passed)
        self.assertEqual(dec.quarantined_shards, ())
        self.assertAlmostEqual(sum(dec.shard_weights.values()), 1.0, places=12)
        self.assertGreater(dec.shard_weights[0], dec.shard_weights[1])

    def test_stall_threshold_breach_quarantines_outlier_shard(self) -> None:
        gate = CavitationGateService(
            CavitationGateConfig(stall_risk_threshold=0.75),
            version_epoch=0,
        )
        dec = gate.evaluate_shards(
            [_shard(0, 0.5, 0.12, 0.20), _shard(1, 0.9, 0.55, 0.91)],
            version_epoch=0,
        )
        self.assertEqual(dec.quarantined_shards, (1,))
        self.assertEqual(dec.shard_weights[1], 0.0)
        self.assertAlmostEqual(dec.shard_weights[0], 1.0, places=12)

    def test_cross_batch_cavitation_drift_triggers_alert_and_quarantine(self) -> None:
        gate = CavitationGateService(
            CavitationGateConfig(stall_risk_threshold=0.95, drift_z_threshold=2.0),
            version_epoch=0,
        )
        gate.evaluate_shards([_shard(0, 0.5, 0.10, 0.12), _shard(1, 0.5, 0.11, 0.14)], 0)
        gate.evaluate_shards([_shard(0, 0.5, 0.10, 0.12), _shard(1, 0.5, 0.12, 0.15)], 0)
        dec = gate.evaluate_shards([_shard(0, 0.5, 0.11, 0.14), _shard(1, 0.5, 0.50, 0.52)], 0)
        self.assertTrue(dec.drift_alert)
        self.assertIn(1, dec.quarantined_shards)

    def test_version_fence_rejects_stale_epoch_and_rollback_resets_baseline(self) -> None:
        gate = CavitationGateService(version_epoch=2)
        with self.assertRaises(ValueError):
            gate.evaluate_shards([_shard(0)], version_epoch=1)
        gate.evaluate_shards([_shard(0, 0.5, 0.10, 0.12), _shard(1, 0.5, 0.90, 0.95)], 2)
        gate.reset_for_version(3)
        self.assertEqual(gate.version_epoch, 3)
        dec = gate.evaluate_shards([_shard(0, 0.5, 0.30, 0.35)], version_epoch=3)
        self.assertFalse(dec.drift_alert)
        self.assertEqual(dec.quarantined_shards, ())

    def test_empty_shard_summary_returns_clean_decision(self) -> None:
        gate = CavitationGateService(version_epoch=0)
        dec = gate.evaluate_shards([], version_epoch=0)
        self.assertTrue(dec.gate_passed)
        self.assertEqual(dec.evaluated_shards, 0)
        self.assertEqual(dec.shard_weights, {})


if __name__ == "__main__":
    unittest.main()
