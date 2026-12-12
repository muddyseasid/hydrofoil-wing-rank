"""Tests for wing_parity_probe six-mode parity, fault replay, and benchmarks."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from hydrofoil_wing_rank.wing_parity_probe import (
    WingParityProbeService,
    build_synthetic_regatta_candidates,
)


class TestWingParityProbe(unittest.TestCase):
    def setUp(self) -> None:
        self.probe = WingParityProbeService()

    def test_six_mode_parity_matches_bit_identically(self) -> None:
        result = self.probe.verify_six_mode_parity(top_k=5)
        self.assertTrue(result.all_matched)
        self.assertEqual(len(result.modes), 6)
        modes = {m.mode for m in result.modes}
        self.assertEqual(
            modes,
            {"full_batch", "single", "micro_batch", "shuffled", "sharded", "padded"},
        )
        for report in result.modes:
            self.assertTrue(report.matches_reference)
            self.assertEqual(report.digest, result.reference_digest)

    def test_synthetic_regatta_generator_is_deterministic(self) -> None:
        a = build_synthetic_regatta_candidates(count=14, seed=2026)
        b = build_synthetic_regatta_candidates(count=14, seed=2026)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 14)

    def test_six_mode_parity_with_custom_small_candidate_set(self) -> None:
        cands = build_synthetic_regatta_candidates(count=10, seed=777, query_id="q-custom")
        result = self.probe.verify_six_mode_parity(candidates=cands, top_k=3)
        self.assertTrue(result.all_matched)
        self.assertEqual(len(result.modes[0].top_k_skus), 3)

    def test_fault_replay_passes_all_checks_in_memory(self) -> None:
        res = self.probe.run_fault_replay(":memory:")
        self.assertTrue(res.parity_passed)
        self.assertTrue(res.idempotent_replay_ok)
        self.assertTrue(res.conflict_detected)
        self.assertTrue(res.stale_version_fenced)
        self.assertTrue(res.retraction_matches_clean)
        self.assertTrue(res.rollback_fenced_all_modules)
        self.assertTrue(res.quarantine_triggered)
        self.assertTrue(res.all_passed)

    def test_fault_replay_passes_on_file_backed_wal_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "replay.sqlite3")
            res = self.probe.run_fault_replay(db_path=db_path)
            self.assertTrue(res.all_passed)

    def test_benchmark_reports_throughput_p95_and_bounded_memory(self) -> None:
        metrics = self.probe.run_benchmark(items=120, batches=6)
        self.assertEqual(metrics.items, 120)
        self.assertEqual(metrics.batches, 6)
        self.assertGreater(metrics.throughput_items_per_sec, 0.0)
        self.assertGreaterEqual(metrics.p95_batch_ms, 0.0)
        self.assertGreater(metrics.peak_memory_kib, 0.0)
        self.assertTrue(metrics.memory_linear_ok)


if __name__ == "__main__":
    unittest.main()
