"""Tests for foil_version_db SQLite WAL ledger, concurrency, and rollback."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from hydrofoil_wing_rank.foil_version_db import FoilVersionLedger


class TestFoilVersionDb(unittest.TestCase):
    def test_file_backed_sqlite_enables_wal_journal_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = str(Path(tmp) / "foil_ledger.sqlite3")
            ledger = FoilVersionLedger(db_path=db_file)
            try:
                self.assertEqual(ledger.journal_mode(), "wal")
                self.assertEqual(ledger.active_epoch(), 0)
            finally:
                ledger.close()

    def test_optimistic_concurrency_rejects_stale_expected_epoch(self) -> None:
        ledger = FoilVersionLedger(":memory:")
        try:
            w1 = (0.44, 0.19, 0.21, 0.13, 0.34)
            ok = ledger.commit_rank_batch("b1", "h1", 0, w1, "d1", 10)
            self.assertEqual(ok.status, "committed")
            self.assertEqual(ok.version_epoch, 1)

            stale = ledger.commit_rank_batch("b2", "h2", 0, w1, "d2", 10)
            self.assertEqual(stale.status, "stale_version")
            self.assertEqual(ledger.active_epoch(), 1)
        finally:
            ledger.close()

    def test_idempotent_replay_and_conflicting_payload_detection(self) -> None:
        ledger = FoilVersionLedger(":memory:")
        try:
            w1 = (0.43, 0.18, 0.22, 0.12, 0.35)
            first = ledger.commit_rank_batch("batch-x", "hash-same", 0, w1, "dig-1", 8)
            replay = ledger.commit_rank_batch("batch-x", "hash-same", 0, w1, "dig-1", 8)
            conflict = ledger.commit_rank_batch("batch-x", "hash-other", 1, w1, "dig-2", 8)

            self.assertEqual(first.status, "committed")
            self.assertEqual(replay.status, "idempotent_replay")
            self.assertEqual(replay.version_epoch, 1)
            self.assertEqual(conflict.status, "conflict")
            self.assertEqual(ledger.active_epoch(), 1)
        finally:
            ledger.close()

    def test_late_batch_revocation_records_immutable_audit_row(self) -> None:
        ledger = FoilVersionLedger(":memory:")
        try:
            w1 = (0.43, 0.18, 0.22, 0.12, 0.35)
            ledger.commit_rank_batch("batch-rev", "h-rev", 0, w1, "d-1", 6)
            self.assertTrue(ledger.revoke_batch("batch-rev", reason="sensor_glitched"))
            self.assertFalse(ledger.revoke_batch("batch-rev", reason="already_revoked"))

            commits = ledger.list_commits()
            self.assertEqual(commits[0].status, "revoked")
            revs = ledger.list_revocations()
            self.assertEqual(len(revs), 1)
            self.assertEqual(revs[0].reason, "sensor_glitched")
        finally:
            ledger.close()

    def test_rollback_restores_weights_revokes_descendants_and_advances_fence(self) -> None:
        init_w = (0.42, 0.18, 0.22, 0.12, 0.35)
        w1 = (0.45, 0.19, 0.21, 0.13, 0.34)
        w2 = (0.50, 0.21, 0.19, 0.14, 0.30)
        ledger = FoilVersionLedger(":memory:", initial_weights=init_w)
        try:
            ledger.commit_rank_batch("b1", "h1", 0, w1, "d1", 10)
            ledger.commit_rank_batch("b2", "h2", 1, w2, "d2", 12)
            rb = ledger.rollback_to_epoch(target_epoch=0)

            self.assertEqual(rb.previous_epoch, 2)
            self.assertEqual(rb.restored_epoch, 0)
            self.assertEqual(rb.new_active_epoch, 3)
            self.assertEqual(rb.restored_weights, init_w)
            self.assertEqual(rb.revoked_batch_keys, ("b1", "b2"))
            self.assertEqual(ledger.active_epoch(), 3)

            # Pre-rollback worker holding epoch=2 must be rejected.
            stale_after_rb = ledger.commit_rank_batch("b3", "h3", 2, w2, "d3", 5)
            self.assertEqual(stale_after_rb.status, "stale_version")
        finally:
            ledger.close()

    def test_rollback_to_missing_epoch_raises_value_error(self) -> None:
        ledger = FoilVersionLedger(":memory:")
        try:
            with self.assertRaises(ValueError):
                ledger.rollback_to_epoch(target_epoch=99)
            snap = ledger.ledger_snapshot()
            self.assertEqual(snap["active_epoch"], 0)
            self.assertEqual(len(snap["versions"]), 1)
        finally:
            ledger.close()


if __name__ == "__main__":
    unittest.main()
