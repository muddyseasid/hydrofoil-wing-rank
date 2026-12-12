"""SQLite WAL ledger enforcing optimistic concurrency, idempotency, and rollback."""

from __future__ import annotations

from contextlib import contextmanager
import json
import sqlite3
import threading
import time
from typing import Any, Iterator

from hydrofoil_wing_rank.foil_version_db.contracts import (
    BatchCommitRecord,
    CommitOutcome,
    RevocationRecord,
    RollbackOutcome,
    VersionRecord,
)

_DEFAULT_WEIGHTS: tuple[float, float, float, float, float] = (0.42, 0.18, 0.22, 0.12, 0.35)


def _encode_weights(weights: tuple[float, float, float, float, float]) -> str:
    return json.dumps([float(w) for w in weights], separators=(",", ":"))


def _decode_weights(raw: str) -> tuple[float, float, float, float, float]:
    vals = [float(x) for x in json.loads(raw)]
    if len(vals) != 5:
        raise ValueError("corrupted weights vector in foil_versions")
    return (vals[0], vals[1], vals[2], vals[3], vals[4])


class FoilVersionLedger:
    """Persistent SQLite WAL ledger for hydrofoil ranking versions and batches."""

    def __init__(
        self,
        db_path: str = ":memory:",
        initial_weights: tuple[float, float, float, float, float] = _DEFAULT_WEIGHTS,
    ) -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema(initial_weights)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def _immediate_tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
                if self._conn.in_transaction:
                    self._conn.execute("COMMIT")
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    def _init_schema(self, initial_weights: tuple[float, float, float, float, float]) -> None:
        with self._lock:
            for pragma in (
                "PRAGMA journal_mode=WAL",
                "PRAGMA synchronous=NORMAL",
                "PRAGMA foreign_keys=ON",
                "PRAGMA busy_timeout=5000",
            ):
                self._conn.execute(pragma)
        ddls = (
            "CREATE TABLE IF NOT EXISTS ledger_meta (meta_key TEXT PRIMARY KEY, meta_value TEXT NOT NULL)",
            "CREATE TABLE IF NOT EXISTS foil_versions (version_epoch INTEGER PRIMARY KEY, parent_epoch INTEGER NOT NULL, weights_json TEXT NOT NULL, ranking_digest TEXT NOT NULL, status TEXT NOT NULL, created_ts INTEGER NOT NULL)",
            "CREATE TABLE IF NOT EXISTS wing_rank_commits (batch_key TEXT PRIMARY KEY, payload_hash TEXT NOT NULL, version_epoch INTEGER NOT NULL, candidate_count INTEGER NOT NULL, status TEXT NOT NULL, committed_ts INTEGER NOT NULL)",
            "CREATE TABLE IF NOT EXISTS revoked_foils (revocation_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_key TEXT NOT NULL, reason TEXT NOT NULL, revoked_at_epoch INTEGER NOT NULL, revoked_ts INTEGER NOT NULL)",
        )
        with self._immediate_tx() as conn:
            for ddl in ddls:
                conn.execute(ddl)
            if conn.execute("SELECT 1 FROM ledger_meta WHERE meta_key = 'active_epoch'").fetchone() is None:
                now_ts = int(time.time())
                conn.execute(
                    "INSERT INTO foil_versions VALUES (0, 0, ?, 'genesis', 'active', ?)",
                    (_encode_weights(initial_weights), now_ts),
                )
                conn.execute("INSERT INTO ledger_meta VALUES ('active_epoch', '0')")

    def journal_mode(self) -> str:
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode").fetchone()
            return str(row[0]).lower() if row is not None else ""

    def active_epoch(self) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT meta_value FROM ledger_meta WHERE meta_key = 'active_epoch'"
            ).fetchone()
            return int(row["meta_value"]) if row is not None else 0

    def _row_to_version(self, row: sqlite3.Row) -> VersionRecord:
        return VersionRecord(
            version_epoch=int(row["version_epoch"]),
            parent_epoch=int(row["parent_epoch"]),
            weights=_decode_weights(str(row["weights_json"])),
            ranking_digest=str(row["ranking_digest"]),
            status=str(row["status"]),
            created_ts=int(row["created_ts"]),
        )

    def get_version(self, version_epoch: int) -> VersionRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM foil_versions WHERE version_epoch = ?", (int(version_epoch),)
            ).fetchone()
            return None if row is None else self._row_to_version(row)

    def commit_rank_batch(
        self,
        batch_key: str,
        payload_hash: str,
        expected_epoch: int,
        next_weights: tuple[float, float, float, float, float],
        ranking_digest: str,
        candidate_count: int,
        commit_ts: int | None = None,
    ) -> CommitOutcome:
        """Atomically commit a ranking batch with idempotency and epoch fencing."""
        ts = int(time.time()) if commit_ts is None else int(commit_ts)
        with self._immediate_tx() as conn:
            existing = conn.execute(
                "SELECT payload_hash, status, version_epoch FROM wing_rank_commits WHERE batch_key = ?",
                (batch_key,),
            ).fetchone()
            if existing is not None:
                prev_epoch = int(existing["version_epoch"])
                if str(existing["payload_hash"]) == payload_hash and str(existing["status"]) == "committed":
                    return CommitOutcome("idempotent_replay", prev_epoch, batch_key, "duplicate batch_key with identical payload hash")
                return CommitOutcome("conflict", prev_epoch, batch_key, "batch_key already used with conflicting payload or revoked state")

            cur_epoch = int(conn.execute("SELECT meta_value FROM ledger_meta WHERE meta_key = 'active_epoch'").fetchone()["meta_value"])
            if int(expected_epoch) != cur_epoch:
                return CommitOutcome("stale_version", cur_epoch, batch_key, f"expected_epoch={expected_epoch} mismatches active_epoch={cur_epoch}")

            new_epoch = cur_epoch + 1
            conn.execute("UPDATE foil_versions SET status = 'superseded' WHERE version_epoch = ?", (cur_epoch,))
            conn.execute(
                "INSERT INTO foil_versions VALUES (?, ?, ?, ?, 'active', ?)",
                (new_epoch, cur_epoch, _encode_weights(next_weights), ranking_digest, ts),
            )
            conn.execute(
                "INSERT INTO wing_rank_commits VALUES (?, ?, ?, ?, 'committed', ?)",
                (batch_key, payload_hash, new_epoch, int(candidate_count), ts),
            )
            conn.execute("UPDATE ledger_meta SET meta_value = ? WHERE meta_key = 'active_epoch'", (str(new_epoch),))
            return CommitOutcome("committed", new_epoch, batch_key, "batch committed")

    def revoke_batch(self, batch_key: str, reason: str = "late_retraction", revoke_ts: int | None = None) -> bool:
        """Mark a committed batch as revoked and log an audit entry."""
        ts = int(time.time()) if revoke_ts is None else int(revoke_ts)
        with self._immediate_tx() as conn:
            row = conn.execute("SELECT status FROM wing_rank_commits WHERE batch_key = ?", (batch_key,)).fetchone()
            if row is None or str(row["status"]) != "committed":
                return False
            cur_epoch = int(conn.execute("SELECT meta_value FROM ledger_meta WHERE meta_key = 'active_epoch'").fetchone()["meta_value"])
            conn.execute("UPDATE wing_rank_commits SET status = 'revoked' WHERE batch_key = ?", (batch_key,))
            conn.execute(
                "INSERT INTO revoked_foils(batch_key, reason, revoked_at_epoch, revoked_ts) VALUES (?, ?, ?, ?)",
                (batch_key, reason, cur_epoch, ts),
            )
            return True

    def rollback_to_epoch(self, target_epoch: int, rollback_ts: int | None = None) -> RollbackOutcome:
        """Atomically roll back weights to target_epoch and advance fence epoch."""
        ts = int(time.time()) if rollback_ts is None else int(rollback_ts)
        with self._immediate_tx() as conn:
            cur_epoch = int(conn.execute("SELECT meta_value FROM ledger_meta WHERE meta_key = 'active_epoch'").fetchone()["meta_value"])
            target_row = conn.execute("SELECT * FROM foil_versions WHERE version_epoch = ?", (int(target_epoch),)).fetchone()
            if target_row is None:
                raise ValueError(f"target_epoch={target_epoch} does not exist")
            if int(target_epoch) > cur_epoch:
                raise ValueError("cannot roll back to a future epoch")

            restored_weights = _decode_weights(str(target_row["weights_json"]))
            affected = conn.execute(
                "SELECT batch_key FROM wing_rank_commits WHERE version_epoch > ? AND status = 'committed' ORDER BY version_epoch ASC, batch_key ASC",
                (int(target_epoch),),
            ).fetchall()
            revoked_keys = tuple(str(r["batch_key"]) for r in affected)

            new_epoch = cur_epoch + 1
            conn.execute("UPDATE foil_versions SET status = 'rolled_back' WHERE version_epoch > ? AND version_epoch <= ?", (int(target_epoch), cur_epoch))
            for b_key in revoked_keys:
                conn.execute("UPDATE wing_rank_commits SET status = 'rolled_back' WHERE batch_key = ?", (b_key,))
                conn.execute(
                    "INSERT INTO revoked_foils(batch_key, reason, revoked_at_epoch, revoked_ts) VALUES (?, ?, ?, ?)",
                    (b_key, f"rollback_to_{target_epoch}", new_epoch, ts),
                )
            conn.execute(
                "INSERT INTO foil_versions VALUES (?, ?, ?, ?, 'active', ?)",
                (new_epoch, int(target_epoch), _encode_weights(restored_weights), str(target_row["ranking_digest"]), ts),
            )
            conn.execute("UPDATE ledger_meta SET meta_value = ? WHERE meta_key = 'active_epoch'", (str(new_epoch),))
            return RollbackOutcome(cur_epoch, int(target_epoch), new_epoch, revoked_keys, restored_weights)

    def list_versions(self) -> tuple[VersionRecord, ...]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM foil_versions ORDER BY version_epoch ASC").fetchall()
            return tuple(self._row_to_version(r) for r in rows)

    def list_commits(self) -> tuple[BatchCommitRecord, ...]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM wing_rank_commits ORDER BY version_epoch ASC, batch_key ASC").fetchall()
            return tuple(
                BatchCommitRecord(str(r["batch_key"]), str(r["payload_hash"]), int(r["version_epoch"]), int(r["candidate_count"]), str(r["status"]), int(r["committed_ts"]))
                for r in rows
            )

    def list_revocations(self) -> tuple[RevocationRecord, ...]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM revoked_foils ORDER BY revocation_id ASC").fetchall()
            return tuple(
                RevocationRecord(int(r["revocation_id"]), str(r["batch_key"]), str(r["reason"]), int(r["revoked_at_epoch"]), int(r["revoked_ts"]))
                for r in rows
            )

    def ledger_snapshot(self) -> dict[str, Any]:
        active = self.active_epoch()
        cur = self.get_version(active)
        return {
            "active_epoch": active,
            "journal_mode": self.journal_mode(),
            "active_weights": list(cur.weights) if cur is not None else [],
            "versions": [v.to_dict() for v in self.list_versions()],
            "commits": [c.to_dict() for c in self.list_commits()],
            "revocation_count": len(self.list_revocations()),
        }
