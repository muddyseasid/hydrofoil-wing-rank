"""Contracts for SQLite WAL hydrofoil ranking-version persistence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class VersionRecord:
    """Single checkpointed ranking-weight version row in foil_versions."""

    version_epoch: int
    parent_epoch: int
    weights: tuple[float, float, float, float, float]
    ranking_digest: str
    status: str
    created_ts: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_epoch": self.version_epoch,
            "parent_epoch": self.parent_epoch,
            "weights": list(self.weights),
            "ranking_digest": self.ranking_digest,
            "status": self.status,
            "created_ts": self.created_ts,
        }


@dataclass(frozen=True)
class BatchCommitRecord:
    """Committed or revoked ranking batch entry in wing_rank_commits."""

    batch_key: str
    payload_hash: str
    version_epoch: int
    candidate_count: int
    status: str
    committed_ts: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_key": self.batch_key,
            "payload_hash": self.payload_hash,
            "version_epoch": self.version_epoch,
            "candidate_count": self.candidate_count,
            "status": self.status,
            "committed_ts": self.committed_ts,
        }


@dataclass(frozen=True)
class RevocationRecord:
    """Audit row in revoked_foils for late retraction or rollback."""

    revocation_id: int
    batch_key: str
    reason: str
    revoked_at_epoch: int
    revoked_ts: int


@dataclass(frozen=True)
class CommitOutcome:
    """Result of an optimistic version-fenced batch commit attempt."""

    status: str
    version_epoch: int
    batch_key: str
    message: str


@dataclass(frozen=True)
class RollbackOutcome:
    """Result of an atomic version rollback with fenced epoch advance."""

    previous_epoch: int
    restored_epoch: int
    new_active_epoch: int
    revoked_batch_keys: tuple[str, ...]
    restored_weights: tuple[float, float, float, float, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "previous_epoch": self.previous_epoch,
            "restored_epoch": self.restored_epoch,
            "new_active_epoch": self.new_active_epoch,
            "revoked_batch_keys": list(self.revoked_batch_keys),
            "restored_weights": list(self.restored_weights),
        }
