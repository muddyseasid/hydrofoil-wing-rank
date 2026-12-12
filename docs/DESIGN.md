# Design Document: hydrofoil_wing_rank

## 1. Architecture and Dependency Graph

The package is structured as a strict directed acyclic graph (DAG) of seven isolated subpackages plus top-level orchestration (`pipeline.py`, `http_api.py`, `cli.py`):

```text
foil_cand_intake
      |
      v
lift_drag_norm
      |
      v
wing_shard_scorer -------> aoa_rank_accum
      |
      +------------------> cavitation_gate

foil_version_db (standalone SQLite WAL persistence)

wing_parity_probe -> [intake, norm, scorer, accum, gate, version_db]
pipeline          -> [intake, norm, scorer, accum, gate, version_db]
http_api          -> [pipeline, wing_parity_probe]
cli               -> [pipeline, http_api, wing_parity_probe]
```

Cross-subpackage imports are restricted to public package exports (`__init__.py`), typed dataclasses (`contracts.py`), and service classes (`service.py`). No shared utility dump module exists.

## 2. Numerical Alignment and Invariance Strategy

### 2.1 Canonical Intake and Mask Isolation
All raw candidate records pass through `FoilCandidateIntakeService` before any statistical or ranking calculation:
- Padding slots (`is_padding=True`) and out-of-stock wings (`in_stock=False`) are excluded prior to bucket counts and moment sums.
- Records with `catalog_ts > causal_cutoff_ts` are discarded so post-race or future catalog mutations cannot leak into active ranking windows.
- Non-finite floats (`NaN`, `Inf`, `-Inf`) and physically invalid measurements are rejected deterministically.
- Every accepted candidate is mapped to a shard via `blake2b(f"{race_class}|{foil_sku}|{query_seq}") % shard_count` and sorted by `(race_class, foil_sku, query_seq, query_id)`.

### 2.2 Offset-Invariant Normalization
`LiftDragNormalizer` groups accepted candidates by `(race_class, query_id)`. Within each bucket, exact rational differences are shifted relative to the canonical first-valid candidate anchor before squaring. Re-anchoring across merged shards uses exact parallel-axis identities in `fractions.Fraction`, eliminating precision loss when measurements carry large constant offsets (for example `1e9 + delta`). Zero-variance buckets (`var == 0` or `count < 2`) deterministically emit `z = 0.0` without division errors, and missing requested buckets are reported in `empty_buckets`.

### 2.3 Exact Rational Score Reduction and Deterministic Tie-Breaking
`WingShardScorer` evaluates candidate features and preference weights in `fractions.Fraction`, summing shard totals exactly and quantizing final readouts to 12 decimal places (`ROUND_HALF_EVEN`). Top-K sorting breaks exact score ties deterministically on `(race_class, foil_sku, query_seq, query_id)`. Because per-batch contributions are retained rationally, retracting a revoked batch restores exact clean-state scores and shard summaries with zero floating-point drift.

### 2.4 Pairwise Margin Gradient Accumulation
`AoARankAccumulator` forms canonical `(winner, loser)` pairs inside each `(query_id, race_class)` group whenever `label_relevance` differs by at least `min_relevance_gap`. Pairwise hinge gradients are averaged in exact `fractions.Fraction`, clipped by L2 norm when exceeding `l2_clip_norm`, and applied with a monotonic regatta-decay learning rate and weight decay. Staging order and micro-batch slicing do not alter the resulting weight vector.

### 2.5 Cavitation Stall Drift Gate
`CavitationGateService` tracks a bounded sliding rational baseline of healthy shard cavitation risks. Any shard breaching `stall_risk_threshold` or cross-batch `drift_z_threshold` is quarantined (`weight = 0.0`). Active shard weights are computed via maximum-shifted exponential normalization so extreme logits (`+1000.0` or `-1000.0`) never trigger overflow or underflow errors, and active weights deterministically sum to `1.0`.

Before normalization, `screen_candidates` applies the candidate-level stall screen: per-foil cavitation threshold plus a robust median/MAD extreme-number rule on the unbounded scoring columns. Marked foils are filtered out of the normalization input, so they cannot shift bucket moments or z-scores and cannot reach `WingShardScorer` Top-K or `AoARankAccumulator` gradients. This surgical removal preserves healthy shard-mates (avoiding whole-shard/whole-batch stops that would block pre-race wing selection), while the shard-level quarantine remains the cross-batch backstop. The pipeline evaluates the shard gate once per committed batch and persists the healthy baseline from that same decision (`commit_healthy_baseline`), so a batch counts exactly one consecutive strike.

## 3. Persistence, Concurrency, and Rollback Fencing

`FoilVersionLedger` uses SQLite in WAL mode (`PRAGMA journal_mode=WAL`) with explicit `BEGIN IMMEDIATE` transactions across four tables:
- `foil_versions`: checkpointed weight vectors, parent epoch links, ranking digests, and lifecycle status (`active`, `superseded`, `rolled_back`).
- `wing_rank_commits`: idempotent `batch_key` registry with canonical `payload_hash` verification.
- `revoked_foils`: append-only audit trail for late batch retractions and rollbacks.
- `ledger_meta`: authoritative `active_epoch` counter for optimistic concurrency checks.

When `HydrofoilRankPipeline.rollback_to_epoch(target_epoch)` executes:
1. The WAL ledger atomically marks descendant commits `rolled_back`, records audit rows in `revoked_foils`, restores the checkpointed weight vector, and advances `active_epoch` monotonically to `current_epoch + 1`.
2. `LiftDragNormalizer`, `WingShardScorer`, `AoARankAccumulator`, and `CavitationGateService` are synchronously reset to `new_active_epoch`, wiping uncommitted staged buffers, drift baselines, and quarantine counters so any stale pre-rollback submission is fenced and rejected.

## 4. Phase-2 Extension Hooks

The current release intentionally scopes persistence and feature modeling to single-venue flat-water and ocean slalom/course racing. Three clean extension seams are preserved for Phase-2:
1. **Coupled Mast/Fuselage Feature Terms**: `NormalizedFoilFeature` and `ScoringWeights` can be extended with a versioned schema tag to add mast-stiffness and fuselage-length interaction terms without changing ledger table layouts.
2. **Venue-Specific Prior Transfer**: `FoilVersionLedger` stores `parent_epoch` lineage, allowing a future warm-start loader to branch regatta weight priors across venues while preserving immutable audit history.
3. **Read-Only Committee Snapshots**: SQLite WAL mode supports concurrent non-blocking readers, enabling a future snapshot exporter for race-committee telemetry dashboards without stalling micro-batch commits.
