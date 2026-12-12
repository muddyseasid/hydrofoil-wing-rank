# Functional & Verification Specification: hydrofoil_wing_rank

## 1. Scope and Runtime Constraints

- **Runtime**: Python 3.11+ standard library only (`dependencies = []`).
- **Determinism**: Single-item, micro-batch, full-batch, shuffled, sharded, and padded executions must emit bit-identical Top-K SKUs, 12-decimal exact score strings, updated AoA weight tuples, and SHA-256 digests.
- **Memory Bound**: Micro-batch benchmark execution must maintain linear O(N) heap growth measured via `tracemalloc`.
- **Persistence**: File-backed SQLite databases must enable `journal_mode=WAL` and serialize writes via `BEGIN IMMEDIATE`.

## 2. Subpackage Interface Specifications

### 2.1 `foil_cand_intake`
- Input: `Iterable[RawFoilCandidate]`, optional `cutoff_ts`, optional `batch_key_override`.
- Rules:
  - Drop when `is_padding is True` or `in_stock is False`.
  - Drop when any numeric measurement is `bool` or non-finite (`NaN`, `+/-Inf`).
  - Drop when `catalog_ts > causal_cutoff_ts`.
  - Drop when physical measurements fall outside configured wind, area, aspect ratio, shim angle, rider weight, cavitation risk, or relevance bounds.
  - Deduplicate identical `(race_class, foil_sku, query_seq, query_id)` keeping the earliest causal `catalog_ts`.
  - Assign shard via `blake2b(f"{race_class}|{foil_sku}|{query_seq}") % shard_count`.

### 2.2 `lift_drag_norm`
- Groups candidates by `f"{race_class}::{query_id}"`.
- Anchors each bucket's shifted sufficient statistics to the canonical first-valid candidate.
- Guards zero-variance (`std == 0`) and single-candidate buckets by emitting `z = 0.0` and setting `zero_var_flags`.
- Records missing `expected_buckets` in `empty_buckets`.
- Supports `retract_batch(batch_key)` and `reset_for_version(new_version_epoch)`.

### 2.3 `wing_shard_scorer`
- Scores features in exact `fractions.Fraction` arithmetic and quantizes readouts to 12 decimals (`ROUND_HALF_EVEN`).
- Breaks score ties deterministically by `(race_class, foil_sku, query_seq, query_id)`.
- Excludes shards listed in `quarantined_shards` and applies optional active `shard_weights`.
- Retracting a batch removes its rational records cleanly with zero residual drift.

### 2.4 `aoa_rank_accum`
- Stages `RankedFoilEntry` records under an active `version_epoch` fence; mismatched epochs raise `ValueError`.
- Computes exact rational pairwise hinge gradients over canonical `(winner, loser)` pairs with `label_relevance` gap >= `min_relevance_gap`.
- Clips gradient L2 norm to `l2_clip_norm`, applies `base_lr / (1 + regatta_decay * step_index)` and `weight_decay`.
- `rollback_to_version(...)` wipes all staged buffers, restores checkpointed weights, and advances the active fence.

### 2.5 `cavitation_gate`
- Normalizes active shard reliability weights via maximum-shifted exponentials safe across `[-1000, +1000]` logits.
- Quarantines shards exceeding `stall_risk_threshold` or cross-batch `drift_z_threshold` with `reliability_weight = 0.0`.
- `screen_candidates(candidates, version_epoch)` performs a **candidate-level** stall screen on raw canonical records before normalization: a foil is marked `cavitation_stall` when its own `cavitation_risk >= foil_stall_risk_threshold` (default `stall_risk_threshold`), and `extreme_measurement_outlier` when its robust median/MAD standardized score on `lift_drag_ratio`/`chord_camber_pct`/`takeoff_knots` exceeds `extreme_feature_z` (default 6.0; zero-spread columns are skipped so constant rigging conditions are healthy). Marked foils are excluded from normalization input, scoring, Top-K, and AoA staging; the pipeline response exposes `stalled_foils`, `stalled_skus`, and a `candidate_quorum` block.
- Rejects stale `version_epoch` evaluations and wipes baseline/strike state on `reset_for_version`.

### 2.6 `foil_version_db`
- `commit_rank_batch` returns:
  - `committed` when `batch_key` is new and `expected_epoch == active_epoch`.
  - `idempotent_replay` when `batch_key` and `payload_hash` match an existing committed row.
  - `conflict` when `batch_key` exists with a different `payload_hash` or revoked state.
  - `stale_version` when `expected_epoch != active_epoch`.
- `rollback_to_epoch(target_epoch)` marks descendant commits `rolled_back`, logs `revoked_foils`, restores weights, and increments `active_epoch` monotonically.

### 2.7 `wing_parity_probe`
- `verify_six_mode_parity`: validates all six execution modes against the full-batch reference digest.
- `run_fault_replay`: verifies parity, idempotency, conflict detection, stale fencing, late retraction parity, cross-module rollback fencing, and stall quarantine.
- `run_benchmark`: measures throughput, P95 micro-batch latency in ms, and `tracemalloc` peak memory KiB.
- `run_stall_reconcile_audit`: for each condition profile (`nominal`, `wind_large_offset` (+30 kn constant sensor offset), `constant_shim` (fixed 2.5°), and their combination) verifies bit-identical `(ranking_digest, Top-K score strings, updated weights)` across clean-direct, stall-contained, and rollback-to-epoch-0-then-reconcile executions; verifies six-mode parity under each condition; runs a file-backed WAL rollback reconciliation; and adjudicates a 1000-wing full-pipeline time gate (`--max-pipeline-ms`, default 5000) and peak-memory gate (`--max-peak-memory-kib`, default 98304, plus < 65536 bytes/item). Returns `StallReconcileReport` and the CLI writes it to `evidence/stall_audit.json`; exit code is 0 iff every clause and performance gate passes.

## 3. HTTP & CLI Contract

- HTTP endpoints return JSON with explicit status codes (`200`, `400`, `404`, `409`).
- CLI subcommands:
  - `demo`: exits `0` when six-mode parity holds.
  - `bench`: exits `0` when bounded linear memory holds.
  - `fault-replay`: exits `0` iff all seven fault checks pass.
  - `stall-audit`: exits `0` iff all stall-containment, reconciliation, condition-equivalence, and 1000-wing performance clauses pass; writes the evidence JSON report.
  - `serve`: runs `ThreadingHTTPServer` until interrupted.

## 4. Phase-2 Non-Goals (Deferred)

- Distributed multi-writer consensus across remote SQLite files is deferred to Phase-2.
- Non-linear neural re-ranker scoring heads are out of scope for this rational linear baseline.
