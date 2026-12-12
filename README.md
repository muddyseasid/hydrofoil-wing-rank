> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# hydrofoil_wing_rank

Pure Python 3.11 standard-library micro-batch sharded scoring, angle-of-attack (AoA) preference ranking, and numerical alignment service for windsurfing racing hydrofoil carbon-wing selection.

## Local Verification and CLI

Run the full unit test suite and verification commands directly with Python 3.11+ (zero third-party packages required):

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
pytest -q
PYTHONPATH=src python3 -m hydrofoil_wing_rank demo --count 18 --top-k 5
PYTHONPATH=src python3 -m hydrofoil_wing_rank bench --items 400 --batches 8
PYTHONPATH=src python3 -m hydrofoil_wing_rank fault-replay
PYTHONPATH=src python3 -m hydrofoil_wing_rank stall-audit --items 1000 --output evidence/stall_audit.json
```

`stall-audit` adjudicates the test-sea cavitation-stall scenario end to end and writes
the machine-readable evidence report (`evidence/stall_audit.json`): per-foil stall
screening before normalization, bit-identical ranking/weights between the clean
reference and the stall-contaminated batch, rollback-to-checkpoint reconciliation,
wind-large-offset and constant-shim condition equivalence, six-mode shard parity, and
the 1000-wing time/tracemalloc peak-memory gates. The same adjudication is reproducible
via `bash scripts/stall-evidence.sh` (runs the full suite plus the audit).

Start the local HTTP API server without containers:

```bash
PYTHONPATH=src python3 -m hydrofoil_wing_rank serve --host 127.0.0.1 --port 8000
```

## Domain Overview and Architecture

Windsurfing hydrofoil racing matches front carbon-wing geometry (area, aspect ratio, chord camber, lift-to-drag ratio, takeoff speed) and stabilizer shim angle against wind speed and rider weight. Under distributed micro-batch ranking, floating-point re-association, out-of-order arrivals, padded candidate slots, or stale workers can alter Top-K orderings and gradient updates.

`hydrofoil_wing_rank` organizes the workflow into seven isolated subpackages under `src/hydrofoil_wing_rank/`:

- `foil_cand_intake`: Causal catalog timestamp cutoff, out-of-stock and padding slot masking, finite numeric bounds validation, and deterministic `blake2b` canonical `(race_class, foil_sku, query_seq)` shard routing.
- `lift_drag_norm`: First-valid-candidate anchored exact rational feature normalization for lift-to-drag ratio, chord camber, and takeoff speed, with zero-variance and empty-query-bucket guards.
- `wing_shard_scorer`: Exact `fractions.Fraction` rational micro-batch score reducer (12-decimal `ROUND_HALF_EVEN` readout), deterministic tie-breaking Top-K ranking, and zero-drift late-batch retraction.
- `aoa_rank_accum`: Pairwise margin ranking-weight micro-batch gradient accumulator with L2 norm clipping, regatta-decay learning rate schedule, version fencing, and atomic staged-buffer wipe on rollback.
- `cavitation_gate`: Cross-batch ventilation/cavitation stall drift detector, maximum-shifted overflow-safe shard reliability weighting, outlier shard quarantine, **candidate-level stall/extreme-number screening (`screen_candidates`, median/MAD robust rule) that removes individual stalled foils before normalization so they cannot pollute official weights while healthy shard-mates stay selectable**, and policy version fencing.
- `foil_version_db`: SQLite WAL ranking-version ledger (`foil_versions`, `wing_rank_commits`, `revoked_foils`) using `BEGIN IMMEDIATE` optimistic version concurrency, idempotent replay/conflict detection, late revocation, and fenced rollback.
- `wing_parity_probe`: Six-mode execution parity verifier (`single`, `micro_batch`, `full_batch`, `shuffled`, `sharded`, `padded`), end-to-end fault-replay audit, **stall-reconcile evidence audit (`run_stall_reconcile_audit`) covering containment/rollback/constant-condition equivalence and the 1000-wing perf gate**, and `tracemalloc` linear memory benchmark.

## HTTP API and Configuration

Default thresholds and ranking hyperparameters live in `config/defaults.json`. The stdlib `ThreadingHTTPServer` exposes:

- `GET /healthz`: Service status and active version epoch.
- `GET /routes`: Registered route catalog.
- `POST /api/v1/foils/rank-batch`: Ingest and rank a candidate micro-batch with optimistic `expected_epoch` and idempotent `batch_key`.
- `GET /api/v1/foils/ledger`: Inspect persisted SQLite WAL versions, commits, revocations, and synchronized module epochs.
- `POST /api/v1/foils/rollback`: Atomically roll back to a prior checkpoint epoch and advance the monotonic fence across all downstream modules.
- `POST /api/v1/foils/parity`: Execute an on-demand six-mode batch-invariance parity audit.

## Phase-2 Roadmap

Planned follow-on extensions documented in `docs/DESIGN.md` and `docs/SPEC.md`:

- Multi-venue regatta prior warm-starting for seasonal carbon-wing catalogs.
- Mast-length and fuselage-chord coupled interaction terms in the exact rational scorer.
- Read-replica snapshot export for multi-station race-committee scoring desks.

## Optional Container Deployment

To build and run the HTTP API on host port `18587` (container port `8000`):

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18587/healthz
docker compose down
```
