"""Command-line interface for hydrofoil carbon-wing ranking and verification."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Sequence

from hydrofoil_wing_rank.http_api import create_http_server
from hydrofoil_wing_rank.pipeline import HydrofoilRankPipeline
from hydrofoil_wing_rank.wing_parity_probe import (
    WingParityProbeService,
    build_synthetic_regatta_candidates,
)


def _emit_json(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hydrofoil-wing-rank",
        description="Hydrofoil carbon-wing micro-batch ranking and AoA alignment CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run a deterministic regatta ranking demo")
    demo_p.add_argument("--db-path", default=":memory:", help="SQLite ledger path")
    demo_p.add_argument("--count", type=int, default=18, help="Synthetic candidates count")
    demo_p.add_argument("--top-k", type=int, default=5, help="Top-K wings to emit")

    bench_p = sub.add_parser("bench", help="Run throughput and tracemalloc memory benchmark")
    bench_p.add_argument("--items", type=int, default=400, help="Total candidate items")
    bench_p.add_argument("--batches", type=int, default=8, help="Number of micro-batches")

    fault_p = sub.add_parser(
        "fault-replay",
        help="Run six-mode parity, rollback fence, retraction, and quarantine audit",
    )
    fault_p.add_argument("--db-path", default=":memory:", help="SQLite ledger path")

    serve_p = sub.add_parser("serve", help="Start the stdlib HTTP ranking API server")
    serve_p.add_argument("--host", default="127.0.0.1", help="Bind host address")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port")
    serve_p.add_argument("--db-path", default=":memory:", help="SQLite ledger path")
    return parser


def run_demo(db_path: str = ":memory:", count: int = 18, top_k: int = 5) -> dict[str, Any]:
    """Execute a two-batch hydrofoil ranking demonstration and parity verification."""
    pipeline = HydrofoilRankPipeline(db_path=db_path)
    probe = WingParityProbeService()
    try:
        batch_1 = build_synthetic_regatta_candidates(
            count=max(6, int(count)),
            seed=1518,
            query_id="regatta-heat-1",
            batch_key="heat-1-batch",
        )
        res_1 = pipeline.ingest_and_rank_batch(
            batch_key="heat-1-batch",
            raw_candidates=batch_1,
            expected_epoch=0,
            top_k=max(1, int(top_k)),
        )
        parity = probe.verify_six_mode_parity(batch_1, top_k=max(1, int(top_k)))
        return {
            "command": "demo",
            "batch_result": res_1.to_dict(),
            "six_mode_parity_ok": parity.all_matched,
            "reference_digest": parity.reference_digest,
            "ledger": pipeline.ledger_snapshot(),
        }
    finally:
        pipeline.close()


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and dispatch to the requested subcommand."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "demo":
        payload = run_demo(db_path=args.db_path, count=args.count, top_k=args.top_k)
        _emit_json(payload)
        return 0 if payload["six_mode_parity_ok"] else 1

    if args.command == "bench":
        probe = WingParityProbeService()
        metrics = probe.run_benchmark(items=args.items, batches=args.batches)
        _emit_json({"command": "bench", "metrics": metrics.to_dict()})
        return 0 if metrics.memory_linear_ok else 1

    if args.command == "fault-replay":
        probe = WingParityProbeService()
        result = probe.run_fault_replay(db_path=args.db_path)
        _emit_json({"command": "fault-replay", "result": result.to_dict()})
        return 0 if result.all_passed else 1

    if args.command == "serve":
        pipeline = HydrofoilRankPipeline(db_path=args.db_path)
        server = create_http_server(args.host, args.port, pipeline)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            pipeline.close()
        return 0

    return 2
