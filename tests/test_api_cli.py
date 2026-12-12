"""Tests for HTTP dispatcher, ephemeral-port HTTP smoke, and CLI subcommands."""

from __future__ import annotations

from dataclasses import asdict
import io
import json
import threading
import unittest
from unittest.mock import patch
from urllib.request import urlopen

from hydrofoil_wing_rank.cli import main as cli_main
from hydrofoil_wing_rank.http_api import HydrofoilApiDispatcher, create_http_server
from hydrofoil_wing_rank.pipeline import HydrofoilRankPipeline
from hydrofoil_wing_rank.wing_parity_probe import build_synthetic_regatta_candidates


class TestApiAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = HydrofoilRankPipeline(db_path=":memory:")
        self.dispatcher = HydrofoilApiDispatcher(self.pipeline)

    def tearDown(self) -> None:
        self.pipeline.close()

    def _sample_payload(self, batch_key: str = "api-b1", expected_epoch: int = 0) -> bytes:
        cands = build_synthetic_regatta_candidates(count=12, seed=321, batch_key=batch_key)
        return json.dumps(
            {
                "batch_key": batch_key,
                "expected_epoch": expected_epoch,
                "top_k": 4,
                "candidates": [asdict(c) for c in cands],
            }
        ).encode("utf-8")

    def test_direct_healthz_and_routes_dispatch(self) -> None:
        code_h, body_h = self.dispatcher.dispatch("GET", "/healthz")
        self.assertEqual(code_h, 200)
        self.assertEqual(body_h["status"], "ok")
        self.assertEqual(body_h["active_epoch"], 0)

        code_r, body_r = self.dispatcher.dispatch("GET", "/routes")
        self.assertEqual(code_r, 200)
        paths = {r["path"] for r in body_r["routes"]}
        self.assertIn("/api/v1/foils/rank-batch", paths)
        self.assertIn("/api/v1/foils/rollback", paths)

    def test_rank_batch_idempotent_replay_and_conflict_status(self) -> None:
        body = self._sample_payload("b-http-1", expected_epoch=0)
        c1, r1 = self.dispatcher.dispatch("POST", "/api/v1/foils/rank-batch", body)
        self.assertEqual(c1, 200)
        self.assertEqual(r1["status"], "committed")
        self.assertEqual(r1["version_epoch"], 1)
        self.assertEqual(len(r1["top_k"]), 4)

        c2, r2 = self.dispatcher.dispatch("POST", "/api/v1/foils/rank-batch", body)
        self.assertEqual(c2, 200)
        self.assertEqual(r2["status"], "idempotent_replay")

        mutated = json.loads(body.decode("utf-8"))
        mutated["candidates"][0]["lift_drag_ratio"] = 29.9
        c3, r3 = self.dispatcher.dispatch(
            "POST",
            "/api/v1/foils/rank-batch",
            json.dumps(mutated).encode("utf-8"),
        )
        self.assertEqual(c3, 409)
        self.assertEqual(r3["status"], "conflict")

    def test_ledger_and_rollback_endpoints_fence_all_modules(self) -> None:
        self.dispatcher.dispatch(
            "POST", "/api/v1/foils/rank-batch", self._sample_payload("b-rb-1", 0)
        )
        code_l, snap = self.dispatcher.dispatch("GET", "/api/v1/foils/ledger")
        self.assertEqual(code_l, 200)
        self.assertEqual(snap["active_epoch"], 1)

        code_rb, rb = self.dispatcher.dispatch(
            "POST",
            "/api/v1/foils/rollback",
            json.dumps({"target_epoch": 0}).encode("utf-8"),
        )
        self.assertEqual(code_rb, 200)
        self.assertEqual(rb["new_active_epoch"], 2)

        _, snap_after = self.dispatcher.dispatch("GET", "/api/v1/foils/ledger")
        self.assertEqual(
            snap_after["module_epochs"],
            {"normalizer": 2, "scorer": 2, "accumulator": 2, "cavitation_gate": 2},
        )

    def test_parity_audit_endpoint(self) -> None:
        code, body = self.dispatcher.dispatch(
            "POST",
            "/api/v1/foils/parity",
            json.dumps({"count": 12, "top_k": 4}).encode("utf-8"),
        )
        self.assertEqual(code, 200)
        self.assertTrue(body["all_matched"])
        self.assertEqual(len(body["modes"]), 6)

    def test_ephemeral_port_http_server_smoke(self) -> None:
        server = create_http_server("127.0.0.1", 0, self.pipeline)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)

    def test_cli_demo_and_bench_commands(self) -> None:
        buf_demo = io.StringIO()
        with patch("sys.stdout", buf_demo):
            rc_demo = cli_main(["demo", "--count", "12", "--top-k", "4"])
        self.assertEqual(rc_demo, 0)
        parsed_demo = json.loads(buf_demo.getvalue())
        self.assertTrue(parsed_demo["six_mode_parity_ok"])

        buf_bench = io.StringIO()
        with patch("sys.stdout", buf_bench):
            rc_bench = cli_main(["bench", "--items", "96", "--batches", "6"])
        self.assertEqual(rc_bench, 0)
        parsed_bench = json.loads(buf_bench.getvalue())
        self.assertTrue(parsed_bench["metrics"]["memory_linear_ok"])

    def test_cli_fault_replay_command(self) -> None:
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            rc = cli_main(["fault-replay"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["result"]["all_passed"])


if __name__ == "__main__":
    unittest.main()
