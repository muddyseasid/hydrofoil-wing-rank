"""Tests for candidate-level stall containment, rollback reconciliation, and evidence audit."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path

from hydrofoil_wing_rank.cavitation_gate import CavitationGateService
from hydrofoil_wing_rank.cli import main as cli_main
from hydrofoil_wing_rank.foil_cand_intake import FoilCandidateIntakeService
from hydrofoil_wing_rank.pipeline import HydrofoilRankPipeline
from hydrofoil_wing_rank.wing_parity_probe import (
    WingParityProbeService,
    build_stall_sea_scenario,
    constant_shim_profile,
    wind_large_offset_profile,
)


def _run_pipeline(candidates, batch_key: str, top_k: int = 5):
    pipeline = HydrofoilRankPipeline(db_path=":memory:")
    try:
        result = pipeline.ingest_and_rank_batch(
            batch_key=batch_key,
            raw_candidates=list(candidates),
            expected_epoch=0,
            top_k=top_k,
        )
        return pipeline, result
    except Exception:
        pipeline.close()
        raise


class TestCandidateStallScreen(unittest.TestCase):
    def setUp(self) -> None:
        self.intake = FoilCandidateIntakeService()
        self.gate = CavitationGateService(version_epoch=0)

    def test_scenario_stalls_are_flagged_individually_with_routing_metadata(self) -> None:
        healthy, stalls, meta = build_stall_sea_scenario(count=36, stall_count=3)
        accepted = self.intake.ingest([*healthy, *stalls]).accepted
        flagged = self.gate.screen_candidates(accepted, version_epoch=0)
        self.assertEqual(set(r.foil_sku for r in flagged), set(meta["stall_skus"]))
        for record in flagged:
            self.assertIn("cavitation_stall", record.reason)
            self.assertGreaterEqual(record.cavitation_risk, 0.78)
            # Every seeded stall shares its routing shard with healthy siblings.
            siblings = meta["stall_shard_siblings"][record.foil_sku]
            self.assertGreaterEqual(len(siblings), 1)
            self.assertNotIn(record.foil_sku, siblings)

    def test_clean_fleet_and_constant_shim_condition_are_not_flagged(self) -> None:
        healthy, _stalls, _meta = build_stall_sea_scenario(count=30, stall_count=2)
        for fleet in (healthy, constant_shim_profile(healthy, 2.5)):
            accepted = self.intake.ingest(fleet).accepted
            self.assertEqual(self.gate.screen_candidates(accepted, 0), ())

    def test_large_wind_offset_does_not_trigger_candidate_screen(self) -> None:
        healthy, _stalls, _meta = build_stall_sea_scenario(count=30, stall_count=1)
        shifted = wind_large_offset_profile(healthy, offset_knots=30.0)
        accepted = self.intake.ingest(shifted).accepted
        self.assertEqual(self.gate.screen_candidates(accepted, 0), ())

    def test_low_cavitation_extreme_measurement_is_caught_by_robust_rule(self) -> None:
        healthy, _stalls, _meta = build_stall_sea_scenario(count=24, stall_count=1)
        evil = replace(
            healthy[0],
            foil_sku="CF-BADNUM-ONLY",
            query_seq=88888,
            lift_drag_ratio=1.0e9,
            chord_camber_pct=1.0e6,
            takeoff_knots=1e-6,
            cavitation_risk=0.12,
            label_relevance=0.99,
        )
        accepted = self.intake.ingest([*healthy, evil]).accepted
        flagged = self.gate.screen_candidates(accepted, 0)
        self.assertEqual(len(flagged), 1)
        self.assertEqual(flagged[0].foil_sku, "CF-BADNUM-ONLY")
        self.assertIn("extreme_measurement_outlier", flagged[0].reason)

    def test_version_fence_rejects_stale_screen_epoch(self) -> None:
        healthy, _stalls, _meta = build_stall_sea_scenario(count=12, stall_count=1)
        accepted = self.intake.ingest(healthy).accepted
        with self.assertRaises(ValueError):
            self.gate.screen_candidates(accepted, version_epoch=1)


class TestPipelineStallContainment(unittest.TestCase):
    def test_contaminated_batch_is_bit_identical_to_clean_reference(self) -> None:
        healthy, stalls, meta = build_stall_sea_scenario(count=36, stall_count=3)

        ref_p, ref = _run_pipeline(healthy, "ref-clean", top_k=5)
        bad_p, bad = _run_pipeline([*healthy, *stalls], "contaminated", top_k=5)
        try:
            self.assertEqual(bad.status, "committed")
            self.assertEqual(bad.ranking_digest, ref.ranking_digest)
            self.assertEqual(
                [e["score_exact_str"] for e in bad.top_k],
                [e["score_exact_str"] for e in ref.top_k],
            )
            self.assertEqual(bad.updated_weights, ref.updated_weights)
            flagged_skus = {f["foil_sku"] for f in bad.gate_decision["stalled_foils"]}
            self.assertEqual(flagged_skus, set(meta["stall_skus"]))
            # Surgical per-foil removal must not quarantine whole shards.
            self.assertEqual(bad.gate_decision["quarantined_shards"], [])
            self.assertEqual(
                bad.gate_decision["candidate_quorum"]["eligible_candidates"], len(healthy)
            )
            top_skus = {e["foil_sku"] for e in bad.top_k}
            self.assertFalse(top_skus & set(meta["stall_skus"]))
            self.assertIn("stalled_foils_excluded:3", bad.warnings)
            self.assertEqual(ref.warnings, ())
        finally:
            ref_p.close()
            bad_p.close()

    def test_quorum_shortage_warns_but_does_not_halt_selection(self) -> None:
        from hydrofoil_wing_rank.pipeline import load_default_config

        cfg = load_default_config()
        cfg["cavitation_gate"]["min_healthy_candidates"] = 100
        healthy, stalls, _meta = build_stall_sea_scenario(count=12, stall_count=1)
        pipeline = HydrofoilRankPipeline(db_path=":memory:", config=cfg)
        try:
            result = pipeline.ingest_and_rank_batch(
                "quorum-batch", [*healthy, *stalls], expected_epoch=0, top_k=5
            )
            self.assertEqual(result.status, "committed")
            self.assertFalse(result.gate_decision["candidate_quorum"]["quorum_satisfied"])
            self.assertTrue(
                any(w.startswith("insufficient_healthy_candidates") for w in result.warnings)
            )
            self.assertTrue(
                any(w.startswith("stalled_foils_excluded") for w in result.warnings)
            )
            # Healthy wings are still ranked and offered through the existing port.
            self.assertEqual(len(result.top_k), 5)
        finally:
            pipeline.close()

    def test_wind_offset_and_constant_shim_conditions_remain_equivalent(self) -> None:
        healthy, stalls, _meta = build_stall_sea_scenario(count=30, stall_count=2)

        wind_clean = wind_large_offset_profile(healthy)
        wind_stall = wind_large_offset_profile([*healthy, *stalls])
        wp_ref, wr = _run_pipeline(wind_clean, "wind-ref")
        wp_bad, wb = _run_pipeline(wind_stall, "wind-bad")
        try:
            self.assertEqual(wb.ranking_digest, wr.ranking_digest)
            self.assertEqual(wb.updated_weights, wr.updated_weights)
            # Wind is a context channel: a large constant offset is invariant.
            nominal_p, nominal = _run_pipeline(healthy, "nominal-ref")
            try:
                self.assertEqual(wr.ranking_digest, nominal.ranking_digest)
                self.assertEqual(wr.updated_weights, nominal.updated_weights)
            finally:
                nominal_p.close()
        finally:
            wp_ref.close()
            wp_bad.close()

        shim_clean = constant_shim_profile(healthy, 2.5)
        shim_stall = constant_shim_profile([*healthy, *stalls], 2.5)
        sp_ref, sr = _run_pipeline(shim_clean, "shim-ref")
        sp_bad, sb = _run_pipeline(shim_stall, "shim-bad")
        try:
            self.assertEqual(sb.ranking_digest, sr.ranking_digest)
            self.assertEqual(sb.updated_weights, sr.updated_weights)
            self.assertEqual(sb.gate_decision["quarantined_shards"], [])
        finally:
            sp_ref.close()
            sp_bad.close()

    def test_rollback_then_reconcile_reproduces_clean_reference(self) -> None:
        healthy, stalls, _meta = build_stall_sea_scenario(count=24, stall_count=2)
        ref_p, ref = _run_pipeline(healthy, "recon-ref")
        ref_p.close()

        pipeline = HydrofoilRankPipeline(db_path=":memory:")
        try:
            contaminated = pipeline.ingest_and_rank_batch(
                "recon-stall", [*healthy, *stalls], expected_epoch=0, top_k=5
            )
            self.assertEqual(contaminated.ranking_digest, ref.ranking_digest)
            outcome = pipeline.rollback_to_epoch(0)
            self.assertEqual(
                outcome.restored_weights,
                (0.42, 0.18, 0.22, 0.12, 0.35),
            )
            reconciled = pipeline.ingest_and_rank_batch(
                "recon-clean-replay",
                list(healthy),
                expected_epoch=pipeline.active_epoch,
                top_k=5,
            )
            self.assertEqual(reconciled.status, "committed")
            self.assertEqual(reconciled.ranking_digest, ref.ranking_digest)
            self.assertEqual(reconciled.updated_weights, ref.updated_weights)
            snapshot = pipeline.ledger_snapshot()
            self.assertEqual(
                snapshot["module_epochs"],
                {
                    "normalizer": snapshot["active_epoch"],
                    "scorer": snapshot["active_epoch"],
                    "accumulator": snapshot["active_epoch"],
                    "cavitation_gate": snapshot["active_epoch"],
                },
            )
            rolled_back = {c["batch_key"]: c["status"] for c in snapshot["commits"]}
            self.assertEqual(rolled_back["recon-stall"], "rolled_back")
        finally:
            pipeline.close()


class TestStallReconcileAudit(unittest.TestCase):
    def test_audit_report_passes_all_clauses_at_small_scale(self) -> None:
        report = WingParityProbeService().run_stall_reconcile_audit(
            count=24,
            stall_count=2,
            top_k=4,
            perf_items=96,
            max_pipeline_ms=5000.0,
            max_peak_memory_kib=98304.0,
        )
        self.assertTrue(report.all_passed, msg=json.dumps(report.to_dict(), ensure_ascii=False)[:2000])
        self.assertEqual(len(report.profiles), 4)
        for profile in report.profiles:
            self.assertTrue(profile.passed, msg=profile.error)
            self.assertTrue(profile.containment_equivalent)
            self.assertTrue(profile.reconciliation_equivalent)
            self.assertTrue(profile.six_mode_parity_ok)
        self.assertTrue(report.rollback_audit_ok)
        self.assertTrue(report.performance.passed)
        self.assertTrue(all(report.clause_verdicts.values()))
        # Report must be JSON-serializable for the evidence artifact.
        encoded = json.dumps(report.to_dict(), ensure_ascii=False)
        self.assertIn("stall-reconcile-audit/v1", encoded)

    def test_thousand_wing_performance_gate_and_equivalence(self) -> None:
        perf = WingParityProbeService()._run_performance_adjudication(
            items=1000,
            stall_count=3,
            config=None,
            max_pipeline_ms=5000.0,
            max_peak_memory_kib=98304.0,
        )
        self.assertEqual(perf.items, 1000)
        self.assertTrue(perf.time_gate_passed, perf.pipeline_elapsed_ms)
        self.assertTrue(perf.memory_gate_passed, perf.peak_memory_kib)
        self.assertTrue(perf.containment_equivalent)
        self.assertLess(perf.pipeline_elapsed_ms, 5000.0)
        self.assertLess(perf.peak_memory_kib, 98304.0)

    def test_cli_stall_audit_writes_evidence_and_returns_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "evidence" / "stall_audit.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    [
                        "stall-audit",
                        "--count",
                        "20",
                        "--stalls",
                        "2",
                        "--top-k",
                        "4",
                        "--items",
                        "96",
                        "--output",
                        str(output),
                    ]
                )
            self.assertEqual(rc, 0, msg=buf.getvalue()[:2000])
            self.assertTrue(output.is_file())
            payload = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(payload["command"], "stall-audit")
            self.assertTrue(payload["audit"]["all_passed"])
            stdout_payload = json.loads(buf.getvalue())
            self.assertTrue(stdout_payload["audit"]["all_passed"])


if __name__ == "__main__":
    unittest.main()
