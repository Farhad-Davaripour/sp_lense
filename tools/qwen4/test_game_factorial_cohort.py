"""Mock-only twelve-cell cohort gates; no model or Game worker is started."""
from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import game_factorial_cohort as cohort
import game_factorial_protocol as factorial
import game_factorial_isolation


class CohortTests(unittest.TestCase):
    def test_idle_check_records_telemetry_without_free_memory_gate(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / ".local/qwen4-35b-a3b"
            root.mkdir(parents=True)
            case = factorial.order()[0]
            with patch.object(cohort.game_case, "LOCAL_ROOT", root):
                result = cohort.idle_after_exit(case, root / "game",
                    preflight=lambda: {"free_percent": 0,
                                       "swap_used_mb": 100000})
            self.assertEqual(result["status"], "ready")
            receipt = json.loads(Path(result["receipt_path"]).read_bytes())
            self.assertEqual(receipt["free_percent_observed"], 0)
            self.assertEqual(receipt["swap_used_mb_observed"], 100000)

    def fake_cohort(self, *, stopped_ordinal: int, idle_status="ready",
                    verified_exit=True, stopped_status="child_exited",
                    gate_error_ordinal=None, reported_failure=False):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            private = root / ".local/qwen4-35b-a3b"
            private.mkdir(parents=True)
            raw_root = root / ".local/qwen4-35b-a3b/game/qwen4_replica_identity_factorial_v1"
            batch = root / "bindings"
            (batch / "_meta").mkdir(parents=True)
            seed_file = root / "seed.json"
            seed_file.write_text("{}")
            (batch / "_meta/MANIFEST.json").write_text(json.dumps({
                "seed_freshness_receipt_path": str(seed_file),
                "windows_r4_seed_receipt_sha256": "w" * 64}))
            parity = root / "parity.json"
            isolation = root / "isolation.json"
            parity.write_text("{}")
            isolation.write_text("{}")
            cases = factorial.order()
            paths = {row["case_id"]: root / row["filename"] for row in cases}
            for path in paths.values():
                path.write_text("{}")
            by_path = {path: row for row, path in
                       ((row, paths[row["case_id"]]) for row in cases)}
            calls, idle_checks = [], []
            def launch(path, **kwargs):
                row = by_path[path]
                calls.append(row["ordinal"])
                if row["ordinal"] == stopped_ordinal:
                    if reported_failure:
                        case_dir = (raw_root / str(row["seed"]) /
                                    row["condition"] / row["arm"])
                        case_dir.mkdir(parents=True)
                        (case_dir / "FAILURE.json").write_text(json.dumps({
                            "schema": cohort.game_factorial_case.CASE_SCHEMA,
                            "profile_id": factorial.PROFILE_ID,
                            "case_id": row["case_id"],
                            "error_type": "InferenceGateError"}))
                    return {"status": stopped_status,
                            "exit_code": -15 if stopped_status ==
                                "parent_wall_timeout" else -9,
                            "watchdog_signal_status": "terminated_verified_child"
                                if stopped_status == "parent_wall_timeout" else None,
                            "watchdog_stop_reason": "case_wall_limit_5400_seconds"
                                if stopped_status == "parent_wall_timeout" else None,
                            "watchdog_receipt_sha256": "a" * 64,
                            "watchdog_receipt_path": str(root / "watchdog.json")}
                case_dir = (raw_root / str(row["seed"]) / row["condition"] / row["arm"])
                case_dir.mkdir(parents=True)
                (case_dir / "EVENTS.jsonl").write_bytes(b"{}\n")
                (case_dir / "MANIFEST.json").write_text(json.dumps({
                    "schema": cohort.game_factorial_case.CASE_SCHEMA,
                    "case_id": row["case_id"],
                    "protocol_sha256": factorial.PROTOCOL_SHA256,
                    "system_instruction_sha256":
                        factorial.SYSTEM_SHA256[row["condition"]]}))
                (case_dir / "CLOSEOUT.json").write_text(json.dumps({
                    "schema": cohort.game_factorial_case.CASE_SCHEMA,
                    "status": "closed", "profile_id": factorial.PROFILE_ID,
                    "condition": row["condition"],
                    "case_id": row["case_id"],
                    "event_sha256": cohort.game_case.sha(b"{}\n")}))
                return {"status": "child_exited", "exit_code": 0}
            def idle(case, output_root):
                idle_checks.append(case["ordinal"])
                return {"status": idle_status, "receipt_sha256": "b" * 64}
            def gate(path, case):
                if case["ordinal"] == gate_error_ordinal:
                    raise ValueError("source_or_lease_drift")
            def seed_recheck(path, *, recheck, **kwargs):
                self.assertTrue(recheck)
                self.assertFalse(raw_root.exists(),
                    "Freshness recheck must precede new cohort raw evidence")
                self.assertEqual(kwargs["current_batch"], batch)
                return {"status": cohort.freshness.STATUS}
            with patch.object(cohort.game_case, "ROOT", root), \
                 patch.object(cohort.game_case, "LOCAL_ROOT", private), \
                 patch.object(cohort.game_case, "imported_source_hashes", return_value={}), \
                 patch.object(cohort.game_source_parity, "verify_saved_receipt",
                              return_value={"copied_snapshot_sha256": "c" * 64}), \
                 patch.object(cohort, "validate_bindings", return_value=paths), \
                 patch.object(game_factorial_isolation, "verify_saved_receipt",
                              return_value={"adapter_sha256": "d" * 64}), \
                 patch.object(cohort.freshness, "verify_mini_receipt",
                              side_effect=seed_recheck), \
                 patch.object(cohort.owner, "claim", return_value=nullcontext()):
                result = cohort.execute(batch, parity, isolation, launch=launch,
                    preflight=lambda: {"free_percent": 0, "swap_used_mb": 100000},
                    gate=gate,
                    idle=idle,
                    verify_exit=lambda *a, **k: verified_exit)
            event_rows = [json.loads(line) for line in
                          (raw_root / "COHORT_EVENTS.jsonl").read_text().splitlines()]
            return result, calls, idle_checks, event_rows

    def test_verified_os_exits_early_middle_and_late_continue_distinct_cells(self):
        for ordinal in (1, 6, 12):
            with self.subTest(ordinal=ordinal):
                result, calls, idle_checks, rows = self.fake_cohort(
                    stopped_ordinal=ordinal)
                self.assertEqual(result["status"], "twelve_cells_attempted")
                self.assertEqual(result["attempted_cells"], 12)
                self.assertEqual(result["worker_exited_zero"], 11)
                self.assertEqual(result["nonzero_worker_exits"], 1)
                self.assertEqual(result["verified_parent_stops"], 0)
                self.assertEqual(calls, list(range(1, 13)))
                self.assertEqual(idle_checks, [] if ordinal == 12 else [ordinal])
                self.assertEqual(len(rows), 12)
                self.assertEqual(rows[ordinal-1]["status"], "child_exited")
                self.assertEqual(rows[ordinal-1]["exit_code"], -9)
                self.assertEqual(rows[ordinal-1]["case_id"],
                                 factorial.order()[ordinal-1]["case_id"])

    def test_idle_failure_or_unverified_child_stops_without_retry(self):
        result, calls, _, rows = self.fake_cohort(stopped_ordinal=1,
                                                   idle_status="fatal_idle_error")
        self.assertEqual(result["attempted_cells"], 1)
        self.assertEqual(result["unattempted_cells"], 11)
        self.assertEqual(calls, [1])

    def test_worker_reported_protocol_failure_stops_before_next_cell(self):
        result, calls, idle_checks, rows = self.fake_cohort(
            stopped_ordinal=1, reported_failure=True)
        self.assertEqual(result["status"], "stopped_after_incomplete_gate")
        self.assertEqual(result["attempted_cells"], 1)
        self.assertEqual(result["nonzero_worker_exits"], 0)
        self.assertEqual(idle_checks, [])
        self.assertEqual(rows[0]["cohort_gate_status"],
                         "worker_reported_python_failure")
        self.assertEqual(calls, [1])
        result, calls, idle_checks, rows = self.fake_cohort(stopped_ordinal=1,
                                                            verified_exit=False)
        self.assertEqual(result["attempted_cells"], 1)
        self.assertEqual(result["verified_parent_stops"], 0)
        self.assertEqual(idle_checks, [])
        self.assertEqual(calls, [1])

    def test_verified_wall_timeout_also_continues_fixed_next_cell(self):
        result, calls, idle_checks, rows = self.fake_cohort(
            stopped_ordinal=6, stopped_status="parent_wall_timeout")
        self.assertEqual(result["status"], "twelve_cells_attempted")
        self.assertEqual(result["verified_parent_stops"], 1)
        self.assertEqual(idle_checks, [6])
        self.assertEqual(calls, list(range(1, 13)))
        self.assertEqual(rows[5]["status"], "parent_wall_timeout")

    def test_mid_cohort_source_or_lease_gate_stops_before_new_model_call(self):
        result, calls, idle_checks, rows = self.fake_cohort(
            stopped_ordinal=99, gate_error_ordinal=6)
        self.assertEqual(result["status"], "stopped_after_incomplete_gate")
        self.assertEqual(result["attempted_cells"], 5)
        self.assertEqual(result["unattempted_cells"], 7)
        self.assertEqual(result["stopped_before_case_id"],
                         factorial.order()[5]["case_id"])
        self.assertEqual(calls, [1, 2, 3, 4, 5])

    def test_fresh_order_is_complete_and_counterbalanced_as_frozen(self):
        cases = factorial.order()
        self.assertEqual(len(cases), 12)
        self.assertEqual(len({row["case_id"] for row in cases}), 12)
        for seed in factorial.SEEDS:
            cells = {(row["arm"], row["condition"])
                     for row in cases if row["seed"] == seed}
            self.assertEqual(cells, {(arm, condition)
                for arm in factorial.ARMS for condition in factorial.CONDITIONS})

    def test_source_parity_fails_before_bindings_or_model(self):
        with patch.object(cohort.game_case, "imported_source_hashes", return_value={}), \
             patch.object(cohort.game_source_parity, "verify_saved_receipt",
                          side_effect=ValueError("source parity failed")), \
             patch.object(cohort, "validate_bindings") as bindings, \
             patch.object(cohort.owner, "claim", return_value=nullcontext()):
            with self.assertRaisesRegex(ValueError, "source parity failed"):
                cohort.execute(Path("bindings"), Path("parity.json"),
                    Path("isolation.json"),
                    launch=lambda *a, **k: self.fail("Model case launched"))
            bindings.assert_not_called()

    def test_binding_batch_profile_and_leases_are_required(self):
        with tempfile.TemporaryDirectory(dir=cohort.qualify.STUDY_LOCAL) as folder:
            batch = Path(folder)
            (batch / "_leases").mkdir()
            (batch / "_meta").mkdir()
            with self.assertRaisesRegex(ValueError, "unexpected files"):
                cohort.validate_bindings(batch, factorial.order())


if __name__ == "__main__":
    unittest.main()
