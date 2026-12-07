"""Mock-only twelve-cell cohort gates; no model or Game worker is started."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import game_factorial_cohort as cohort
import game_factorial_protocol as factorial
import game_factorial_isolation


class CohortTests(unittest.TestCase):
    def test_bounded_recovery_requires_full_ready_preflight(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / ".local/qwen4-35b-a3b"
            root.mkdir(parents=True)
            case = factorial.order()[0]
            now = [0.0]
            checks = [0]
            def preflight():
                checks[0] += 1
                if checks[0] == 1:
                    raise RuntimeError("Mac free memory is below the 80% Game launch threshold")
                return {"free_percent": 90, "swap_used_mb": 0}
            with patch.object(cohort.game_case, "LOCAL_ROOT", root):
                result = cohort.wait_for_recovery(case, root / "game", preflight=preflight,
                    clock=lambda: now[0], sleep=lambda seconds: now.__setitem__(0, now[0]+seconds))
            self.assertEqual(result["status"], "ready")
            self.assertEqual(result["wait_seconds"], 10)
            self.assertEqual(result["probe_count"], 2)
            self.assertTrue(Path(result["samples_path"]).is_file())

    def fake_cohort(self, *, stopped_ordinal: int, recovery_status="ready",
                    verified_stop=True, stopped_status="parent_memory_stop",
                    gate_error_ordinal=None):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            private = root / ".local/qwen4-35b-a3b"
            private.mkdir(parents=True)
            raw_root = root / ".local/qwen4-35b-a3b/game/qwen4_replica_identity_factorial_v1"
            batch = root / "bindings"
            (batch / "_meta").mkdir(parents=True)
            (batch / "_meta/MANIFEST.json").write_text("{}")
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
            calls, recoveries = [], []
            def launch(path, **kwargs):
                row = by_path[path]
                calls.append(row["ordinal"])
                if row["ordinal"] == stopped_ordinal:
                    return {"status": stopped_status, "exit_code": -15,
                            "watchdog_signal_status": "terminated_verified_child",
                            "watchdog_stop_reason": "hard_free_below_25_percent",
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
            def recover(case, output_root):
                recoveries.append(case["ordinal"])
                return {"status": recovery_status, "wait_seconds": 10,
                        "probe_count": 2, "samples_sha256": "b" * 64}
            def gate(path, case):
                if case["ordinal"] == gate_error_ordinal:
                    raise ValueError("source_or_lease_drift")
            with patch.object(cohort.game_case, "ROOT", root), \
                 patch.object(cohort.game_case, "LOCAL_ROOT", private), \
                 patch.object(cohort.game_case, "imported_source_hashes", return_value={}), \
                 patch.object(cohort.game_source_parity, "verify_saved_receipt",
                              return_value={"copied_snapshot_sha256": "c" * 64}), \
                 patch.object(cohort, "validate_bindings", return_value=paths), \
                 patch.object(game_factorial_isolation, "verify_saved_receipt",
                              return_value={"adapter_sha256": "d" * 64}):
                result = cohort.execute(batch, parity, isolation, launch=launch,
                    preflight=lambda: {"free_percent": 90, "swap_used_mb": 0},
                    gate=gate,
                    recover=recover,
                    verify_stop=lambda *a, **k: verified_stop)
            event_rows = [json.loads(line) for line in
                          (raw_root / "COHORT_EVENTS.jsonl").read_text().splitlines()]
            return result, calls, recoveries, event_rows

    def test_verified_stops_early_middle_and_late_continue_distinct_cells(self):
        for ordinal in (1, 6, 12):
            with self.subTest(ordinal=ordinal):
                result, calls, recoveries, rows = self.fake_cohort(
                    stopped_ordinal=ordinal)
                self.assertEqual(result["status"], "twelve_cells_attempted")
                self.assertEqual(result["attempted_cells"], 12)
                self.assertEqual(result["worker_exited_zero"], 11)
                self.assertEqual(result["verified_parent_stops"], 1)
                self.assertEqual(calls, list(range(1, 13)))
                self.assertEqual(recoveries, [] if ordinal == 12 else [ordinal])
                self.assertEqual(len(rows), 12)
                self.assertEqual(rows[ordinal-1]["status"], "parent_memory_stop")
                self.assertEqual(rows[ordinal-1]["case_id"],
                                 factorial.order()[ordinal-1]["case_id"])

    def test_recovery_timeout_or_unverified_child_stops_without_retry(self):
        result, calls, _, rows = self.fake_cohort(stopped_ordinal=1,
                                                   recovery_status="recovery_timeout")
        self.assertEqual(result["attempted_cells"], 1)
        self.assertEqual(result["unattempted_cells"], 11)
        self.assertEqual(calls, [1])
        result, calls, recoveries, rows = self.fake_cohort(stopped_ordinal=1,
                                                            verified_stop=False)
        self.assertEqual(result["attempted_cells"], 1)
        self.assertEqual(result["verified_parent_stops"], 0)
        self.assertEqual(recoveries, [])
        self.assertEqual(calls, [1])

    def test_verified_wall_timeout_also_continues_fixed_next_cell(self):
        result, calls, recoveries, rows = self.fake_cohort(
            stopped_ordinal=6, stopped_status="parent_wall_timeout")
        self.assertEqual(result["status"], "twelve_cells_attempted")
        self.assertEqual(result["verified_parent_stops"], 1)
        self.assertEqual(recoveries, [6])
        self.assertEqual(calls, list(range(1, 13)))
        self.assertEqual(rows[5]["status"], "parent_wall_timeout")

    def test_mid_cohort_source_or_lease_gate_stops_before_new_model_call(self):
        result, calls, recoveries, rows = self.fake_cohort(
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
             patch.object(cohort, "validate_bindings") as bindings:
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
