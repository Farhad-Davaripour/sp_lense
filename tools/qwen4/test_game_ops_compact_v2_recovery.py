"""Model-free regression checks for the historical-only lease recovery."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import game_ops_compact_v2_eval as frozen_eval
import game_ops_compact_v2_recovery as recovery
import qualify


def instant(minutes: int) -> str:
    return (datetime(2025, 1, 1, tzinfo=timezone.utc) +
            timedelta(minutes=minutes)).isoformat()


def valid_case() -> tuple[dict, dict, dict, dict]:
    lease = {"issued_utc": instant(0), "expires_utc": instant(120)}
    guard = {"started_utc": instant(5), "finished_utc": instant(40)}
    manifest = {"started_utc": instant(6)}
    closeout = {"finished_utc": instant(39)}
    return lease, guard, manifest, closeout


class RecoveryTests(unittest.TestCase):
    def test_completed_case_within_expired_lease_passes(self):
        lease, guard, manifest, closeout = valid_case()
        proof = recovery.case_time(lease, guard, manifest, closeout)
        self.assertEqual(proof["lease_expires_utc"], instant(120))

    def test_case_start_or_finish_outside_lease_fails(self):
        lease, guard, manifest, closeout = valid_case()
        guard["started_utc"] = instant(121)
        with self.assertRaisesRegex(ValueError, "not entirely inside"):
            recovery.case_time(lease, guard, manifest, closeout)
        lease, guard, manifest, closeout = valid_case()
        guard["finished_utc"] = instant(121)
        with self.assertRaisesRegex(ValueError, "not entirely inside"):
            recovery.case_time(lease, guard, manifest, closeout)

    def test_guard_verified_incomplete_may_lack_case_files(self):
        lease, guard, _, _ = valid_case()
        proof = recovery.case_time(lease, guard, None, None)
        self.assertEqual(proof["case_started_utc"], instant(5))
        self.assertEqual(proof["case_finished_utc"], instant(40))

    def test_only_receipt_bound_lease_uses_case_time_and_hook_restores(self):
        with tempfile.TemporaryDirectory(dir=qualify.STUDY_LOCAL) as scratch:
            folder = Path(scratch).resolve(strict=True)
            self.assertTrue(folder.is_relative_to(
                qualify.STUDY_LOCAL.resolve(strict=True)))
            model = folder / "model"
            model.mkdir()
            lease_path = folder / "lease.json"
            other_path = folder / "other.json"
            case_id = "historical-case"
            lease = {"schema": qualify.LEASE_SCHEMA,
                     "owner": frozen_eval.LEASE_OWNER,
                     "case_id": case_id,
                     "profile_id": frozen_eval.PROFILE_ID,
                     "protocol_sha256": frozen_eval.profile()[1],
                     "model_dir": str(model),
                     "issued_utc": instant(0),
                     "expires_utc": instant(120)}
            lease_path.write_text(json.dumps(lease), encoding="utf-8")
            other_path.write_text("{}", encoding="utf-8")
            record = {"case_id": case_id,
                      "paths_sha256": {"lease": {
                          "path": str(lease_path),
                          "sha256": recovery.sha(lease_path)}},
                      "timestamps": {
                          "watchdog_started_utc": instant(5),
                          "watchdog_finished_utc": instant(40)}}
            with mock.patch.object(qualify, "check_lease",
                                   return_value={"strict": True}) as strict:
                with recovery.historical_case_lease(record):
                    actual = qualify.check_lease(
                        lease_path, model, owner=frozen_eval.LEASE_OWNER)
                    self.assertEqual(actual["lease_sha256"],
                                     recovery.sha(lease_path))
                    self.assertEqual(qualify.check_lease(
                        other_path, model, owner=frozen_eval.LEASE_OWNER),
                        {"strict": True})
                    strict.assert_called_once()
                self.assertIs(qualify.check_lease, strict)
            lease["owner"] = "wrong-owner"
            lease_path.write_text(json.dumps(lease), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "does not authorize"):
                with recovery.historical_case_lease(record):
                    qualify.check_lease(
                        lease_path, model, owner=frozen_eval.LEASE_OWNER)

    def test_parent_read_audit_scope_never_hooks_unlisted_case(self):
        seed = frozen_eval.MONITOR_SEEDS[0]
        included = ("monitor", seed, "qwen4_base")
        receipt = {"groups": [{"cases": [{
            "phase": included[0], "seed": included[1],
            "arm": included[2], "case_id": "bound"}]}]}
        seen = []

        @contextmanager
        def marker(case):
            seen.append(case["case_id"])
            yield

        def original_read(*args):
            return args

        with mock.patch.object(frozen_eval, "_read_audit", original_read), \
             mock.patch.object(recovery, "historical_case_lease", marker):
            with self.assertRaisesRegex(RuntimeError, "test exit"):
                with recovery.parent_replay_scope(receipt):
                    self.assertEqual(frozen_eval._read_audit(*included),
                                     included)
                    self.assertEqual(frozen_eval._read_audit(
                        "monitor", frozen_eval.MONITOR_SEEDS[1],
                        "qwen4_base"),
                        ("monitor", frozen_eval.MONITOR_SEEDS[1],
                         "qwen4_base"))
                    raise RuntimeError("test exit")
            self.assertIs(frozen_eval._read_audit, original_read)
        self.assertEqual(seen, ["bound"])

    def test_new_case_is_strict_until_sealed_then_replay_is_scoped(self):
        seed = frozen_eval.MONITOR_SEEDS[0]
        arm = "qwen4_r5_epoch02"
        evidence = ("monitor", seed, arm)
        receipt = {"groups": []}
        seen = []

        @contextmanager
        def marker(case):
            seen.append(("replay", case["case_id"]))
            yield

        with tempfile.TemporaryDirectory(dir=qualify.STUDY_LOCAL) as scratch:
            folder = Path(scratch).resolve(strict=True)
            self.assertTrue(folder.is_relative_to(
                qualify.STUDY_LOCAL.resolve(strict=True)))
            case_path = folder / "sealed.json"
            case = {"case_id": "new-case", "phase": evidence[0],
                    "seed": evidence[1], "arm": evidence[2]}
            strict_lease = qualify.check_lease

            def strict_new(*args):
                self.assertIs(qualify.check_lease, strict_lease)
                seen.append(("strict_run", args[:3]))
                return {"status": "audited"}

            def seal_new(*args):
                self.assertEqual(args[:3],
                                 (evidence[0], evidence[2], evidence[1]))
                case_path.write_text("sealed", encoding="utf-8")
                seen.append(("seal", case["case_id"]))

            def read_new(*args):
                return args

            with mock.patch.object(frozen_eval, "_run_cell", strict_new), \
                 mock.patch.object(frozen_eval, "_read_audit", read_new), \
                 mock.patch.object(recovery, "case_receipt_path",
                                   return_value=case_path), \
                 mock.patch.object(recovery, "seal_case", seal_new), \
                 mock.patch.object(recovery, "verify_case_receipt",
                                   return_value={"case": case}), \
                 mock.patch.object(recovery, "historical_case_lease", marker):
                with recovery.parent_replay_scope(receipt):
                    self.assertEqual(frozen_eval._run_cell(
                        *evidence, None, None), {"status": "audited"})
                    self.assertEqual(frozen_eval._read_audit(*evidence),
                                     evidence)
                self.assertIs(frozen_eval._run_cell, strict_new)
                self.assertIs(frozen_eval._read_audit, read_new)
            self.assertEqual([item[0] for item in seen],
                             ["strict_run", "seal", "replay"])

    def test_new_tracked_sources_contain_no_final_seed_literals(self):
        for path in (Path(recovery.__file__), Path(__file__)):
            raw = path.read_text(encoding="utf-8")
            for seed in frozen_eval.FINAL_SEEDS:
                self.assertNotIn(str(seed), raw)

    def test_source_provenance_survives_result_commit_but_rejects_drift(self):
        with tempfile.TemporaryDirectory(dir=qualify.STUDY_LOCAL) as scratch:
            repo = Path(scratch).resolve(strict=True)
            self.assertTrue(repo.is_relative_to(
                qualify.STUDY_LOCAL.resolve(strict=True)))

            def git(*args: str) -> str:
                result = subprocess.run(["git", "-C", str(repo), *args],
                    check=True, capture_output=True, text=True, timeout=30)
                return result.stdout.strip()

            git("init", "-q")
            git("config", "user.name", "R5 Test")
            git("config", "user.email", "r5-test@example.invalid")
            wrapper_rel = "tools/qwen4/recovery.py"
            evaluator_rel = "tools/qwen4/evaluator.py"
            wrapper = repo / wrapper_rel
            evaluator = repo / evaluator_rel
            wrapper.parent.mkdir(parents=True)
            wrapper.write_bytes(b"frozen recovery source\n")
            evaluator.write_bytes(b"frozen evaluator source\n")
            hashes = {wrapper_rel: recovery.sha(wrapper),
                      evaluator_rel: recovery.sha(evaluator)}
            git("add", wrapper_rel, evaluator_rel)
            git("commit", "-qm", "source")
            source_commit = git("rev-parse", "HEAD")
            with mock.patch.object(recovery, "ROOT", repo):
                recovery.committed_blob_sha.cache_clear()
                self.assertTrue(recovery.source_commit_binds_files(
                    source_commit, hashes))
                result_path = repo / "results/result.json"
                result_path.parent.mkdir()
                result_path.write_text("{}", encoding="utf-8")
                git("add", "results/result.json")
                git("commit", "-qm", "later result")
                self.assertTrue(recovery.source_commit_binds_files(
                    source_commit, hashes))
                wrapper.write_bytes(b"changed source\n")
                self.assertFalse(recovery.source_commit_binds_files(
                    source_commit, hashes))
                wrapper.write_bytes(b"frozen recovery source\n")
                git("switch", "--orphan", "unrelated")
                wrapper.parent.mkdir(parents=True, exist_ok=True)
                wrapper.write_bytes(b"frozen recovery source\n")
                evaluator.write_bytes(b"frozen evaluator source\n")
                git("add", "-A")
                git("commit", "-qm", "unrelated source")
                self.assertFalse(recovery.source_commit_binds_files(
                    source_commit, hashes))
                recovery.committed_blob_sha.cache_clear()


if __name__ == "__main__":
    unittest.main()
