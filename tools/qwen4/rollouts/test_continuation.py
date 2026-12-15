"""Exercise reviewed collector recovery with temporary source, schedule and game records."""
from datetime import datetime
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common
import schedule
from test_seed_fixture import seeded


class ContinuationTests(unittest.TestCase):
    day = "2026-12-14"
    following = "2026-12-15"
    reviewed = ("collector.py", "common.py", "schedule.py")

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        source = root / "rollouts"
        probes = root / "rollout_research"
        source.mkdir()
        probes.mkdir()
        for name in (*self.reviewed, "trainer.py"):
            (source / name).write_bytes(name.encode())
        for probe in ("route_probe", "precision_probe", "batch_route_probe", "qsa_probe", "visibility_audit"):
            (probes / (probe + ".py")).write_bytes(probe.encode())
        protocol = root / "protocol.yaml"
        protocol.write_bytes(common.PROTOCOL.read_bytes())
        self.state = root / "run/schedule"
        self.folder = self.state / self.day
        self.change = self.folder / "AUDIT_CHANGE.json"
        self.opt_in = self.state / "ENABLED.json"
        for target, key, value in (
            (common, "RUN", root / "run"), (common, "HERE", source),
            (common, "PROTOCOL", protocol), (schedule, "STATE", self.state),
            (schedule, "MODEL_LOCK", root / "unused.lock"), (schedule, "LEGACY_LOCKS", ()),
            (schedule.qualify, "FOREIGN_LOCKS", ()),
        ):
            item = patch.object(target, key, value)
            item.start()
            self.addCleanup(item.stop)
        self.enterContext(seeded())
        self.old_cfg = common.cfg_for_day(self.day)
        self.pin = schedule.policy(self.day)
        self.prior_opt_in = schedule.approval(self.pin)
        self.previous = {name: common.sha(source / name) for name in self.reviewed}
        for name in self.reviewed:
            (source / name).write_bytes(("reviewed " + name).encode())
        self.runtime = common.runtime_id()
        self.assertNotEqual(self.runtime, self.pin["policy_id"])

    def stage(self, index, failed=False):
        name = schedule.stage_name("collect", index)
        path = self.folder / name
        start = dict(policy=self.pin, stage=name, inputs=[], day=self.day,
                     action="collect", index=index, started=100, deadline=200)
        common.write(path / "START.json", start)
        result = dict(start_sha256=common.sha(path / "START.json"), finished=150,
                      status="failed" if failed else "collected", exit_code=int(failed))
        response = dict(status="collected", group_sha256=common.digest(index),
                        eligible=True, groups=[dict(eligible=x) for x in (True, False, False, False)])
        if not failed:
            result["response"] = response
        (path / "stdout.log").write_bytes(b"" if failed else json.dumps(response).encode())
        (path / "stderr.log").write_bytes(b"Invalid generation boundary" if failed else b"")
        common.write(path / "RECEIPT.json", result)
        return path, response

    def recover(self):
        path, response = self.stage(8, failed=True)
        recovery = dict(failed_sha256=common.sha(path / "RECEIPT.json"),
                        stderr_sha256=common.sha(path / "stderr.log"),
                        stdout_sha256=common.sha(path / "stdout.log"),
                        stage=path.name, day=self.day, runtime_id=self.runtime,
                        response=response, finished=250)
        common.write(path / "RECOVERY.json", recovery)
        common.write(self.change, dict(schema="research5.audit-change.duplicate-close.v1",
                     day=self.day, stage=path.name, policy_id=self.pin["policy_id"],
                     runtime_id=self.runtime, previous_hashes=self.previous,
                     protocol_sha256=self.pin["protocol_sha256"],
                     recovery_sha256=common.sha(path / "RECOVERY.json")))
        return path

    def test_original_policy_requires_new_runtime_approval_across_rollover(self):
        self.recover()
        self.assertEqual(common.cfg_for_day(self.day), self.old_cfg)
        common.write(self.opt_in, self.prior_opt_in)
        self.assertFalse(schedule.enabled(self.pin))
        approval = schedule.approval(self.pin)
        self.assertEqual(approval["policy_id"], self.runtime)
        self.opt_in.write_text(json.dumps(approval), encoding="utf8")
        self.assertTrue(schedule.enabled(schedule.policy(self.day)))
        dawn = datetime.fromisoformat(self.following + "T13:00:00+00:00").timestamp()
        fresh = schedule.plan(dawn)
        self.assertEqual((fresh["day"], fresh["action"], fresh["index"]),
                         (self.following, "collect", 1))
        self.assertEqual(fresh["policy"]["policy_id"], common.cfg_for_day(self.following)["policy_id"])
        self.assertEqual(schedule.approval(fresh["policy"])["policy_id"], self.runtime)
        self.assertTrue(fresh["unattended_enabled"])

    def test_unrelated_code_or_settings_changes_cannot_retain_old_policy(self):
        self.recover()
        original = self.change.read_bytes()
        for source in (common.HERE / "trainer.py", common.PROTOCOL):
            with self.subTest(source=source.name):
                before = source.read_bytes()
                source.write_bytes(before + b"\n")
                with self.assertRaises(ValueError):
                    common.cfg_for_day(self.day)
                # Updating only the runtime hash cannot make the old policy match.
                altered = dict(json.loads(original), runtime_id=common.runtime_id())
                if source == common.PROTOCOL:
                    altered["protocol_sha256"] = common.sha(source)
                self.change.write_text(json.dumps(altered), encoding="utf8")
                with self.assertRaises(ValueError):
                    common.cfg_for_day(self.day)
                source.write_bytes(before)
                self.change.write_bytes(original)
        for bad in (dict(day=self.following), dict(policy_id="0"*64),
                    dict(previous_hashes={**self.previous, "trainer.py": "f"*64})):
            with self.subTest(changed=list(bad)):
                self.change.write_text(json.dumps({**json.loads(original), **bad}), encoding="utf8")
                with self.assertRaises(ValueError):
                    common.cfg_for_day(self.day)

    def test_recovery_preserves_failure_and_clean_receipts_and_allows_next_dispatch(self):
        for i in range(1, 8):
            self.stage(i)
        first = schedule.receipt(self.folder, self.pin, "collect", 1, [])
        path = self.recover()
        previous = (path / "RECEIPT.json").read_bytes()
        self.assertEqual(first, schedule.receipt(self.folder, schedule.policy(self.day), "collect", 1, []))
        now = datetime.fromisoformat(self.day + "T20:40:00-06:00").timestamp()
        plan = schedule.plan(now)
        self.assertEqual((plan["action"], plan["index"]), ("collect", 9))
        night = schedule.plan(now + 2*3600)
        self.assertEqual((night["action"], night["eligible"]), ("train", 8))
        eighth = night["inputs"][-1]
        self.assertEqual(eighth["status"], "collected")
        self.assertEqual(eighth["previous_failure"], common.sha(path / "RECEIPT.json"))
        self.assertEqual(eighth["sha256"], common.sha(path / "RECOVERY.json"))
        self.assertEqual((path / "RECEIPT.json").read_bytes(), previous)
        self.assertEqual(json.loads(previous)["status"], "failed")
        self.stage(9, failed=True)
        self.assertEqual(schedule.plan(now)["status"], "review")
        self.assertEqual(schedule.plan(now + 2*3600)["status"], "review")

    def test_recovery_rejects_receipt_log_and_start_drift(self):
        path = self.recover()
        for name in ("RECOVERY.json", "RECEIPT.json", "stderr.log", "stdout.log", "START.json"):
            with self.subTest(name=name):
                file = path / name
                original = file.read_bytes()
                file.write_bytes(original + b"\n")
                with self.assertRaises(ValueError):
                    schedule.receipt(self.folder, self.pin, "collect", 8, [])
                file.write_bytes(original)
        (path / "RECOVERY.json").unlink()
        with self.assertRaises(ValueError):
            schedule.receipt(self.folder, self.pin, "collect", 8, [])


if __name__ == "__main__":
    unittest.main()
