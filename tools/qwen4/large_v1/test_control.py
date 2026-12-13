"""CPU-only controller tests. The worker, clock and Mac checks are simulated."""
from datetime import datetime
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import control as ctl


class ControllerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.lock = self.root / "MODEL_OWNER.lock"
        self.model = self.root / "model"
        self.model.mkdir()
        self.protocol = self.root / "protocol.yaml"
        self.protocol.write_text("study: test\n")
        self.fit = self.root / "fit.py"
        self.fit.touch()
        self.child = Mock(pid=123)
        self.child.poll.return_value = None
        self.child.wait.return_value = 0
        self.child.terminate.side_effect = self.finish
        self.now = 0.0
        self.mock(ctl.qualify, "LOCAL", self.root)
        self.mock(ctl.qualify, "STUDY_LOCAL", self.root)
        self.mock(ctl, "PROTOCOL", self.protocol)
        self.mock(ctl, "FIT", self.fit)
        self.mock(ctl.v1, "MODEL_LOCK", self.lock)
        self.mock(ctl.os, "getuid", Mock(return_value=501))
        self.mock(ctl.qualify, "host_check", Mock(return_value={"machine": "arm64"}))
        self.mock(ctl.prior, "frozen", Mock(return_value=({"model_dir": str(self.model)},)))
        self.mock(ctl.v1, "system_telemetry", Mock(return_value={
            "free_percent": 0, "swap_used_mb": 12345.0}))
        self.mock(ctl.guard, "check_no_competing_models", Mock())
        self.mock(ctl.guard, "verified_child", Mock(return_value=True))
        self.mock(ctl.subprocess, "Popen", Mock(side_effect=self.spawn))
        self.mock(ctl.time, "monotonic", lambda: self.now)
        self.mock(ctl.time, "sleep", Mock(side_effect=self.finish))

    def mock(self, obj, name, value):
        change = patch.object(obj, name, value, create=True)
        change.start()
        self.addCleanup(change.stop)

    def spawn(self, command, **kwargs):
        ctl.qualify.write_once(self.lock, dict(
            schema=ctl.v1.OWNER_SCHEMA, pid=self.child.pid, uid=501,
            role="large_v1_" + command[3],
            protocol_sha256=ctl.qualify.sha256(self.protocol)))
        return self.child

    def finish(self, *_):
        self.lock.unlink(missing_ok=True)
        self.child.poll.return_value = self.child.wait.return_value

    def test_all_stages_bind_lease_worker_and_evidence(self):
        for mode, epoch in (("pilot", None), ("verify-pilot", None),
                            ("train", 1), ("verify", 5)):
            with self.subTest(mode=mode):
                self.child.poll.return_value = None
                row = ctl.launch(mode, "medium", epoch)
                self.assertEqual(row["status"], "child_exited", row)
                receipt = Path(row["receipt"])
                self.assertEqual(ctl.qualify.json_file(receipt), row)
                self.assertTrue(row["child_owner_witnessed"])
                self.assertTrue(row["startup_identity_verified"])
                lease = receipt.with_name("LEASE.json")
                value = ctl.qualify.json_file(lease)
                self.assertEqual(value["schema"], ctl.qualify.LEASE_SCHEMA)
                self.assertEqual(value["owner"], "research5.large-v1")
                self.assertEqual(value["model_dir"], str(self.model))
                self.assertEqual(value["protocol_sha256"], ctl.qualify.sha256(self.protocol))
                self.assertEqual((value["mode"], value["profile"], value["epoch"]),
                                 (mode, "medium", epoch))
                span = datetime.fromisoformat(value["expires_utc"]) - datetime.fromisoformat(
                    value["issued_utc"])
                self.assertEqual(span.total_seconds(), 45000 if mode == "train" else 7200)
                expected = [sys.executable, "-B", str(self.fit), mode, "--profile", "medium",
                            "--lease", str(lease)]
                if epoch is not None:
                    expected.extend(["--epoch", str(epoch)])
                self.assertEqual(ctl.subprocess.Popen.call_args.args[0], expected)
                self.assertEqual(ctl.subprocess.Popen.call_args.kwargs["cwd"], ctl.qualify.ROOT)
                sample = json.loads(receipt.with_name("SAMPLES.jsonl").read_bytes())
                self.assertEqual(sample["free_percent"], 0)
                self.child.terminate.assert_not_called()

    def test_invalid_stages_cannot_create_attempt_or_spawn(self):
        for args in (("train", "rich", None), ("verify", "rich", 0),
                     ("train", "rich", 6), ("train", "rich", True),
                     ("pilot", "medium", 1), ("verify-pilot", "medium", 2),
                     ("other", "rich", None), ("pilot", "../", None)):
            with self.assertRaises(ctl.qualify.GateError):
                ctl.launch(*args)
        ctl.subprocess.Popen.assert_not_called()
        self.assertFalse((self.root / "game-large-v1").exists())

    def test_stale_lock_retained_and_retry_has_new_evidence(self):
        self.lock.write_bytes(b"old")
        first = ctl.launch("pilot", "rich")
        self.assertEqual(first["status"], "preflight_refused")
        self.assertEqual(self.lock.read_bytes(), b"old")
        ctl.subprocess.Popen.assert_not_called()
        self.lock.unlink()
        second = ctl.launch("pilot", "rich")
        self.assertEqual((first["attempt"], second["attempt"]), (1, 2))
        self.assertEqual(ctl.qualify.json_file(Path(first["receipt"])), first)

    def test_witness_requires_every_identity_field(self):
        self.spawn(["", "", "", "pilot"])
        raw = ctl.qualify.json_file(self.lock)
        for key in ("schema", "role", "pid", "uid", "protocol_sha256"):
            self.lock.write_text(json.dumps({**raw, key: "wrong"}))
            with self.assertRaises(ctl.qualify.GateError):
                ctl.owner_witness(123, "pilot", raw["protocol_sha256"])

    def test_zero_exit_without_witness_fails(self):
        ctl.subprocess.Popen.side_effect = None
        ctl.subprocess.Popen.return_value = self.child
        row = ctl.launch("pilot", "rich")
        self.assertEqual(row["status"], "failed")
        self.assertIn("Missing model owner", row["error"])

    def test_zero_exit_before_startup_verification_fails(self):
        self.child.poll.return_value = 0
        row = ctl.launch("verify-pilot", "medium")
        self.assertIn("Missing startup identity", row["error"])
        self.child.terminate.assert_not_called()

    def test_protocol_drift_fails_after_clean_worker_exit(self):
        def change_protocol(_):
            self.protocol.write_text("study: changed\n")
            self.finish()

        ctl.time.sleep.side_effect = change_protocol
        row = ctl.launch("train", "rich", 1)
        self.assertEqual(row["status"], "failed")
        self.assertIn("protocol changed", row["error"])

    def test_terminated_worker_leaving_lock_is_not_success(self):
        ctl.time.sleep.side_effect = lambda _: setattr(self.child.poll, "return_value", 0)
        row = ctl.launch("pilot", "rich")
        self.assertIn("Model owner still present", row["error"])
        self.assertTrue(self.lock.is_file())

    def test_unverified_child_gets_no_signal_at_timeout(self):
        ctl.guard.verified_child.return_value = False

        def advance(_):
            if self.now:
                self.finish()
            self.now = 5401

        ctl.time.sleep.side_effect = advance
        row = ctl.launch("verify", "rich", 2)
        self.assertIn("wall limit", row["error"])
        self.assertEqual(row["signal_status"], "identity_unverified_no_signal")
        self.child.terminate.assert_not_called()
        self.child.kill.assert_not_called()

    def test_competing_workload_stops_verified_worker(self):
        ctl.guard.check_no_competing_models.side_effect = [None, RuntimeError("competing")]
        row = ctl.launch("train", "medium", 3)
        self.assertEqual(row["status"], "failed")
        self.assertEqual(row["signal_status"], "terminated_verified_child")
        self.child.terminate.assert_called_once()

    def test_failed_pilot_cli_returns_nonzero_and_retains_logs(self):
        self.child.wait.return_value = 77
        with patch("builtins.print") as output:
            self.assertEqual(ctl.main(["pilot", "--profile", "rich"]), 2)
        receipt = Path(json.loads(output.call_args.args[0])["receipt"])
        self.assertEqual(ctl.qualify.json_file(receipt)["exit_code"], 77)
        for name in ("STDOUT.log", "STDERR.log", "SAMPLES.jsonl", "LEASE.json"):
            self.assertTrue(receipt.with_name(name).is_file())


if __name__ == "__main__":
    unittest.main()
