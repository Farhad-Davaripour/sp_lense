"""CPU-only process identity and telemetry tests for compact SFT parent."""
from pathlib import Path
import shlex
import sys
import tempfile
import unittest
from unittest.mock import patch

import game_ops_compact_v1_controller as controller
import game_ops_compact_v1_train as sft
import qualify


class FakeChild:
    pid = 37219

    def __init__(self, exit_after=None):
        self.polls = 0
        self.exit_after = exit_after
        self.terminated = False
        self.killed = False

    def poll(self):
        self.polls += 1
        return (0 if self.terminated or self.killed or
                (self.exit_after is not None and self.polls >= self.exit_after)
                else None)

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.killed = True

    def wait(self, timeout=None):
        return 0


class ControllerTests(unittest.TestCase):
    def test_command_requires_exact_protocol_and_mode(self):
        args = ["pilot", "--compact-protocol-sha256", sft.PROTOCOL_SHA256,
                "--output-dir", "/private/pilot"]
        command = controller.command_for("pilot", args)
        self.assertEqual(command[:2], [sys.executable, "-B"])
        self.assertEqual(command[3:], args)
        with self.assertRaisesRegex(qualify.GateError, "one exact"):
            controller.command_for("train", args)
        with self.assertRaisesRegex(qualify.GateError, "frozen compact"):
            controller.command_for("pilot", ["pilot", "--compact-protocol-sha256",
                                            "0" * 64,
                                            "--output-dir", "/private/pilot"])

    def test_exact_uid_ppid_pid_script_and_argv_before_signal(self):
        child = FakeChild()
        command = [sys.executable, "-B", str(controller.TRAINER.resolve()),
                   "train", "--compact-protocol-sha256", sft.PROTOCOL_SHA256]
        line = "501 600 " + " ".join(shlex.quote(value) for value in command)
        check = lambda text: controller.verified_child(child, command,
            ps_line=lambda _: text, uid=lambda: 501, parent_pid=lambda: 600)
        self.assertTrue(check(line))
        self.assertFalse(check(line.replace("501 600 ", "502 600 ", 1)))
        self.assertFalse(check(line.replace("501 600 ", "501 601 ", 1)))
        self.assertFalse(check(line.replace("--compact-protocol-sha256",
                                            "--different-protocol", 1)))
        child.exit_after = child.polls + 1
        self.assertFalse(check(line))

    def test_unverified_child_is_never_signalled(self):
        child = FakeChild()
        self.assertEqual(controller.stop_verified(child, ["python"],
            verify=lambda *_: False), "identity_unverified_no_signal")
        self.assertFalse(child.terminated)
        self.assertFalse(child.killed)
        self.assertEqual(controller.stop_verified(child, ["python"],
            verify=lambda *_: True), "terminated_verified_child")
        self.assertTrue(child.terminated)
        self.assertFalse(child.killed)

    def test_owner_witness_requires_compact_role_and_protocol(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "owner.lock"
            owner = {"schema": sft.OWNER_SCHEMA, "role": "compact_pilot",
                     "protocol_sha256": sft.PROTOCOL_SHA256, "pid": 37219,
                     "uid": 501, "nonce": "a" * 32}
            path.write_bytes(sft.canonical(owner))
            with patch.object(controller.sft, "MODEL_LOCK", path), \
                 patch.object(controller.os, "getuid", create=True,
                              return_value=501):
                self.assertTrue(controller.owner_seen(37219, "pilot"))
                self.assertFalse(controller.owner_seen(37219, "train"))
                self.assertFalse(controller.owner_seen(37220, "pilot"))
                owner["protocol_sha256"] = "0" * 64
                path.write_bytes(sft.canonical(owner))
                self.assertFalse(controller.owner_seen(37219, "pilot"))

    def test_parent_records_low_memory_without_a_threshold_stop(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            evidence_root = root / "controller_attempts"
            evidence = evidence_root / "attempt_0001"
            child = FakeChild(exit_after=6)
            args = ["pilot", "--compact-protocol-sha256", sft.PROTOCOL_SHA256,
                    "--output-dir", "/private/pilot"]
            with patch.object(controller, "EVIDENCE_ROOT", evidence_root), \
                 patch.object(controller.qualify, "within_local",
                              side_effect=lambda path, **_: Path(path)), \
                 patch.object(controller.sft, "load_protocol",
                              return_value=({}, sft.PROTOCOL_SHA256)), \
                 patch.object(controller.sft, "preflight", return_value={
                     "memory_telemetry_only": {"free_percent": 0,
                                               "swap_used_mb": 4096.0}}), \
                 patch.object(controller.sft, "MODEL_LOCK", root / "absent.lock"), \
                 patch.object(controller, "owner_seen", return_value=True), \
                 patch.object(controller.os, "getuid", create=True, return_value=501), \
                 patch.object(controller.sys, "platform", "darwin"):
                receipt = controller.launch("pilot", args, evidence,
                    process_factory=lambda *_, **__: child,
                    verify=lambda *_, **__: True,
                    stop=lambda *_, **__: self.fail("Unexpected memory stop"),
                    competing_check=lambda: None,
                    sample=lambda: {"free_percent": 0,
                                    "swap_used_mb": 4096.0},
                    clock=lambda: 0.0, sleep=lambda _: None)
            self.assertEqual(receipt["status"], "child_exited")
            self.assertEqual(receipt["exit_code"], 0)
            self.assertTrue(receipt["child_owner_witnessed"])
            self.assertEqual(receipt["memory_policy"],
                             "telemetry_only_no_numeric_threshold")
            self.assertTrue((evidence / "RECEIPT.json").is_file())


if __name__ == "__main__":
    unittest.main()
