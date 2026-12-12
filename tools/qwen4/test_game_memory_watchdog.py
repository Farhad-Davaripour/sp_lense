"""Mock-only Mac Game watchdog safety checks; no model or Game process."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import game_memory_watchdog as guard


class FakeChild:
    def __init__(self):
        self.pid = 12345
        self.alive = True
        self.terminations = self.kills = 0

    def poll(self):
        return None if self.alive else 0

    def terminate(self):
        self.terminations += 1
        self.alive = False

    def kill(self):
        self.kills += 1
        self.alive = False

    def wait(self, timeout=None):
        return 0


class ExitedChild(FakeChild):
    def poll(self):
        return 0


class WatchdogTests(unittest.TestCase):
    def test_factorial_telemetry_never_stops_on_free_or_swap(self):
        with self.assertRaisesRegex(ValueError, "No numeric memory policy"):
            guard.policy("factorial")
        self.assertEqual(guard.policy()["preflight"][
            "minimum_system_free_percent"], 80)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            script = root / "game_factorial_case.py"
            script.write_text("# fake")
            for baseline_free in (89, 0):
                binding = root / f"free_{baseline_free}.json"
                binding.write_text("{}")
                child = FakeChild()
                def sample_and_exit():
                    child.alive = False
                    return {"free_percent": 0, "swap_used_mb": 100000}
                admitted = guard.launch_guarded_case(binding, seconds=5400,
                    script=script, memory_dir=root / f"guard_{baseline_free}",
                    private_root=root, policy_profile="factorial",
                    preflight=lambda baseline_free=baseline_free: {
                        "free_percent": baseline_free, "swap_used_mb": 0},
                    sample=sample_and_exit,
                    process_factory=lambda *a, **k: child,
                    verify_child=lambda *a, **k: True,
                    clock=lambda: 0, sleep=lambda n: None)
                self.assertEqual(admitted["status"], "child_exited")
                self.assertEqual(admitted["exit_code"], 0)
                receipt = json.loads((root / f"guard_{baseline_free}" /
                    f"free_{baseline_free}.watchdog.json").read_bytes())
                self.assertEqual(receipt["policy_profile"], "factorial")
                self.assertEqual(receipt["memory_policy"], "none_telemetry_only")
                self.assertIsNone(receipt["policy_sha256"])
                self.assertTrue(receipt["startup_identity_verified"])
                self.assertEqual(receipt["minimum_free_percent"], 0)
                self.assertEqual(receipt["maximum_swap_growth_mb"], 100000)

    def test_unverified_factorial_startup_keeps_parent_until_child_exits(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            script = root / "game_factorial_case.py"
            binding = root / "binding.json"
            script.write_text("# fake")
            binding.write_text("{}")
            child = FakeChild()
            sleeps = [0]
            def sleep_until_exit(seconds):
                sleeps[0] += 1
                if sleeps[0] >= 13:
                    child.alive = False
            result = guard.launch_guarded_case(binding, seconds=5400,
                script=script, memory_dir=root / "guard", private_root=root,
                policy_profile="factorial",
                preflight=lambda: {"free_percent": 0, "swap_used_mb": 1},
                process_factory=lambda *a, **k: child,
                verify_child=lambda *a, **k: False,
                stop_child=lambda *a, **k: self.fail("Unverified PID was signalled"),
                clock=lambda: 0, sleep=sleep_until_exit)
            self.assertFalse(child.alive)
            self.assertGreaterEqual(sleeps[0], 13)
            self.assertEqual(result["status"], "parent_identity_unverified")
            receipt = json.loads((root / "guard/binding.watchdog.json").read_bytes())
            self.assertFalse(receipt["startup_identity_verified"])
            self.assertEqual(receipt["child_exit_code"], 0)

    def test_failed_wall_stop_verification_waits_without_signalling(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            script = root / "game_factorial_case.py"
            binding = root / "binding.json"
            script.write_text("# fake")
            binding.write_text("{}")
            child = FakeChild()
            checks, sleeps = [0], [0]
            def verify(*args, **kwargs):
                checks[0] += 1
                return checks[0] == 1
            def sleep_until_exit(seconds):
                sleeps[0] += 1
                if sleeps[0] >= 3:
                    child.alive = False
            ticks = iter((0.0, 5400.0, 6001.0))
            result = guard.launch_guarded_case(binding, seconds=5400,
                script=script, memory_dir=root / "guard", private_root=root,
                policy_profile="factorial",
                preflight=lambda: {"free_percent": 0, "swap_used_mb": 1},
                process_factory=lambda *a, **k: child,
                verify_child=verify,
                stop_child=lambda *a, **k: "identity_unverified_no_signal",
                clock=lambda: next(ticks), sleep=sleep_until_exit)
            self.assertFalse(child.alive)
            self.assertEqual(result["status"], "parent_identity_unverified")
            self.assertIsNotNone(result["watchdog_stop_reason"])
            receipt = json.loads((root / "guard/binding.watchdog.json").read_bytes())
            self.assertGreater(receipt["wall_seconds"], 5400)

    def test_frozen_policy_and_system_sample_parsing(self):
        self.assertEqual(guard.policy()["limits"]["soft_duration_seconds"], 10)
        with patch.object(guard, "_command", side_effect=[
                "System-wide memory free percentage: 81%",
                "total = 1024.00M used = 615.00M free = 409.00M"]):
            self.assertEqual(guard.system_sample(),
                             {"free_percent": 81, "swap_used_mb": 615.0})

    def test_hard_swap_and_sustained_soft_thresholds(self):
        state = guard.MemoryPolicyState(615)
        self.assertIsNone(state.decision(free_percent=26, swap_used_mb=615, now=0))
        self.assertIsNone(state.decision(free_percent=26, swap_used_mb=615, now=9.9))
        self.assertEqual(state.decision(free_percent=26, swap_used_mb=615, now=10),
                         "soft_free_below_27_percent_for_10_seconds")
        state.decision(free_percent=27, swap_used_mb=615, now=11)
        self.assertIsNone(state.decision(free_percent=26, swap_used_mb=615, now=12))
        self.assertEqual(state.decision(free_percent=24, swap_used_mb=615, now=12),
                         "hard_free_below_25_percent")
        self.assertEqual(state.decision(free_percent=30, swap_used_mb=1127, now=12),
                         "hard_swap_growth_at_least_512_mb")

    def test_exact_pid_uid_ppid_script_and_binding_are_required(self):
        child = FakeChild()
        with tempfile.TemporaryDirectory() as folder:
            script = Path(folder) / "game_case.py"
            binding = Path(folder) / "binding.json"
            script.write_text("# fake")
            binding.write_text("{}")
            command = " ".join((sys.executable.replace("\\", "/"), "-B",
                                script.resolve().as_posix(), "--binding",
                                binding.resolve().as_posix()))
            line = f"501 900 {command}"
            check = lambda text: guard.verified_r5_child(child,
                script=script, binding=binding, ps_line=lambda pid: text,
                uid=lambda: 501, parent_pid=lambda: 900)
            self.assertTrue(check(line))
            self.assertFalse(check(f"502 900 {command}"))
            self.assertFalse(check(f"501 901 {command}"))
            self.assertFalse(check(line.replace("game_case.py", "other.py")))
            self.assertFalse(check(line.replace("--binding", "--other")))
            child.alive = False
            self.assertFalse(check(line))

    def test_exact_isolation_role_output_and_attempt_are_required(self):
        child = FakeChild()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            script = root / "game_isolation.py"
            binding = root / "binding.json"
            attempt = root / "attempt_0001"
            attempt.mkdir()
            output = attempt / "base_first.json"
            script.write_text("# fake")
            binding.write_text("{}")
            command = " ".join((sys.executable.replace("\\", "/"), "-B",
                                script.resolve().as_posix(), "--child", "base_first",
                                "--binding", binding.resolve().as_posix(),
                                "--output", output.resolve().as_posix(),
                                "--attempt-id", "attempt_0001"))
            def check(line):
                return guard.verified_r5_child(child, script=script,
                    binding=binding, isolation_role="base_first",
                    isolation_output=output, attempt_id="attempt_0001",
                    ps_line=lambda pid: line, uid=lambda: 501,
                    parent_pid=lambda: 900)
            self.assertTrue(check("501 900 " + command))
            self.assertFalse(check("501 900 " + command.replace(
                "--child base_first", "--child adapter")))
            self.assertFalse(check("501 900 " + command.replace(
                "base_first.json", "adapter.json")))
            self.assertFalse(check("501 900 " + command.replace(
                "--attempt-id attempt_0001", "--attempt-id attempt_0002")))

    def test_factorial_isolation_script_has_its_own_exact_argv(self):
        child = FakeChild()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            script = root / "game_factorial_isolation.py"
            wrong = root / "game_isolation.py"
            binding = root / "binding.json"
            attempt = root / "attempt_0001"
            attempt.mkdir()
            output = attempt / "adapter.json"
            script.write_text("# fake")
            wrong.write_text("# fake")
            binding.write_text("{}")
            command = " ".join((sys.executable.replace("\\", "/"), "-B",
                                script.resolve().as_posix(), "--child", "adapter",
                                "--binding", binding.resolve().as_posix(),
                                "--output", output.resolve().as_posix(),
                                "--attempt-id", "attempt_0001"))
            self.assertTrue(guard.verified_r5_child(child, script=script,
                binding=binding, isolation_role="adapter", isolation_output=output,
                attempt_id="attempt_0001", ps_line=lambda pid: "501 900 " + command,
                uid=lambda: 501, parent_pid=lambda: 900))
            self.assertFalse(guard.verified_r5_child(child, script=wrong,
                binding=binding, isolation_role="adapter", isolation_output=output,
                attempt_id="attempt_0001", ps_line=lambda pid: "501 900 " + command,
                uid=lambda: 501, parent_pid=lambda: 900))

    def test_unverified_child_is_never_signalled(self):
        child = FakeChild()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "file"
            path.write_text("x")
            self.assertEqual(guard.stop_verified_child(child, script=path,
                binding=path, verify=lambda *a, **k: False),
                "identity_unverified_no_signal")
            self.assertEqual(child.terminations, 0)
            self.assertEqual(child.kills, 0)
            self.assertEqual(guard.stop_verified_child(child, script=path,
                binding=path, verify=lambda *a, **k: True),
                "terminated_verified_child")
            self.assertEqual(child.terminations, 1)

    def test_preflight_refusal_writes_receipt_without_spawning(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            script = root / "game_case.py"
            binding = root / "2026120601_qwen4_base.json"
            script.write_text("# fake")
            binding.write_text("{}")
            def no_spawn(*args, **kwargs):
                self.fail("Child spawned below 80% preflight free memory")
            result = guard.launch_guarded_case(binding, seconds=5400,
                script=script, memory_dir=root / "_watchdog",
                private_root=root,
                preflight=lambda: {"free_percent": 79, "swap_used_mb": 0},
                process_factory=no_spawn, clock=lambda: 0)
            self.assertEqual(result["status"], "preflight_refused")
            receipt = json.loads((root / "_watchdog" /
                                  "2026120601_qwen4_base.watchdog.json").read_bytes())
            self.assertEqual(receipt["sample_count"], 0)
            self.assertIsNone(receipt["child_pid"])

    def test_hard_memory_stop_preserves_samples_and_parent_reason(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            script = root / "game_case.py"
            binding = root / "2026120601_qwen4_base.json"
            script.write_text("# fake")
            binding.write_text("{}")
            child = FakeChild()
            def stop(target, **kwargs):
                target.terminate()
                return "terminated_verified_child"
            result = guard.launch_guarded_case(binding, seconds=5400,
                script=script, memory_dir=root / "_watchdog",
                private_root=root,
                preflight=lambda: {"free_percent": 90, "swap_used_mb": 615},
                sample=lambda: {"free_percent": 24, "swap_used_mb": 615},
                process_factory=lambda *a, **k: child,
                stop_child=stop, clock=lambda: 0, sleep=lambda n: None)
            self.assertEqual(result["status"], "parent_memory_stop")
            self.assertEqual(result["watchdog_stop_reason"],
                             "hard_free_below_25_percent")
            receipt = json.loads((root / "_watchdog" /
                                  "2026120601_qwen4_base.watchdog.json").read_bytes())
            self.assertEqual(receipt["minimum_free_percent"], 24)
            self.assertEqual(receipt["sample_count"], 2)

    def test_parent_wall_limit_stops_only_its_child(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            script = root / "game_case.py"
            binding = root / "2026120601_qwen4_base.json"
            script.write_text("# fake")
            binding.write_text("{}")
            child = FakeChild()
            ticks = iter((0.0, 5400.0, 5400.0))
            def stop(target, **kwargs):
                target.terminate()
                return "terminated_verified_child"
            result = guard.launch_guarded_case(binding, seconds=5400,
                script=script, memory_dir=root / "_watchdog",
                private_root=root,
                preflight=lambda: {"free_percent": 90, "swap_used_mb": 0},
                sample=lambda: self.fail("Wall limit must stop before another sample"),
                process_factory=lambda *a, **k: child,
                stop_child=stop, clock=lambda: next(ticks), sleep=lambda n: None)
            self.assertEqual(result["status"], "parent_wall_timeout")
            self.assertEqual(result["watchdog_stop_reason"],
                             "case_wall_limit_5400_seconds")

    def test_isolation_memory_stop_is_private_and_incomplete(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            attempt = root / "attempt_0001"
            attempt.mkdir()
            script = root / "game_isolation.py"
            binding = root / "2026120601_qwen4_base.json"
            output = attempt / "base_first.json"
            script.write_text("# fake")
            binding.write_text("{}")
            child = FakeChild()
            def stop(target, **kwargs):
                self.assertEqual(kwargs["isolation_role"], "base_first")
                self.assertEqual(kwargs["isolation_output"], output)
                target.terminate()
                return "terminated_verified_child"
            result = guard.launch_guarded_case(binding, seconds=900,
                script=script, memory_dir=attempt / "_watchdog",
                private_root=root, isolation_role="base_first",
                isolation_output=output, attempt_id="attempt_0001",
                preflight=lambda: {"free_percent": 90, "swap_used_mb": 100},
                sample=lambda: {"free_percent": 24, "swap_used_mb": 100},
                process_factory=lambda *a, **k: child,
                stop_child=stop, clock=lambda: 0, sleep=lambda n: None)
            self.assertEqual(result["status"], "parent_memory_stop")
            receipt_path = attempt / "_watchdog" / (
                "isolation_base_first_2026120601_qwen4_base.watchdog.json")
            receipt = json.loads(receipt_path.read_bytes())
            self.assertEqual(receipt["worker_kind"], "isolation_probe")
            self.assertEqual(receipt["isolation_role"], "base_first")
            self.assertEqual(receipt["stop_reason"], "hard_free_below_25_percent")
            self.assertEqual(receipt["status"], "parent_memory_stop")

    def test_non_mac_preflight_refuses_before_any_system_probe(self):
        with patch.object(guard.sys, "platform", "win32"), \
             patch.object(guard.platform, "machine", return_value="AMD64"), \
             patch.object(guard.qualify, "host_check") as host:
            with self.assertRaisesRegex(RuntimeError, "Apple silicon Mac Mini"):
                guard.mac_preflight()
            host.assert_not_called()

    def test_same_user_hpo_process_blocks_game_launch(self):
        observed = SimpleNamespace(stdout=
            "501 777 /Users/other/repos/Research5/tools/qwen4/train.py train\n")
        with patch.object(guard.subprocess, "run", return_value=observed), \
             patch.object(guard.os, "getuid", create=True, return_value=501), \
             patch.object(guard.os, "getpid", return_value=900):
            with self.assertRaisesRegex(RuntimeError, "Concurrent Research5 HPO"):
                guard.check_r5_model_workloads()


if __name__ == "__main__":
    unittest.main()
