"""Model-free scheduling tests. No real worker or LaunchAgent is started."""
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
import plistlib
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import schedule as s


class ScheduleTests(unittest.TestCase):
    day = "2026-12-14"
    zone = timezone(timedelta(hours=-6))

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name).resolve()
        self.state = self.tmp / "schedule"
        self.owner = self.tmp / "MODEL_OWNER.lock"
        self.pin = {"policy_id": "adapter", "protocol_sha256": "hash", "max_groups": 2}
        self.now = self.at("08:00")
        self.calls = []
        self.eligible = True
        self.verified_hash = "b" * 64
        self.responses = {"collect": "collected", "train": "trained", "verify": "verified"}
        self.mock(s, "edmonton", lambda: self.zone)
        self.mock(s, "STATE", self.state)
        self.mock(s, "MODEL_LOCK", self.owner)
        self.mock(s, "LEGACY_LOCKS", (self.tmp / "old.lock", self.tmp / "legacy_eval.lock"))
        self.mock(s.qualify, "FOREIGN_LOCKS", (self.tmp / "foreign.lock",))
        self.preflight = Mock(return_value=None)
        self.mock(s, "competing_workload", self.preflight)
        self.mock(s, "policy", lambda day: dict(self.pin, day=day))
        self.mock(s.time, "time", lambda: self.now)

    def mock(self, target, name, value):
        context = patch.object(target, name, value)
        context.start()
        self.addCleanup(context.stop)

    def at(self, hhmm, day=None):
        return datetime.fromisoformat(f"{day or self.day}T{hhmm}").replace(tzinfo=self.zone).timestamp()

    def worker(self, argv, folder, deadline):
        self.assertEqual(argv[:3], [sys.executable, "-B", str(s.WORKER)])
        self.assertEqual(float(argv[-1]), deadline)
        stage = argv[3]
        self.calls.append(stage)
        self.assertEqual(argv[4:6], ["--day", self.day])
        self.assertEqual("--index" in argv, stage == "collect")
        status = self.responses[stage]
        response = {"status": status}
        if status == "collected":
            response.update(eligible=self.eligible, group_sha256=argv[-3].zfill(64),
                            groups=[dict(eligible=self.eligible), dict(eligible=False)])
        if status in ("trained", "verified"):
            response.update(candidate_sha256=self.verified_hash if stage == "verify" else "b" * 64)
        (folder / "stdout.log").write_text("startup\n" + json.dumps(response) + "\n")
        self.now += 1
        return 0

    def tick(self, locked=True, worker=None, unattended=False):
        with patch.object(s.sys, "platform", "darwin"), \
             patch.object(s, "scheduler_lock", return_value=nullcontext(locked)), \
             patch.object(s, "supervise", side_effect=worker or self.worker):
            return s.tick(unattended)

    def test_local_date_and_admission_cutoffs(self):
        self.assertEqual(s.plan(self.at("06:59"))["day"], "2026-12-13")
        self.assertEqual(s.plan(self.at("07:00"))["action"], "collect")
        self.assertEqual(s.plan(self.at("20:00"))["deadline"], self.at("22:00"))
        self.assertEqual(s.plan(self.at("20:00:01"))["reason"], "insufficient_window")
        self.assertEqual(s.plan(self.at("22:00"))["reason"], "no_collected_groups")
        self.tick()
        at_midnight = self.at("00:00", "2026-12-15")
        train = s.plan(at_midnight)
        self.assertEqual((train["day"], train["action"]), (self.day, "train"))
        self.assertEqual(train["deadline"], self.at("06:40", "2026-12-15"))
        self.assertEqual(s.plan(at_midnight + 1)["reason"], "insufficient_window")
        self.assertEqual(s.plan(self.at("07:00", "2026-12-15"))["index"], 1)

    def test_daily_sequence_is_serial_bounded_and_not_repeated(self):
        self.assertEqual(self.tick()["status"], "collected")
        self.eligible = False
        self.assertEqual(self.tick()["status"], "collected")
        state = self.tick()
        self.assertEqual(state["reason"], "group_limit")
        self.assertEqual((state["dispatches"], state["collected"], state["eligible"]), (2, 4, 1))
        self.now = self.at("22:00")
        result = self.tick()
        self.assertEqual(result["status"], "verified")
        self.assertFalse(result["automatic_promotion"])
        self.assertEqual(self.tick()["status"], "closed")
        self.assertEqual(self.calls, ["collect", "collect", "train", "verify"])
        seal = json.loads((self.state / self.day / "train/START.json").read_bytes())["inputs"]
        self.assertEqual([g["stage"] for g in seal], ["group-0001", "group-0002"])
        self.assertEqual(len({g["sha256"] for g in seal}), 2)
        self.assertEqual([g["eligible"] for g in seal], [True, False])
        self.assertEqual([g["group_sha256"] for g in seal], ["1".zfill(64), "2".zfill(64)])
        checked = json.loads((self.state / self.day / "verify/START.json").read_bytes())["inputs"]
        self.assertEqual(checked[0]["candidate_sha256"], "b" * 64)

    def test_dispatch_hours_do_not_release_all_games_at_dawn(self):
        self.pin["dispatch_hours"]=[7,11]
        self.assertEqual(self.tick()["status"],"collected")
        self.assertEqual(self.tick()["reason"],"next_collection")
        self.assertEqual(s.plan(self.at("10:59"))["reason"],"next_collection")
        self.assertEqual(s.plan(self.at("11:00"))["index"],2)

    def test_worker_preflight_accepts_all_reserved_stages(self):
        import worker
        def run(cmd, folder, deadline):
            job = json.loads((folder / "START.json").read_bytes())
            args = SimpleNamespace(action=cmd[3], day=cmd[5], deadline=float(cmd[-1]),
                                   index=int(cmd[-3]) if cmd[3] == "collect" else None)
            self.assertEqual(worker.job_inputs(args, self.pin), job["inputs"])
            self.assertTrue(job["unattended"])
            return self.worker(cmd, folder, deadline)
        self.state.mkdir()
        s.save(self.state / "ENABLED.json", s.approval(self.pin))
        self.assertEqual(self.tick(worker=run, unattended=True)["status"], "collected")
        self.now = self.at("22:00")
        self.assertEqual(self.tick(worker=run, unattended=True)["status"], "verified")
        self.assertEqual(self.calls, ["collect", "train", "verify"])

    def test_resume_only_new_verification_stage_after_recorded_train(self):
        self.tick()
        self.now = self.at("23:00")
        with patch.object(s, "supervise", side_effect=self.worker):
            self.assertEqual(s.execute(s.plan(self.now))["status"], "trained")
        self.assertEqual(self.tick()["status"], "verified")
        self.assertEqual(self.calls, ["collect", "train", "verify"])

    def test_no_eligible_night_does_not_load_verify_or_retry(self):
        self.tick()
        self.now = self.at("22:20")
        self.responses["train"] = "no_eligible"
        self.assertEqual(self.tick()["status"], "no_eligible")
        self.assertEqual(self.tick()["status"], "closed")
        self.assertEqual(self.calls, ["collect", "train"])

    def test_skip_interrupted_and_failed_work(self):
        self.responses["collect"] = "skipped"
        self.tick()
        self.assertEqual(s.plan(self.at("22:00"))["reason"], "no_collected_groups")
        self.assertEqual(self.tick(worker=lambda *args: 42)["status"], "failed")
        stop = self.state / "STOP.json"
        original = stop.read_bytes()
        self.assertEqual(json.loads(original)["status"], "failed")
        self.assertEqual(self.tick()["status"], "review")
        self.now = self.at("22:00")
        self.assertEqual(self.tick()["status"], "review")
        (self.state / self.day / "group-0002/RECEIPT.json").unlink()
        self.assertEqual(self.tick()["status"], "review")
        self.assertEqual(self.calls, ["collect"])
        self.now = self.at("09:00", "2026-12-15")
        self.assertEqual(self.tick()["reason"], "STOP.json")
        self.assertEqual(original, stop.read_bytes())

    def test_pending_receipt_is_not_retried_or_bypassed(self):
        (self.state / self.day / "group-0001").mkdir(parents=True)
        self.assertEqual(self.tick()["status"], "review")
        self.assertTrue((self.state / "STOP.json").is_file())
        self.assertFalse(self.calls)

    def test_changed_policy_or_worker_output_stops_handoff(self):
        self.tick()
        self.now = self.at("22:00")
        self.pin["policy_id"] = "other"
        self.assertEqual(self.tick()["status"], "review")
        self.pin["policy_id"] = "adapter"
        (self.state / self.day / "group-0001/stdout.log").write_text('{"status":"skipped"}')
        self.assertEqual(self.tick()["status"], "review")
        self.assertEqual(self.calls, ["collect"])

    def test_no_duplicate_claims_or_launch_outside_original_window(self):
        self.assertEqual(self.tick(locked=False)["status"], "busy")
        self.owner.write_text("owned")
        self.assertEqual(self.tick()["status"], "busy")
        self.assertEqual(self.owner.read_text(), "owned")
        self.owner.unlink()
        job = s.plan(self.now)
        self.tick()
        with self.assertRaises(FileExistsError):
            s.execute(job)
        self.now = self.at("22:10")
        with self.assertRaises(RuntimeError):
            s.execute(job)
        self.assertEqual(self.calls, ["collect"])

    def test_legacy_and_foreign_locks_defer_without_a_reservation(self):
        for path in (*s.LEGACY_LOCKS, *s.qualify.FOREIGN_LOCKS):
            path.write_bytes(b"external")
            self.assertEqual(self.tick()["status"], "busy")
            self.assertEqual(path.read_bytes(), b"external")
            path.unlink()
        self.preflight.return_value = "process_list_unavailable"
        self.assertEqual(self.tick()["status"], "busy")
        self.assertFalse(self.state.exists())
        self.preflight.return_value = None
        self.preflight.side_effect = lambda: self.owner.touch()
        self.assertEqual(self.tick()["status"], "busy")
        self.assertFalse(self.state.exists())
        self.assertTrue(self.owner.is_file())

    def test_foreign_lock_after_training_defers_only_new_verifier(self):
        self.tick()
        self.now = self.at("22:00")
        def yield_owner(argv, folder, deadline):
            result = self.worker(argv, folder, deadline)
            self.owner.write_text("other")
            return result
        self.assertEqual(self.tick(worker=yield_owner)["pending"], "verify")
        self.assertEqual(self.owner.read_text(), "other")
        self.owner.unlink()
        self.assertEqual(self.tick()["status"], "verified")
        self.assertEqual(self.calls, ["collect", "train", "verify"])

    def test_unattended_requires_local_opt_in_pinned_to_current_policy(self):
        self.assertEqual(self.tick(unattended=True)["reason"], "unattended_disabled")
        stream = io.StringIO()
        with redirect_stdout(stream):
            self.assertEqual(s.main(["opt-in"]), 0)
        self.assertFalse(self.state.exists())
        self.state.mkdir()
        marker = self.state / "ENABLED.json"
        marker.write_text("{}")
        self.assertEqual(self.tick(unattended=True)["status"], "idle")
        marker.write_text(stream.getvalue())
        self.assertEqual(self.tick(unattended=True)["status"], "collected")
        self.pin["policy_id"] = "another"
        self.assertEqual(self.tick(unattended=True)["status"], "idle")
        self.assertFalse((self.state / "STOP.json").exists())
        marker.unlink()
        self.assertEqual(self.tick(unattended=True)["status"], "idle")
        self.assertEqual(self.calls, ["collect"])

    def test_malformed_verification_is_not_success(self):
        self.tick()
        self.now = self.at("22:00")
        self.responses["verify"] = "trained"
        self.assertEqual(self.tick()["status"], "failed")
        self.assertEqual(self.tick()["status"], "review")
        self.assertEqual(self.calls, ["collect", "train", "verify"])

    def test_other_candidate_cannot_pass_verification(self):
        self.tick()
        self.now = self.at("22:00")
        self.verified_hash = "c" * 64
        self.assertEqual(self.tick()["status"], "failed")
        self.assertEqual(self.tick()["status"], "review")

    def test_no_sealing_incomplete_receipts(self):
        for reply in [{"status":"collected"}, {"status":"collected","eligible":True,"group_sha256":"bad"},
                      {"status":"collected","group_sha256":"f"*64,"eligible":1}]:
            with self.assertRaises((KeyError, ValueError)):
                s.handoff("collect", reply, [])

    def test_deadline_overrun_cannot_publish_a_success(self):
        def overrun(argv, path, deadline):
            self.worker(argv, path, deadline)
            self.now = deadline + 1
            return 0
        self.assertEqual(self.tick(worker=overrun)["status"], "failed")
        self.assertEqual(self.tick()["status"], "review")

    def test_worker_terminated_only_after_its_own_deadline(self):
        child = Mock()
        child.poll.return_value = None
        child.wait.side_effect = [subprocess.TimeoutExpired("worker", 60), -9]
        with patch.object(s.subprocess, "Popen", return_value=child), \
                patch.object(s.time, "time", side_effect=[0, 8]):
            with self.assertRaises(TimeoutError):
                s.supervise(["worker"], self.tmp, 5)
        child.terminate.assert_called_once()
        self.assertEqual(child.wait.call_args_list[0].kwargs["timeout"], 60)
        child.kill.assert_called_once()

    def test_cooperative_exit_keeps_other_locks_and_avoids_kill(self):
        child = Mock()
        child.poll.return_value = None
        self.owner.write_bytes(b"unclaimed")
        with patch.object(s.subprocess, "Popen", return_value=child), \
                patch.object(s.time, "time", side_effect=[0, 8]):
            with self.assertRaises(TimeoutError):
                s.supervise(["worker"], self.tmp, 5)
        child.terminate.assert_called_once()
        child.wait.assert_called_once_with(timeout=60)
        child.kill.assert_not_called()
        self.assertEqual(self.owner.read_bytes(), b"unclaimed")

    def test_readonly_cli_and_launch_agent(self):
        buff = io.StringIO()
        with redirect_stdout(buff):
            self.assertEqual(s.main(["dry-run", "--at", "2026-12-14T13:10:00+00:00"]), 0)
        self.assertEqual(json.loads(buff.getvalue())["would_run"][3], "collect")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            s.main(["tick", "--at", "2026-12-14T10:00"])
        agent = plistlib.loads(s.agent_plist())
        self.assertEqual(agent["StartInterval"], 300)
        self.assertEqual(agent["ProgramArguments"],
                         [sys.executable, "-B", str(s.HERE/"schedule.py"), "tick", "--unattended"])
        self.assertFalse(self.state.exists())

    @unittest.skipIf(sys.platform == "win32", "Advisory lock is only used on the Mac")
    def test_real_kernel_lock_excludes_reentry_and_releases(self):
        with s.scheduler_lock() as first, s.scheduler_lock() as second:
            self.assertTrue(first)
            self.assertFalse(second)
        with s.scheduler_lock() as again:
            self.assertTrue(again)


if __name__ == "__main__":
    unittest.main()
