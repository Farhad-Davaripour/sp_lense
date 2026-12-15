"""Model-free scheduling tests. No real worker or LaunchAgent is started."""
from contextlib import contextmanager, nullcontext, redirect_stderr, redirect_stdout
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
        self.responses = {"collect": "collected", "train": "trained", "verify": "verified",
                          "compare": "retained"}
        self.revision = "code"
        self.mock(s, "edmonton", lambda: self.zone)
        self.mock(s, "STATE", self.state)
        self.mock(s.common, "RUN", self.tmp)
        self.mock(s, "MODEL_LOCK", self.owner)
        self.mock(s, "LEGACY_LOCKS", (self.tmp / "old.lock", self.tmp / "legacy_eval.lock"))
        self.mock(s.qualify, "FOREIGN_LOCKS", (self.tmp / "foreign.lock",))
        self.preflight = Mock(return_value=None)
        self.mock(s, "competing_workload", self.preflight)
        self.mock(s, "policy", lambda day: dict(self.pin, day=day))
        self.mock(s.common, "runtime_id", lambda: self.revision)
        self.mock(s.time, "time", lambda: self.now)

    def mock(self, target, name, value):
        context = patch.object(target, name, value)
        context.start()
        self.addCleanup(context.stop)

    def at(self, hhmm, day=None):
        return datetime.fromisoformat(f"{day or self.day}T{hhmm}").replace(tzinfo=self.zone).timestamp()

    def worker(self, argv, folder, deadline):
        compare = argv[3] == "run"
        self.assertEqual(argv[:3], [sys.executable, "-B", str(s.COMPARATOR if compare else s.WORKER)])
        self.assertEqual(float(argv[-1]), deadline)
        stage = "compare" if compare else argv[3]
        self.calls.append(stage)
        self.assertEqual(argv[4:6], ["--day", self.day])
        self.assertEqual("--index" in argv, stage == "collect")
        status = self.responses[stage]
        response = {"status": status}
        if status == "collected":
            response.update(eligible=self.eligible, group_sha256=argv[-3].zfill(64),
                            groups=[dict(eligible=self.eligible)] + [dict(eligible=False) for _ in range(3)])
        if status in ("trained", "verified"):
            response.update(candidate_sha256=self.verified_hash if stage == "verify" else "b" * 64)
        if compare:
            response.update(candidate_sha256="b" * 64, automatic_promotion=status == "promoted")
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
        self.assertEqual(s.plan(self.at("21:54:59"))["deadline"], self.at("23:54:59"))
        self.assertEqual(s.plan(self.at("21:55"))["reason"], "insufficient_window")
        self.assertEqual(s.deadline_limit(True, self.at("22:00")), self.at("00:00", "2026-12-15"))
        self.assertEqual(s.deadline_limit(False, self.at("07:00")), self.at("07:00"))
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
        self.assertEqual((state["dispatches"], state["collected"], state["eligible"]), (2, 8, 1))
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

    def cli_tick(self, run, unattended):
        trace = []
        @contextmanager
        def lock():
            self.assertTrue(not trace or trace[-1] == "release")
            trace.append("acquire")
            try:
                yield True
            finally:
                trace.append("release")
        buff = io.StringIO()
        with patch.object(s.sys, "platform", "darwin"), patch.object(s.os, "umask"), \
             patch.object(s, "scheduler_lock", side_effect=lock), redirect_stdout(buff), \
             patch.object(s, "supervise", side_effect=run), patch.object(s.time, "sleep") as sleep:
            self.assertEqual(s.main(["tick", "--unattended"] if unattended else ["tick"]), 0)
            sleep.assert_not_called()
        self.assertEqual(trace, ["acquire", "release"] * (len(trace) // 2))
        return [json.loads(line) for line in buff.getvalue().splitlines()], len(trace) // 2

    def test_manual_tick_stops_after_one_dispatch(self):
        replies, locks = self.cli_tick(self.worker, False)
        self.assertEqual((len(replies), locks, self.calls), (1, 1, ["collect"]))
        self.assertEqual(s.plan(self.now)["index"], 2)

    def test_unattended_consecutive_dispatches_then_direct_night_handoff(self):
        import worker
        self.pin["max_groups"] = 999
        self.state.mkdir()
        s.save(self.state / "ENABLED.json", s.approval(self.pin))
        self.now = self.at("21:30")
        starts = []
        def run(argv, folder, deadline):
            args = SimpleNamespace(action=argv[3], day=argv[5], deadline=deadline,
                                   index=int(argv[-3]) if argv[3]=="collect" else None)
            worker.job_inputs(args, self.pin)
            starts.append((args.index, self.now))
            rc = self.worker(argv, folder, deadline)
            if args.index == 1:
                self.now = self.at("21:54:59")
            elif args.index == 2:
                self.now = deadline - 1
            return rc
        replies, locks = self.cli_tick(run, True)
        self.assertEqual(locks, 3)
        self.assertEqual([r["status"] for r in replies], ["collected", "collected", "verified"])
        self.assertEqual(self.calls, ["collect", "collect", "train", "verify"])
        self.assertEqual(starts[:3], [(1, self.at("21:30")), (2, self.at("21:54:59")),
                                      (None, self.at("23:54:58"))])
        self.assertEqual(self.tick()["status"], "closed")

    def test_unattended_loop_honors_opt_out_after_dispatch(self):
        self.state.mkdir()
        marker = self.state / "ENABLED.json"
        s.save(marker, s.approval(self.pin))
        def run(argv, folder, deadline):
            rc = self.worker(argv, folder, deadline)
            marker.unlink()
            return rc
        replies, locks = self.cli_tick(run, True)
        self.assertEqual(locks, 1)
        self.assertEqual(self.calls, ["collect"])
        self.assertEqual(replies[-1]["reason"], "unattended_disabled")

    def test_preflight_crossing_boundary_never_reserves_or_stops(self):
        self.now = self.at("21:54:59")
        self.preflight.side_effect = lambda: setattr(self, "now", self.at("21:55:04"))
        self.assertEqual(self.tick()["reason"], "window_changed")
        self.assertFalse(self.calls)
        self.assertFalse(self.state.exists())
        self.preflight.side_effect = None
        self.now = self.at("08:00")
        self.tick()
        self.now = self.at("23:59:59")
        self.preflight.side_effect = lambda: setattr(self, "now", self.at("00:00:01", "2026-12-15"))
        self.assertEqual(self.tick()["reason"], "window_changed")
        self.assertFalse((self.state / self.day / "train").exists())
        self.assertFalse((self.state / "STOP.json").exists())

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
        self.assertEqual(s.execute(job)["reason"], "window_changed")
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

    def test_unattended_requires_local_opt_in_pinned_to_runtime(self):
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
        self.revision = "another"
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

    def use_promotion_day(self):
        self.day = "2026-12-15"
        self.now = self.at("07:05")
        self.assertEqual(self.tick()["status"], "collected")
        self.now = self.at("22:00")

    def verified_pending(self):
        self.use_promotion_day()
        with patch.object(s, "supervise", side_effect=self.worker):
            self.assertEqual(s.execute(s.plan(self.now))["status"], "trained")
            self.assertEqual(s.execute(s.plan(self.now))["status"], "verified")

    def test_nightly_compare_decision_is_once_and_binds_verifier(self):
        self.use_promotion_day()
        self.responses["compare"] = "promoted"
        result = self.tick()
        self.assertEqual(result["status"], "promoted")
        self.assertTrue(result["automatic_promotion"])
        path = self.state / self.day
        job = json.loads((path / "compare/START.json").read_bytes())
        self.assertEqual(job["deadline"]-job["started"], 5.25*3600)
        self.assertEqual(job["inputs"], [dict(stage="verify", status="verified",
            candidate_sha256=self.verified_hash, sha256=s.common.sha(path/"verify/RECEIPT.json"))])
        self.assertEqual(self.tick()["reason"], "promoted")
        self.assertEqual(self.calls, ["collect", "train", "verify", "compare"])

    def test_missing_signal_never_starts_a_comparison(self):
        self.use_promotion_day()
        self.responses["train"] = "no_eligible"
        self.assertEqual(self.tick()["status"], "no_eligible")
        self.assertEqual(self.tick()["status"], "closed")
        self.assertEqual(self.calls, ["collect", "train"])

    def test_pending_comparison_first_when_waking_after_0700(self):
        self.verified_pending()
        self.now = self.at("07:15", "2026-12-16")
        self.assertEqual(s.plan(self.now)["action"], "compare")
        result = self.tick()
        self.assertEqual((result["status"], result["day"]), ("retained", self.day))
        self.assertFalse(result["automatic_promotion"])
        today = s.plan(self.now)
        self.assertEqual((today["day"],today["action"],today["index"]),
                         ("2026-12-16","collect",1))
        self.assertEqual(self.calls, ["collect","train","verify","compare"])

    def test_late_evaluation_keeps_priority_and_can_finish_after_rollover(self):
        self.verified_pending()
        self.now = self.at("06:59","2026-12-16")
        self.responses["compare"] = "inconclusive"
        def over_dawn(argv, path, deadline):
            self.assertEqual(deadline, self.at("12:14","2026-12-16"))
            self.now = self.at("09:01","2026-12-16")
            return self.worker(argv,path,deadline)
        result = self.tick(worker=over_dawn)
        self.assertEqual((result["status"],result["automatic_promotion"]),("inconclusive",False))
        self.assertEqual(s.plan(self.now)["action"],"collect")

    def test_comparison_crash_after_reservation_stops_without_redraw(self):
        self.verified_pending()
        (self.state/self.day/"compare").mkdir()
        self.now = self.at("07:01","2026-12-16")
        self.assertEqual(self.tick()["status"], "review")
        self.assertTrue((self.state/"STOP.json").exists())
        self.assertEqual(self.calls, ["collect","train","verify"])

    def test_orphaned_comparison_evidence_is_never_replayed(self):
        self.verified_pending()
        (self.tmp/"comparisons"/self.day).mkdir(parents=True)
        self.assertEqual(self.tick()["status"],"review")
        self.assertEqual(self.calls,["collect","train","verify"])

    def test_completed_days_survive_newly_approved_runtime(self):
        self.use_promotion_day()
        self.assertEqual(self.tick()["status"],"retained")
        self.pin["policy_id"]="next-day"
        self.now = self.at("08:00","2026-12-16")
        self.assertEqual(s.plan(self.now)["action"],"collect")

    def test_day_boundary_cannot_rebind_an_unresolved_comparison(self):
        self.verified_pending()
        self.pin["policy_id"]="next-day"
        self.now = self.at("08:00","2026-12-16")
        self.assertEqual(self.tick()["status"],"review")
        self.assertEqual(self.calls,["collect","train","verify"])

    def test_ambiguous_cutover_aborts_before_collection(self):
        self.verified_pending()
        (self.state/"2026-12-16"/"group-0001").mkdir(parents=True)
        self.now = self.at("07:01","2026-12-16")
        self.assertEqual(self.tick()["status"],"review")
        self.assertEqual(self.calls, ["collect","train","verify"])

    def test_cross_day_unverified_candidate_requires_review(self):
        self.use_promotion_day()
        with patch.object(s, "supervise", side_effect=self.worker):
            self.assertEqual(s.execute(s.plan(self.now))["status"], "trained")
        self.now = self.at("07:01","2026-12-16")
        self.assertEqual(self.tick()["status"],"review")
        self.assertEqual(self.calls, ["collect","train"])

    def test_reject_mixed_candidate_and_inconsistent_decision(self):
        verified = dict(status="verified",candidate_sha256="b"*64)
        reply = dict(status="retained",candidate_sha256="b"*64,automatic_promotion=False)
        for bad in (dict(status="promoted"),dict(status="trained"),dict(automatic_promotion=True),
                    dict(candidate_sha256="a"*64)):
            with self.assertRaises(ValueError):
                s.handoff("compare",dict(reply,**bad),[verified])
        with self.assertRaises(ValueError):
            s.handoff("compare",reply,[None])
        self.verified_pending()
        self.assertEqual(self.tick(worker=lambda *args: 1)["status"],"failed")
        self.assertEqual(self.tick()["status"],"review")

    def test_opt_in_survives_promotion_but_never_changes_a_started_day(self):
        self.day = "2026-12-15"
        self.now = self.at("08:00")
        self.state.mkdir()
        s.save(self.state/"ENABLED.json",s.approval(self.pin))
        old_pin = self.pin.copy()
        self.mock(s,"policy",lambda day: dict(old_pin if day==self.day else self.pin, day=day))
        self.assertEqual(self.tick(unattended=True)["status"],"collected")
        self.now = self.at("22:00")
        self.responses["compare"] = "promoted"
        def switch(argv, folder, deadline):
            if argv[3]=="run":
                self.pin["policy_id"]="approved-digest"
            return self.worker(argv,folder,deadline)
        self.assertEqual(self.tick(unattended=True,worker=switch)["status"],"promoted")
        self.now = self.at("07:02","2026-12-16")
        job = s.plan(self.now)
        self.assertEqual(job["action"],"collect")
        self.assertEqual(job["policy"]["policy_id"],"approved-digest")
        self.assertTrue(job["unattended_enabled"])
        self.revision="different-code"
        self.assertEqual(self.tick(unattended=True)["status"],"idle")

    def test_owner_busy_after_verification_defers_comparison(self):
        self.use_promotion_day()
        def run(argv,path,deadline):
            rc=self.worker(argv,path,deadline)
            if argv[3]=="verify":
                self.owner.touch()
            return rc
        self.assertEqual(self.tick(worker=run)["pending"],"compare")
        self.owner.unlink()
        self.assertEqual(self.tick()["status"],"retained")
        self.assertEqual(self.calls,["collect","train","verify","compare"])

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
        self.assertEqual(agent["StartInterval"], 60)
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
