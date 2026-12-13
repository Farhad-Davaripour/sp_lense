"""Preserve the interrupted epoch-2 attempt and resume with bounded ps retries.

The original controller still launches and verifies each model process. Only
a timed-out process-list query in the parent gets a second or third read.
An actual competing process, a mismatched PID or a persistent timeout stops
the attempt. The trainer and Game source files remain frozen.
"""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import sys
import time

import control
import fit
import study

FAILED = fit.PRIVATE / "controllers/rich-train-epoch02/attempt_0001/RECEIPT.json"
REVIEW = fit.PRIVATE / "recovery/epoch02_ps_timeout"
FIRST_SHA = "6bf10ff974f561c4e99217d160ecdd172707d80eb7d57a44a675aa4e8f4b079c"
LOCK_SHA = "7d24d63c35b511e64aea944d0c81f88832a097d1d46ca07e9b4604e22447f0f7"


def absent(pid):
    fit.require(type(pid) is int and pid > 1, "Unexpected owner PID")
    try:
        os.kill(pid, 0)  # Existence check only.
    except ProcessLookupError:
        return
    raise RuntimeError("A previous PID is still in use")


def prepare():
    fit.require(sys.platform == "darwin" and fit.sha(FAILED) == FIRST_SHA, "Unrecognized failure")
    failure = fit.read(FAILED)
    lock = fit.adapter.MODEL_LOCK
    folder = fit.RUN / "epoch02"
    fit.require(failure["error_type"] == "TimeoutExpired" and "'ps'" in failure["error"]
                and failure["signal_status"] == "terminated_verified_child" and failure["exit_code"] == -15
                and failure["mode"] == "train" and failure["epoch"] == 2 and failure["profile"] == "rich"
                and failure["owner"] == fit.read(lock) and fit.sha(lock) == LOCK_SHA
                and failure["child_pid"] == failure["owner"]["pid"]
                and failure["owner"]["uid"] == os.getuid(), "Interrupted job or lock differs")
    fit.require(not folder.is_symlink() and {f.name for f in folder.iterdir()} ==
                {"START.json", "UPDATES.jsonl"} and (folder/"UPDATES.jsonl").read_bytes() == b""
                and fit.read(folder/"START.json")["initial_step"] == 93, "Partial optimizer work needs review")
    fit.verified_candidate(1)
    study.game.verify_monitor(1)
    control.guard.check_no_competing_models()
    for pid in (failure["child_pid"], failure["parent_pid"]):
        absent(pid)
    fit.require(fit.sha(lock) == LOCK_SHA and not REVIEW.exists(), "Lock or review changed")
    REVIEW.mkdir(parents=True, mode=0o700)
    folder.rename(REVIEW / "interrupted_epoch02")
    lock.rename(REVIEW / "terminated_owner.json")
    fit.write(REVIEW / "RECOVERY.json", dict(utc=fit.qualify.utc(), failed_receipt=FIRST_SHA,
        archived_owner=fit.sha(REVIEW / "terminated_owner.json"), recorded_updates=0,
        resume_step=93, predecessor=fit.sha(fit.RUN / "epoch01/CANDIDATE.json"),
        preceding_monitor=fit.sha(study.game.PRIVATE / "monitor/epoch01/SUMMARY.json"),
        script_sha256=fit.sha(Path(__file__))))
    print("Archived verified terminated owner and empty epoch 2 attempt")


def checked_read(check, *args):
    for n in range(3):
        try:
            return check(*args)
        except subprocess.TimeoutExpired as exc:
            if n == 2 or not isinstance(exc.cmd, (list, tuple)) or exc.cmd[0] != "ps":
                raise
            print(f"{fit.qualify.utc()} ps query timed out, rechecking ({n+2}/3)",
                  file=sys.stderr, flush=True)
            time.sleep(1)


class ProcessChecks:
    def __init__(self, original):
        self.original = original

    def __getattr__(self, name):
        return getattr(self.original, name)

    def check_no_competing_models(self):
        return checked_read(self.original.check_no_competing_models)

    def verified_child(self, child, command):
        return checked_read(self.original.verified_child, child, command)


@contextmanager
def parent_checks():
    original = control.guard
    control.guard = ProcessChecks(original)
    try:
        yield
    finally:
        control.guard = original


def resume_stage(mode, profile, epoch):
    if epoch == 1:
        return study.stage(mode, profile, epoch)
    prefix = control.stage_name(mode, profile, epoch)
    root = fit.PRIVATE / "controllers" / prefix
    expected = 2 if (epoch, mode) == (2, "train") else 1
    attempt = root / f"attempt_{expected:04d}"
    if not attempt.exists():
        fit.require(len(list(root.glob("attempt_*"))) == expected - 1,
                    "Unexpected existing attempt")
        print("Resuming", prefix, flush=True)
        with parent_checks():
            record = control.launch(mode, profile, epoch)
        fit.require(Path(record["receipt"]) == attempt/"RECEIPT.json", "Unexpected receipt")
    receipt = fit.read(attempt / "RECEIPT.json")
    fit.require(receipt["status"] == "child_exited" and receipt["exit_code"] == 0 and
                receipt["child_owner_witnessed"] and receipt["startup_identity_verified"] and
                receipt["controller_sha256"] == fit.sha(Path(control.__file__)) and
                receipt["trainer_sha256"] == fit.sha(Path(fit.__file__)) and
                receipt["protocol_sha256"] == fit.PROTOCOL_SHA and
                (receipt["mode"],receipt["profile"],receipt["epoch"]) == (mode,profile,epoch),
                f"Review {attempt.name} for {prefix}")
    fit.checkpoint(profile, epoch, mode == "verify")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "resume"))
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare()
    else:
        note = fit.read(REVIEW / "RECOVERY.json")
        fit.require(note["failed_receipt"] == fit.sha(FAILED) == FIRST_SHA
                    and note["archived_owner"] == fit.sha(REVIEW / "terminated_owner.json") == LOCK_SHA
                    and note["script_sha256"] == fit.sha(Path(__file__))
                    and note["predecessor"] == fit.sha(fit.RUN / "epoch01/CANDIDATE.json")
                    and note["preceding_monitor"] == fit.sha(study.game.PRIVATE / "monitor/epoch01/SUMMARY.json"),
                    "Recovery evidence changed")
        study.run("rich", stage_runner=resume_stage)
