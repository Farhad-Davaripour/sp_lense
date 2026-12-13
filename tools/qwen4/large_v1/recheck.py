"""Reverify the completed third epoch after a controller/worker exit race."""
from pathlib import Path
import argparse
import os
import subprocess

import resume
from resume import control, fit, study

STAGE = fit.PRIVATE / "controllers/rich-verify-epoch03"
FIRST = STAGE / "attempt_0001/RECEIPT.json"
SECOND = STAGE / "attempt_0002/RECEIPT.json"
ORIGINAL = fit.RUN / "epoch03/EPOCH_RELOAD_VERIFIED.json"
ARCHIVE = fit.PRIVATE / "recovery/epoch03_verify_exit"
FIRST_HASH = "801dc2053fae09780152b8ecced080ba2cf35647228cadb9f8da2d36c1544409"
PROOF_HASH = "0182ece35e0dbfb97d948586ed271ea30d5dadefa6d711048b5ad47bd112da8d"


def prepare():
    row = fit.read(FIRST)
    fit.require(fit.sha(FIRST) == FIRST_HASH and fit.sha(ORIGINAL) == PROOF_HASH
                and row["status"] == "failed" and row["error"] == "Unverified child identity"
                and row["exit_code"] == 0 and row["startup_identity_verified"]
                and row["child_owner_witnessed"] and row["owner"]["pid"] == row["child_pid"]
                and row["owner"]["uid"] == os.getuid() and row["mode"] == "verify"
                and row["epoch"] == 3 and row["profile"] == "rich"
                and row["signal_status"] == "identity_unverified_no_signal"
                and row["trainer_sha256"] == fit.sha(Path(fit.__file__))
                and row["controller_sha256"] == fit.sha(Path(control.__file__)),
                "Unexpected verifier receipt")
    for name in ("lease", "stdout", "stderr", "samples"):
        suffix = {"lease": "json", "samples": "jsonl"}.get(name, "log")
        fit.require(row[name + "_sha256"] == fit.sha(FIRST.parent / f"{name.upper()}.{suffix}"),
                    "Verifier evidence drift")
    resume.absent(row["parent_pid"])
    resume.absent(row["child_pid"])
    control.guard.check_no_competing_models()
    fit.require(not os.path.lexists(fit.adapter.MODEL_LOCK) and not SECOND.parent.exists()
                and not (study.game.PRIVATE / "monitor/epoch03").exists()
                and not (fit.RUN / "epoch04").exists(), "Study has progressed")
    fit.verified_candidate(3)
    ARCHIVE.mkdir(mode=0o700)
    ORIGINAL.rename(ARCHIVE / ORIGINAL.name)
    fit.write(ARCHIVE / "RECOVERY.json", dict(utc=fit.qualify.utc(), receipt=FIRST_HASH,
              previous_proof=PROOF_HASH, step=279, script_sha256=fit.sha(Path(__file__))))


class ExitChecks(resume.ProcessChecks):
    def verified_child(self, child, command):
        verified = super().verified_child(child, command)
        # During exit ps can lose argv just before poll observes the exit.
        # Never authorize a mismatched live process. Let the controller use
        # the real exit code if this child has just become waitable.
        if not verified and child.poll() is None:
            try:
                child.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                pass
        return verified


def stage(mode, profile, epoch):
    if (mode, profile, epoch) != ("verify", "rich", 3):
        return resume.resume_stage(mode, profile, epoch)
    if not SECOND.parent.exists():
        print("Rechecking epoch 3 in a fresh process without updates", flush=True)
        with resume.parent_checks():
            control.launch(mode, profile, epoch)
    receipt = fit.read(SECOND)
    fit.require(receipt["status"] == "child_exited" and receipt["exit_code"] == 0
                and receipt["startup_identity_verified"] and receipt["child_owner_witnessed"]
                and receipt["trainer_sha256"] == fit.sha(Path(fit.__file__))
                and receipt["controller_sha256"] == fit.sha(Path(control.__file__))
                and receipt["protocol_sha256"] == fit.PROTOCOL_SHA
                and (receipt["mode"], receipt["profile"], receipt["epoch"]) == (mode, profile, epoch)
                and receipt["attempt"] == 2, "Second verifier did not finish cleanly")
    fit.verified_candidate(3)
    for field in ("candidate_sha256", "adapter_sha256", "adam_step", "run_manifest_sha256"):
        fit.require(fit.read(ORIGINAL)[field] == fit.read(ARCHIVE / ORIGINAL.name)[field],
                    "Independent checkpoint reload differs")


def run():
    note = fit.read(ARCHIVE / "RECOVERY.json")
    prev = fit.read(resume.REVIEW / "RECOVERY.json")
    fit.require(note["receipt"] == FIRST_HASH == fit.sha(FIRST)
                and note["previous_proof"] == PROOF_HASH == fit.sha(ARCHIVE / ORIGINAL.name)
                and note["script_sha256"] == fit.sha(Path(__file__))
                and prev["script_sha256"] == fit.sha(Path(resume.__file__))
                and prev["failed_receipt"] == resume.FIRST_SHA == fit.sha(resume.FAILED)
                and prev["archived_owner"] == resume.LOCK_SHA == fit.sha(resume.REVIEW / "terminated_owner.json")
                and prev["predecessor"] == fit.sha(fit.RUN / "epoch01/CANDIDATE.json")
                and prev["preceding_monitor"] == fit.sha(study.game.PRIVATE / "monitor/epoch01/SUMMARY.json"),
                "Recovery evidence changed")
    resume.ProcessChecks = ExitChecks
    study.run("rich", stage_runner=stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run"))
    if parser.parse_args().mode == "prepare":
        prepare()
    else:
        run()
