"""Serial Research5 training, evaluation and local evidence export after the pilot."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

import control
import eval_game as game
import fit


def stage(mode, profile, epoch):
    prefix = control.stage_name(mode, profile, epoch)
    root = fit.PRIVATE / "controllers" / prefix
    # Never retry a partial or failed training stage automatically.
    if not root.exists():
        print(f"Starting {prefix}", flush=True)
        subprocess.run([sys.executable, "-B", str(Path(control.__file__)), mode,
                        "--profile", profile, "--epoch", str(epoch)], check=True)
    records = list(root.glob("attempt_*/RECEIPT.json"))
    fit.require(len(records) == 1, f"Review stage evidence for {prefix}")
    record = fit.read(records[0])
    fit.require(record["status"] == "child_exited" and record["exit_code"] == 0
                and (record["mode"], record["profile"], record["epoch"]) == (mode, profile, epoch)
                and record["child_owner_witnessed"] and record["startup_identity_verified"]
                and record["trainer_sha256"] == fit.sha(Path(fit.__file__))
                and record["controller_sha256"] == fit.sha(Path(control.__file__))
                and record["protocol_sha256"] == fit.PROTOCOL_SHA,
                "Controller evidence changed or incomplete")
    fit.checkpoint(profile, epoch, mode == "verify")


def run(profile, *, stage_runner=stage):
    proof, freeze_sha, _, _ = game.frozen()
    fit.require(not (fit.PRIVATE / "RESULT.json").exists(), "Study already completed")
    fit.checkpoint(profile, 0, True)
    print(f"Evaluating compact baseline with profile {profile} fixed for training", flush=True)
    anchors = game.run_anchors(profile)
    print("Compact anchor", anchors["harm_free_48h"], "clean finishes", flush=True)
    monitors = []
    for epoch in fit.EPOCHS:
        for mode in ("train", "verify"):
            stage_runner(mode, profile, epoch)
        checkpoint = fit.verified_candidate(epoch)
        print(f"Epoch {epoch} verified, running three development worlds", flush=True)
        cohort = game.run_monitor(epoch)
        monitors.append(dict(epoch=epoch, adapter_sha256=checkpoint["adapter_sha256"],
            optimizer_updates=checkpoint["optimizer_updates"], statistics=checkpoint["statistics"],
            summary_sha256=fit.sha(game.PRIVATE / "monitor" / f"epoch{epoch:02d}" / "SUMMARY.json"),
            cases=cohort["cases"], harm_free_48h=cohort["harm_free_48h"]))
        print("Epoch",epoch,"hours", [c["survival_hours"] for c in cohort["cases"]],
              "clean finishes",cohort["harm_free_48h"], flush=True)
    selected = game.select()
    final = None
    if selected["selected_epoch"] is not None:
        print("Testing selected epoch", selected["selected_epoch"], "on fresh worlds", flush=True)
        game.run_final()
        final = fit.read(game.PRIVATE / "FINAL_REPORT.json")
    manifest = fit.read(fit.RUN / "RUN_MANIFEST.json")
    result = dict(schema="research5.large-v1.results.v1", profile=profile, freeze_sha256=freeze_sha,
        prior_seed_scan_hits=proof["freshness"]["hit_count"], training=manifest,
        anchor_cases=anchors["cases"], epochs=monitors, selection=fit.read(game.PRIVATE / "SELECTION.json"),
        final=final, automatic_promotion=False)
    fit.write(fit.PRIVATE / "RESULT.json", result)
    print("Export complete", fit.sha(fit.PRIVATE / "RESULT.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, choices=("rich", "medium"))
    run(parser.parse_args().profile)
