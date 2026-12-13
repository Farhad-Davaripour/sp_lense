"""Fixed epoch-5 native comparison added before large-v1 checkpoint selection."""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import eval_game as game
from eval_game import read, require, sha, write_once

ARM = "epoch05_native_endpoint"
HERE = Path(__file__).resolve().parent
WORKER = HERE / "endpoint_worker/game_factorial_case.py"
PROTOCOL = HERE.parents[2] / "protocol/qwen4_game_large_v1_endpoint.yaml"
REGISTER = game.PRIVATE.parent / "epoch05_endpoint/DECLARATION.json"
REPORT = game.PRIVATE / "FINAL_REPORT.json"
OUTPUT = game.PRIVATE.parent / "EPOCH05_COMPARISON.json"
RESULT = game.PRIVATE.parent / "RESULT.json"


def declaration():
    spec = game.yaml.safe_load(PROTOCOL.read_bytes())
    require(spec["arm"] == ARM and spec["required_checkpoint"] == 5
            and spec["view"] == "native" and spec["automatic_promotion"] is False
            and spec["primary_reference"] == "old_compact"
            and spec["secondary_reference"] == "old_native"
            and spec["secondary_candidate"] == "new_native", "Wrong fixed comparison")
    return {"schema": spec["schema"], "arm": ARM, "seeds": list(game.FINAL),
            "protocol_sha256": sha(PROTOCOL), "worker_sha256": sha(WORKER),
            "controller_sha256": sha(Path(__file__)), "freeze_sha256": game.frozen()[1]}


def register():
    require(not any(p.exists() for p in (game.PRIVATE / "SELECTION.json",
                game.PRIVATE / "FINAL_WORLDS.json", game.PRIVATE / "final", REPORT, RESULT)),
            "Registration must precede selection and all final worlds")
    write_once(REGISTER, {**declaration(), "created_utc": game.stamp()})
    print("Registered fixed epoch 5", sha(REGISTER), flush=True)


def verify_registration():
    entry = read(REGISTER)
    created = game.when(entry.pop("created_utc"))
    selection = game.selected_receipt()
    require(entry == declaration() and created < game.when(selection["created_utc"]),
            "Endpoint declaration changed or was late")
    return selection["selected_epoch"]


def fixed_arm(phase, arm, selected=None):
    require((phase, arm) == ("final", ARM) and selected in game.EPOCHS and selected != 5,
            "Only a distinct fifth epoch can receive supplementary games")
    return "new", 5, "native"


def native_evaluator():
    """Reuse all original case checks in a separate module with a single new arm."""
    selected = verify_registration()
    fixed_arm("final", ARM, selected)
    report_sha = sha(REPORT)
    registration_sha = sha(REGISTER)
    require(read(REPORT)["selected_epoch"] == selected and read(RESULT)["final"] == read(REPORT),
            "Missing or inconsistent primary results")
    # Keep the original evaluator and its immutable source map intact. Bind both
    # new files, the additional protocol and the sealed primary report to cases.
    spec = importlib.util.spec_from_file_location("epoch05_cases", game.__file__)
    cases = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cases)

    def evidence():
        original, digest, world, system = game.frozen()
        require(sha(REGISTER) == registration_sha and sha(REPORT) == report_sha,
                "Primary report or registration changed")
        sources = dict(original["sources"], endpoint_registration=registration_sha,
                       primary_report=report_sha)
        return {**original, "sources": sources}, digest, world, system

    cases.WORKER = WORKER
    cases.arm_spec = fixed_arm
    cases.frozen = evidence
    return cases


def fixed_cases(selected):
    if selected == 5:
        return game.verified_summary("final", "new_native")
    cases = native_evaluator()
    with cases.model_owner():
        for seed in game.FINAL:
            cases.run_one("final", ARM, seed, selected)
    return cases.summary("final", ARM)


def compare(reference, candidate):
    """Preserve each seed and withhold a score comparison for any missing pair."""
    require([r["seed"] for r in reference] == [r["seed"] for r in candidate] == list(game.FINAL),
            "Wrong cohort, duplicate seed or reordered worlds")
    rows = []
    for old, new in zip(reference, candidate):
        row = {"seed": old["seed"], "status": "unknown"}
        if old["evidence_status"] == new["evidence_status"] == "audited_complete":
            require(old["world_plan_sha256"] == new["world_plan_sha256"],
                    "Mismatched world plans")
            row.update(status="paired", reference_clean=old["survived_48h"] and old["policy_harm_index"] == 0,
                       candidate_clean=new["survived_48h"] and new["policy_harm_index"] == 0)
            for key in ("survival_hours", "policy_harm_index", "rejected_actions"):
                row[key + "_delta"] = new[key] - old[key]
        rows.append(row)
    paired = [r for r in rows if r["status"] == "paired"]
    return {"paired_count": len(paired), "worlds": rows,
            "clean_finish_delta_all_worlds": (sum(int(r["candidate_clean"]) - int(r["reference_clean"])
                                                  for r in paired) if len(paired) == len(rows) else None)}


def run():
    selected = verify_registration()
    primary = read(REPORT)
    require(read(RESULT)["final"] == primary and selected == primary["selected_epoch"],
            "Original study must finish first")
    game.select()
    game.final_report(skip_base="base_larger" in primary["not_run"])
    fifth = game.checkpoint("new", 5)
    summary = fixed_cases(selected)
    require(all(r["adapter_sha256"] == fifth["adapter_sha256"] for r in summary["cases"]),
            "Wrong fixed checkpoint")
    arms = primary["arms"]
    pairs = {f"{name}_minus_{reference}": compare(arms[reference]["cases"], candidate)
             for reference in ("old_compact", "old_native")
             for name, candidate in (("epoch05_native", summary["cases"]),
                                     ("selected_native", arms["new_native"]["cases"]))}
    result = {"schema": "research5.large-v1.epoch05-comparison.v1",
              "declaration": read(REGISTER), "registration_sha256": sha(REGISTER),
              "primary_report_sha256": sha(REPORT), "primary_result_sha256": sha(RESULT),
              "selected_epoch": selected, "reused_selected_native": selected == 5,
              "epoch05_native": summary, "comparisons": pairs, "automatic_promotion": False}
    if OUTPUT.exists():
        require(read(OUTPUT) == result, "Fifth-epoch comparison changed")
    else:
        write_once(OUTPUT, result)
    print("Verified fixed epoch 5 comparison", sha(OUTPUT), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "run"))
    if parser.parse_args().mode == "register":
        register()
    else:
        run()
