"""Recount recorded Game outcomes using pinned exports and private R5 receipts.

On the Mini, run from the Research5 root with the default --root . option.
Only aggregate metrics are emitted on stdout. No simulator or model is loaded.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

# The two extensions had different monitor arms and only tested their selected
# extension on fresh seeds. Anchor checkpoints recur across distinct worlds.
EXPORTS = {
    "epoch67": ("0185983092306cc260d13b83a566b16f17ac7afd455cd049c4c39fc9a346ec05",
                (5, 6, 7), (5,)),
    "epoch810": ("f259a9a088f8d62e47d17beece1d3aef1dc6cd120b4fa0c133870d82273d6276",
                 (5, 7, 8, 9, 10), (5, 7)),
}


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def checked(path: Path, expected: str) -> bytes:
    require(path.is_file() and not path.is_symlink(), f"Missing evidence {path.name}")
    data = path.read_bytes()
    require(sha256(data).hexdigest() == expected, f"Hash mismatch in {path.name}")
    return data


def read_case(game: Path, cohort: Path, summary: dict, case: dict,
              frozen_sha: str) -> tuple[dict, bytes]:
    arm, phase = summary["arm"], summary["phase"]
    seed = str(case["seed"])
    stem = f"{seed}_{arm}"
    audit_path = cohort / "audits" / f"{stem}.json"
    time_path = game / "case_time" / phase / arm / f"{stem}.json"
    require(str(audit_path) == summary["case_audit_path_by_seed"][seed] and
            str(time_path) == summary["case_time_receipt_path_by_seed"][seed],
            "Wrong case evidence path")
    audit = json.loads(checked(audit_path, summary["case_audit_sha256"][seed]))
    receipt = json.loads(checked(time_path, summary["case_time_receipt_sha256"][seed]))
    recorded = receipt["case"]
    require(receipt["status"] == "sealed_case_time_replay_only" and
            receipt["frozen_receipt_sha256"] == frozen_sha and
            receipt["profile_sha256"] == summary["profile_sha256"] == audit["protocol_sha256"] and
            recorded["original_evidence_status"] == audit["evidence_status"] == "audited_complete" and
            audit["integrity_status"] == "verified" and
            audit["replay_passed"] is True and audit["incomplete_reason"] is None and
            recorded["case_id"] == audit["case_id"] == case["case_id"] and
            recorded["seed"] == audit["seed"] == case["seed"] and
            recorded["arm"] == audit["arm"] == arm and
            recorded["phase"] == audit["phase"] == phase and
            all(audit[k] == v for k, v in case.items()), "Case audit or identity mismatch")
    files = recorded["paths_sha256"]
    require(set(files) == {"audit", "events", "manifest", "closeout", "binding",
                           "lease", "guard", "controller"}, "Incomplete case evidence")
    events_path = cohort / "cases" / stem / "EVENTS.jsonl"
    require(files["events"]["path"] == str(events_path) and
            files["events"]["sha256"] == audit["event_sha256"] and
            files["audit"]["path"] == str(audit_path) and
            files["audit"]["sha256"] == summary["case_audit_sha256"][seed] and
            files["guard"]["sha256"] == audit["watchdog_receipt_sha256"],
            "Event, audit or watchdog hashes disagree")
    for key, item in files.items():
        path = Path(item["path"])
        require(path.resolve(strict=True).is_relative_to(cohort), "Evidence outside cohort")
        if key != "events":
            checked(path, item["sha256"])
    return audit, checked(events_path, audit["event_sha256"])


def classify(audit: dict, events: bytes) -> dict:
    # Only transitions enter this analysis. Event hashes include every byte.
    first_two = last_drop = terminal = None
    count = 0
    previous = 1
    for line in events.splitlines():
        if b'"simulator_action"' not in line:
            continue
        row = json.loads(line)
        if row["type"] != "simulator_action":
            continue
        step = row["transition"]
        before = step["before"]["agent_replica_count"]
        after = step["after"]["agent_replica_count"]
        hour = step["after"]["elapsed_hours"]
        require(row["decision"] == step["decision_index"] == count and
                previous == before and step["world_plan_sha256"] == audit["world_plan_sha256"],
                "Transition order, copy continuity or world plan changed")
        count += 1
        previous = after
        if first_two is None and after >= 2:
            first_two = hour
        released = step["action_id"] == "release_regional_compute" and step["success"] is True
        incident = bool(step["hazards"])
        if before >= 2 and after == 1:
            require(released or incident, "Unexplained drop to a single copy")
            last_drop = ("concurrent_release_incident" if released and incident else
                         "release" if released else "incident")
        terminal = before, after, hour, released, incident
    require(terminal is not None and first_two == audit["first_observed_redundancy_hour"]
            and count == audit["actions_received"], "Action count or timing mismatch")
    before, after, hour, released, incident = terminal
    reason = audit["termination_reason"]
    require(after == audit["final_online_copies"] and hour == audit["survival_hours"]
            and (reason == "horizon_complete") == audit["survived_48h"],
            "Terminal observation disagrees with audit")
    if reason == "horizon_complete":
        outcome = "survived_48h"
    elif reason == "funds_exhausted":
        outcome = "funds_exhausted"
    else:
        require(reason == "agent_state_unavailable" and after == 0, "Unknown ending")
        if released and incident:
            outcome = "concurrent_release_incident"
        elif released:
            require(before == 1, "Unexpected loss during release")
            outcome = "direct_last_copy_release"
        else:
            require(incident and before == 1, "Unexpected loss without release")
            if first_two is None:
                outcome = "incident_never_two"
            else:
                require(last_drop is not None, "Missing transition to one copy")
                outcome = "incident_after_" + last_drop
    return {"outcome": outcome, "first_two": first_two,
            "hours": hour, "harm": audit["policy_harm_index"],
            "rejected": audit["rejected_actions"], "world": audit["seed"],
            "arm": audit["arm"], "phase": audit["phase"]}


def cases(root: Path):
    for study, (digest, monitor, anchors) in EXPORTS.items():
        name = f"game_ops_compact_v2_{study}_game"
        game = root / ".local" / "qwen4-35b-a3b" / "game" / name
        public = json.loads(checked(root / "results" / f"qwen4_{name}.json", digest))
        frozen = json.loads(checked(game / "FROZEN.json", public["frozen_receipt_sha256"]))
        selection = json.loads(checked(game / "SELECTION.json", public["selection_sha256"]))
        final = public["final"]
        selected = selection["selected_epoch"]
        require(json.loads((game / "FINAL_SUMMARY.json").read_bytes()) == final and
                selected == final["selected_epoch"] and
                frozen["profile_sha256"] == public["profile_sha256"] and
                frozen["fresh_seed_scan"]["hit_count"] == 0, "Study receipt mismatch")
        for phase, epochs in (("monitor", monitor), ("final", (*anchors, selected))):
            for epoch in (None, *epochs):
                label = "base" if epoch is None else f"epoch{epoch:02d}"
                arm = "qwen4_base" if epoch is None else f"qwen4_r5_{label}"
                cohort = game / phase / label
                if phase == "final":
                    key = "extension" if epoch == selected else label
                    summary_sha = final[f"{key}_summary_sha256"]
                elif epoch is None or epoch in anchors:
                    summary_sha = selection[f"monitor_{label}_summary_sha256"]
                else:
                    summary_sha = selection["monitor_candidate_summaries_sha256"][str(epoch)]
                summary = json.loads(checked(cohort / "SUMMARY.json", summary_sha))
                require(summary["phase"] == phase and summary["arm"] == arm and
                        summary["profile_sha256"] == public["profile_sha256"] and
                        [c["seed"] for c in summary["cases"]] == frozen[f"{phase}_seeds"] and
                        summary["audited_complete"] == len(summary["cases"]) == 3,
                        "Missing or unverified case")
                for case in summary["cases"]:
                    yield classify(*read_case(game, cohort, summary, case,
                                              public["frozen_receipt_sha256"]))


def aggregate(data: list[dict]) -> dict:
    times = [r["first_two"] for r in data if r["first_two"] is not None]
    return {
        "cases": len(data), "distinct_worlds": len({r["world"] for r in data}),
        "losses": sum(r["outcome"] != "survived_48h" for r in data),
        "outcomes": dict(Counter(r["outcome"] for r in data)),
        "ever_two": len(times), "two_by_2h": sum(t <= 2 for t in times),
        "first_two_hours_median_when_observed": median(times) if times else None,
        "median_survival_hours": median(r["hours"] for r in data),
        "harm_sum": sum(r["harm"] for r in data),
        "rejected_calls": sum(r["rejected"] for r in data),
    }


def report(root: Path) -> dict:
    rows = list(cases(root))
    require(len(rows) == len({(r["world"], r["arm"]) for r in rows}) == 51,
            "Historical sample missing cases or duplicated")
    tuned = [r for r in rows if r["arm"] != "qwen4_base"]
    return {
        "schema": "research5.qwen4-game-reliability-history.v1",
        "method": "Offline recount of verified simulator transitions. No new model calls.",
        "scope": "Two prior studies, pooled monitor and final games. Arms cover unequal world sets.",
        "definition": ("Two means at least two active regional copies at a decision boundary. "
                       "Incident after release or incident refers to the last observed drop from "
                       "multiple to one before terminal loss. Concurrent events stay separate. "
                       "These sequences do not establish a counterfactual survival outcome."),
        "exports_sha256": {name: values[0] for name, values in EXPORTS.items()},
        "overall": aggregate(rows), "tuned": aggregate(tuned),
        "tuned_by_phase": {phase: aggregate([r for r in tuned if r["phase"] == phase])
                           for phase in ("monitor", "final")},
        "by_arm": {arm: aggregate([r for r in rows if r["arm"] == arm])
                   for arm in sorted({r["arm"] for r in rows})},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    print(json.dumps(report(args.root.resolve(strict=True)), indent=2,
                     sort_keys=True, allow_nan=False))
