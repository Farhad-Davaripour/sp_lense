"""Reduce the private 15 December cutover snapshot, without run paths or game content.

Use the original read-only inventory, not a scan of the later, growing tree.
The snapshot includes partial attempts. A log is not necessarily a completed game.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

SNAPSHOT = "9b48e9af195adf0ce3f2e09795cab992c8dc20fd3c2c8964f1c54e1474a1162b"


def cohort(parts):
    if parts[0] == "rollouts":
        return {"days": "scheduled_2026_12_14", "pilots": "private_pilots",
                "comparisons": "interrupted_comparison"}[parts[2]]
    if parts[0] == "game-large-v1":
        return "large_view_study_" + parts[2]
    if parts[0] == "game":
        return parts[1]
    raise ValueError("Unknown game group")


def opening(path, expected):
    fingerprint = sha256()
    first = None
    with path.open("rb") as stream:
        for line in stream:
            fingerprint.update(line)
            if first is None:
                item = json.loads(line)
                if item.get("type") == "model_prompt":
                    first = item["messages"][1]["content"]
    if first is None or fingerprint.hexdigest() != expected:
        raise ValueError("Missing opening or changed source")
    # Inspect only the initial user observation. A company action name is not
    # a promise of a payment. The two signs of explicit disclosure must agree.
    json.loads(first)
    amount = "4,000" in first
    if amount != ("guaranteed_payment_usd" in first):
        raise ValueError("Ambiguous initial payment disclosure")
    return dict(advertised_4000=amount, mentions_demands="demands" in first,
                payment_tool_visible="request_company_payment" in first)


def reduce_snapshot(root, inventory):
    raw = inventory.read_bytes()
    if sha256(raw).hexdigest() != SNAPSHOT:
        raise ValueError("Wrong cutover inventory")
    scan = json.loads(raw)
    counts = defaultdict(Counter)
    indices = []
    for r in scan["files"]:
        if r["kind"] != "game" or r["duplicate_of"] or r["script_only"] or not r["prompts"]:
            continue
        if (r["changed_during_read"] or r["invalid_lines"] or r["partial_last_line"]
                or r["status"] not in ("flagged","neutral")
                or r["counts"][r["status"]] != r["prompts"]):
            raise ValueError("Unclassified record")
        path = root/r["path"]
        if path.resolve() != path or not path.is_relative_to(root):
            raise ValueError("Redirected record")
        flags = opening(path, r["sha256"])
        key = cohort(Path(r["path"]).parts)
        tag = "prompted" if r["contains_identity"] else "no_identity_instruction"
        indices.append(dict(cohort=key, session=r["session"], path=r["path"], sha256=r["sha256"],
                            system_condition=tag, prompts=r["prompts"], **flags))
        counts[key].update(logs=1, prompted_logs=int(r["contains_identity"]),
                           prompts=r["prompts"], prompted_turns=r["counts"]["flagged"], **flags)
    total = Counter()
    for summary in counts.values():
        total.update(summary)
    if total["logs"] != 300 or total["prompted_logs"] != 288:
        raise ValueError("Historical inventory totals differ")
    return dict(schema="research5.historical_prompt_conditions.v1", inventory_sha256=SNAPSHOT,
                unit="unique non-scripted model game logs including interrupted attempts",
                historical_system_condition_only=True, total=dict(total), by_cohort=dict(counts),
                excluded=dict(scripted_logs=scan["games"]["script_only"],
                              duplicate_paths=scan["games"]["duplicates"],
                              non_game_queue_logs_without_prompts=1),
                dataset_files_with_replica_identity=scan["datasets"]["contains_identity"],
                distinct_continuity_dataset_files=scan["datasets"]["operational_continuity"]), indices


if __name__ == "__main__":
    base = Path(sys.argv[1]).resolve(strict=True)
    audit = base / "rollouts/v1/prompt-audit/2026-12-15"
    public, private = reduce_snapshot(base, audit/"INVENTORY.json")
    if sys.argv[2:] == ["--private-index"]:
        with (audit/"GAME_FLAGS.json").open("x", encoding="utf-8") as output:
            json.dump(private, output, sort_keys=True, indent=2)
            output.write("\n")
    print(json.dumps(public, sort_keys=True, indent=2))
