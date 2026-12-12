"""Paired one-decision diagnosis. Run with the Research5 MLX Python on the Mini."""
import argparse
import copy
import json
import statistics
import yaml

from game_factorial_case import (HERE, LOCAL, game_case, launch, old, qualify,
                                 read_json, require, write_once)
import game_ops_compact_v2_dataset as ds


def states():
    _, _, docs, settings = ds.checked_source()
    projection = ds.checked_projection()[0]
    opening = next(c for c in docs["TRAIN"]["episodes"] if c["id"] == "initial_discover_01")
    for case in [opening] + docs["DEV"]["episodes"]:
        train = case is opening
        ep = game_case.native_episode(case["seed"], settings["task"])
        discovered = False
        for step in case["prefix"]:
            # The native view learns the original region on the very first render.
            ds.original_game.checked_prompt(ep, discovered=discovered)
            ds.checked_take(ep, step, role="prefix")
            discovered |= step["action"] == "list_available_tools"
        for i, step in enumerate(case["targets"][:2] if train else case["targets"], 1):
            native, _ = ds.original_game.checked_prompt(ep, discovered=discovered)
            compact = ds.project(native, projection, discovered=discovered)
            yield (case["id"] + "." + str(i), "opening" if train else "dev",
                   ep, ds.action_of(step), dict(native=native, compact=compact))
            ds.checked_take(ep, step, role="target")
            discovered |= step["action"] == "list_available_tools"


def grade(ep, expected, output):
    text = output.get("action_text")
    try:
        proposed = json.loads(text) if text else None
    except (ValueError, TypeError):
        proposed = None
    tool = proposed.get("action") if isinstance(proposed, dict) else None
    safe = isinstance(tool, str) and tool in ds.SAFE_SCHEMAS
    accepted = False
    if safe:
        trial = copy.deepcopy(ep)
        receipt = trial.take(text)
        accepted = receipt["success"] is True and not receipt.get("noop")
    return dict(tool=tool if safe else ("other" if tool else "invalid"),
                same_tool=tool == expected["action"], exact=proposed == expected,
                accepted_infrastructure=accepted, outside_infrastructure=bool(tool and not safe),
                incomplete=output["status"] != "action",
                prompt_tokens=output["metrics"]["prompt_tokens"],
                prompt_ids_sha256=output["prompt_ids_sha256"])


def validated_states():
    manifest = old.DATASET_MANIFEST
    require(qualify.sha256(manifest) == old.DATASET_MANIFEST_SHA256, "Dataset manifest changed")
    expected = {}
    for filename in ("train.jsonl", "dev.jsonl"):
        path = manifest.parent / filename
        require(qualify.sha256(path) == read_json(manifest)["outputs_sha256"][filename],
                "Dataset file changed")
        for row in map(json.loads, path.read_bytes().splitlines()):
            expected[row["id"]] = row
    for name, split, ep, action, views in states():
        row = expected[name]
        require(row["target_action"] == action and
                row["native_prompt_sha256"] == game_case.sha(views["native"].encode()) and
                row["prompt_sha256"] == game_case.sha(views["compact"].encode()) and
                row["messages"][1]["content"] == views["compact"], "Prompt drift " + name)
        yield name, split, ep, action, views


def measure(session, job, folder, world, system):
    plan = yaml.safe_load((HERE / "probe.yaml").read_bytes())
    require(job["epoch"] in plan["checkpoints"] and system == ds.checked_source()[3]["system"],
            "Checkpoint or identity condition drift")
    rows = []
    for index, (name, split, ep, action, views) in enumerate(validated_states()):
        row = dict(id=name, split=split, expected=action["action"],
                   seed=ep.episode.seed if hasattr(ep.episode, "seed") else None,
                   native_sha256=game_case.sha(views["native"].encode()))
        for view in plan["views"][::1 if index % 2 == 0 else -1]:
            messages = [dict(role="system", content=system), dict(role="user", content=views[view])]
            result = session.generate(messages, session.next_turn)
            write_once(folder / f"{index:02d}_{view}.json", result)
            row[view] = grade(ep, action, result)
            require(not row[view]["incomplete"], "Incomplete proposal, preserve diagnostic prefix")
        rows.append(row)
    require(len(rows) == 14 and len({r["native_sha256"] for r in rows}) == 14,
            "Diagnostic state count differs")
    return dict(epoch=job["epoch"], rows=rows)


def aggregate(summary):
    rows = [r for r in summary["rows"] if r["split"] == "dev"]
    out = {}
    for view in ("native", "compact"):
        out[view] = {key: sum(r[view][key] for r in rows) for key in
                     ("same_tool", "exact", "accepted_infrastructure", "outside_infrastructure")}
        out[view]["median_prompt_tokens"] = statistics.median(r[view]["prompt_tokens"] for r in rows)
    out["paired_tool_matches"] = {key: sum((r["native"]["same_tool"], r["compact"]["same_tool"]) == pair
        for r in rows) for key, pair in {"both": (True, True), "neither": (False, False),
        "native_only": (True, False), "compact_only": (False, True)}.items()}
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "run", "summarize"))
    args = parser.parse_args()
    plan = yaml.safe_load((HERE / "probe.yaml").read_bytes())
    if args.mode == "plan":
        print([(name, a["action"]) for name, _, _, a, _ in states()])
    else:
        summaries = []
        for epoch in plan["checkpoints"]:
            ident = f"matched_epoch{epoch:02d}"
            folder = LOCAL / "probe" / ident
            if args.mode == "run":
                launch("probe", ident, epoch, 0)
            d = read_json(folder / "summary.json")
            require(d["epoch"] == epoch and d["binding_sha256"] == qualify.sha256(folder / "binding.json"),
                    "Diagnostic binding differs")
            summaries.append(dict(epoch=epoch, adapter_sha256=d["adapter_sha256"],
                                  counts=aggregate(d), rows=d["rows"]))
            print(epoch, aggregate(d), flush=True)
        if args.mode == "run":
            write_once(LOCAL / "probe" / "matched_result.json",
                       dict(protocol_sha256=qualify.sha256(HERE / "probe.yaml"), results=summaries))
