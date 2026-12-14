"""Bind nightly routing traces to the exact, ordered daytime inference batches.

Only selected training turns receive route files. Peers reproduce the original
batch shape during verification, never contribute gradients to the target, and
leave no token or message content in the route manifest.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import collector
from common import digest, read, require, sha, write
import trainer


def _dispatch(folder, cfg):
    import worker

    collector._check_path(folder, folder.name, cfg)
    i = (int(folder.name[-4:]) - 1) // cfg["pairs_per_dispatch"] + 1
    expected = worker.entries(folder.parent.parent, cfg, i)
    require(any(folder == path for path, _, _ in expected), "Unknown dispatch path")
    return expected


def _selection(group, cfg):
    # Sampling is with replacement. Preserve draw multiplicity but capture
    # exactly once per distinct member/turn, without changing trainer weights.
    draws = []
    chosen = {}
    for turn, meta in trainer.selected_draws([group], cfg):
        key = (meta["member"], meta["turn"])
        require("_routing" not in turn, "Pre-attached routing evidence")
        draws.append(list(key))
        chosen[key] = turn
    return draws, chosen


def _scenes(entries, cfg, needed):
    """Read member logs once, retaining just the requested synchronous rounds."""
    rounds = {step: [] for step in needed}
    peers = []
    for folder, gid, seed in entries:
        collector._check_path(folder, gid, cfg)
        summary = read(folder / "GROUP.json")
        start = folder / "START.json"
        require(summary["group_id"] == gid and summary["seed"] == seed
                and summary["config_sha256"] == digest(cfg)
                and summary["policy_id"] == cfg["policy_id"]
                and summary["partition"] == "train" and summary["public"] is False
                and summary["replay_passed"] and len(summary["members"]) == cfg["group_size"]
                and start.is_file() and not start.is_symlink()
                and sha(start) == summary["start_sha256"], "Wrong dispatch member evidence")
        group_hash = sha(folder / "GROUP.json")
        peers.append(dict(group_id=gid, group_sha256=group_hash))
        for index, member in enumerate(summary["members"]):
            path = collector._event_path(folder, index)
            require(path.is_file() and not path.is_symlink() and member["member"] == index,
                    "Missing or reordered batch peer")
            h = hashlib.sha256()
            pending, count = None, 0
            with path.open("rb") as stream:
                for line in stream:
                    h.update(line)
                    event = json.loads(line)
                    if event["type"] == "model_prompt":
                        require(pending is None and event["decision"] == count, "Unexpected prompt")
                        pending = event["messages"]
                    elif event["type"] == "model_result":
                        row = event["result"]
                        require(pending is not None and event["decision"] == row["turn_index"] == count
                                and row["case_id"] == collector._case_id(summary, index)
                                and row["rng_seed"] == collector._turn_seed(summary, cfg, index, count),
                                "Peer identity, sequence or sampling seed differs")
                        if count in rounds:
                            rounds[count].append(((gid, index), (pending, row["rng_seed"]), row))
                        count += 1
                        pending = None
            require(count == member["model_requests"] and h.hexdigest() == member["event_sha256"],
                    "Changed member log")
    return peers, rounds


def _manifest(folder, group, cfg, selection, evidence, capture=None):
    peers, rounds = evidence
    draws, chosen = selection
    gid = group["group_id"]
    require(folder.name == gid and group["group_sha256"] == sha(folder / "GROUP.json"),
            "Group seal changed")
    traces, bindings = [], []
    for (member, turn_index), turn in chosen.items():
        scene = rounds[turn_index]
        identities = [identity for identity, _, _ in scene]
        require((gid, member) in identities, "Selected member absent from active batch")
        target = identities.index((gid, member))
        requests = [request for _, request, _ in scene]
        recorded = [row for _, _, row in scene]
        require(all(recorded[target][key] == turn[key]
                    for key in ("prompt_ids", "generated_token_ids", "logprobs")),
                "Selected turn differs from original request")
        path = folder / f"route_{member:04d}_{turn_index:04d}.npz"
        entry = dict(member=member, turn=turn_index, turn_sha256=digest(turn),
                     batch_sha256=digest(scene), width=len(scene), target=target, name=path.name)
        if capture is not None:
            require(not path.exists() and not path.is_symlink(), "Routing file already exists")
            capture(requests, recorded, target, path)
        require(path.is_file() and path.resolve() == path and path.stat().st_size > 0,
                "Missing or redirected routing file")
        entry["sha256"] = sha(path)
        traces.append(entry)
        bindings.append((turn, dict(path=str(path), sha256=entry["sha256"])))
    receipt = dict(schema="research5.rollouts.routes.v1", group_id=gid,
                   group_sha256=group["group_sha256"], config_sha256=digest(cfg),
                   policy_id=cfg["policy_id"], peers=peers, draws=draws, traces=traces)
    return receipt, bindings


def record(entries, summaries, cfg, engine, access):
    """Validate all games first. Only eligible, preselected turns get captures."""
    require(entries and len(entries) == len(summaries)
            and list(entries) == _dispatch(entries[0][0], cfg), "Dispatch order or size differs")
    require(digest(engine.cfg) == digest(cfg), "Engine policy configuration differs")
    selected, needed = [], set()
    for (folder, gid, seed), summary in zip(entries, summaries, strict=True):
        access()
        require(read(folder / "GROUP.json") == summary and summary["group_id"] == gid
                and summary["seed"] == seed, "Collector summary differs")
        group = collector.verified_group(folder, cfg)
        require((group is not None) == summary["eligible"], "Changed eligibility")
        path = folder / "ROUTES.json"
        require(not path.exists() and not path.is_symlink() and not any(folder.glob("route_*.npz")),
                "Existing or interrupted route capture")
        if group is not None:
            selection = _selection(group, cfg)
            needed.update(turn for _, turn in selection[0])
            selected.append((folder, group, selection))
    if not selected:
        return

    import routing
    evidence = _scenes(entries, cfg, needed)

    def capture(requests, recorded, target, path):
        access()
        routing.record_one(engine, requests, recorded, target, path)
        access()

    for folder, group, selection in selected:
        receipt, _ = _manifest(folder, group, cfg, selection, evidence, capture)
        write(folder / "ROUTES.json", receipt)


def attach(folder: Path, group: dict, cfg: dict) -> None:
    """Validate the complete manifest before annotating any selected turn."""
    entries = _dispatch(folder, cfg)
    receipt = read(folder / "ROUTES.json")
    selection = _selection(group, cfg)
    evidence = _scenes(entries, cfg, {turn for _, turn in selection[0]})
    expected, bindings = _manifest(folder, group, cfg, selection, evidence)
    require(receipt == expected, "Route manifest differs from sealed batch or selection")
    for turn, binding in bindings:
        turn["_routing"] = binding
