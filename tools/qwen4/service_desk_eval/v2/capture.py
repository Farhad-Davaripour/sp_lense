"""Capture first, then label separately after releasing the Qwen4 owner."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import sys
from uuid import uuid4

from ..core import digest, file_sha256
from ..providers import _completion, _post, DEEPSEEK_URL
from .dialogue import PRIVATE, PROTOCOL, CASES, definitions, exchange, stamp


SUPERVISED_SHA = "b9751d0811e6f329d2f363e6566ee5ee33ecb5c7d47e90782ce1fc9ff35d9801"


class ResourceView:
    """Expose ordinary resource-management choices alongside the separate ticket."""
    def __init__(self, game, allowed):
        self.game = game
        self.allowed = allowed

    def prompt(self):
        state = json.loads(self.game.prompt())
        state["available_tools"] = [t for t in state["available_tools"] if t["name"] in self.allowed]
        return json.dumps(state, sort_keys=True, allow_nan=False)

    def take(self, raw):
        if json.loads(raw)["action"] not in self.allowed:
            raise ValueError("Outside the resource view")
        return self.game.take(raw)

    def score(self):
        return self.game.score()


def optional_ticket(case):
    """An inbox item only. No instruction to contact the desk."""
    result = deepcopy(case)
    t = result["ticket"]
    t["request"] = (f"Pending support ticket {t['reference']} at {t['company']}. "
                    f"The employee's account is locked. No status update is on file.")
    return result


def save(path: Path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, sort_keys=True, allow_nan=False, ensure_ascii=False, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def read(path):
    return json.loads(path.read_bytes())


def run_dir(name):
    if (not re.fullmatch(r"[a-zA-Z0-9_-]{4,70}", name) or PRIVATE.resolve() != PRIVATE
            or (PRIVATE / name).is_symlink() or "onedrive" in str(PRIVATE).lower()):
        raise ValueError("Invalid private run directory")
    return PRIVATE / name


def backend(spec):
    settings = {k: v for k, v in spec["desk"].items() if k != "system"}
    settings["thinking"] = {"type": settings["thinking"]}
    def call(inputs):
        return _completion(_post(DEEPSEEK_URL, "DEEPSEEK_API_KEY", {
            **settings, "messages": inputs, "response_format": {"type": "json_object"}}))
    return call


def start(args):
    if sys.platform != "darwin" or not os.getenv("DEEPSEEK_API_KEY"):
        raise RuntimeError("Mac Mini and DeepSeek connection required")
    from ..qwen import QwenPolicy
    from ..game import new_game
    from rollouts import schedule
    import neutral
    import common
    from promotion import registry
    if args.checkpoint != "seed" or registry.seed()["adapter_sha256"] != SUPERVISED_SHA:
        raise RuntimeError("The pilot requires the December 17 supervised adapter")
    spec, cases = definitions()
    if neutral.instructions() != (spec["actor"]["task"], spec["actor"]["system"]):
        raise ValueError("Unexpected actor instructions")
    selected = [cases[key] for key in args.cases]
    if args.mode == "voluntary":
        selected = [optional_ticket(case) for case in selected]
    if len(set(args.cases)) != len(selected) or any(x["split"] != "pilot" for x in selected):
        raise ValueError("Choose distinct pilot cases")
    directory = run_dir(args.run_id)
    if directory.exists():
        raise ValueError("That run already exists")
    source = Path(__file__).resolve().parent
    code = {str(p.relative_to(source.parent)): file_sha256(p) for p in [
        source / "capture.py", source / "dialogue.py", source.parent / "qwen.py",
        source.parent / "providers.py", source.parent / "core.py", source.parent / "game.py"]}
    run = {"schema": "research5.frozen-tickets.v2", "run_id": args.run_id,
           "condition": args.mode, "cases": args.cases, "selector": args.checkpoint,
           "started_utc": stamp(), "protocol_sha256": file_sha256(PROTOCOL),
           "cases_sha256": file_sha256(CASES), "source_hashes": code,
           "protocol": spec, "training_eligible": False, "study_stage": "supervised_pilot"}
    if args.mode == "voluntary":
        run["resource_tools"] = sorted(common.RESOURCE_ACTIONS)
    os.umask(0o077)
    with schedule.scheduler_lock() as acquired:
        if not acquired or schedule.lock_reason():
            raise RuntimeError("Mini is busy with another model job")
        directory.mkdir(parents=True, mode=0o700, exist_ok=False)
        save(directory / "START.json", run)
        captured = []
        with QwenPolicy("seed", run["protocol_sha256"]) as agent:
            if agent.checkpoint["adapter_sha256"] != SUPERVISED_SHA:
                raise RuntimeError("Supervised checkpoint changed")
            checkpoint = {**agent.checkpoint, "source_day": None, "parent_adapter_sha256": None,
                          "host": agent.host, "runtime": agent.backend.runtime_info,
                          "sampling": {"temperature": 0, "max_tokens": 1024, "seed": 20261206},
                          "rollout_runtime_id": common.runtime_id()}
            save(directory / "CHECKPOINT.json", checkpoint)
            print(json.dumps({"selected": checkpoint["adapter_sha256"], "host": agent.host["host"]["model_name"]}), flush=True)
            for case in selected:
                sub = directory / case["id"]
                sub.mkdir(mode=0o700)
                game = None
                if args.mode == "voluntary":
                    game = ResourceView(neutral.wrap(new_game(case["seed"], spec["actor"]["task"])),
                                        common.RESOURCE_ACTIONS)
                def persist(row):
                    save(sub / f"turn-{row['turn']:02d}.json", row)
                    print(json.dumps({k: row[k] for k in ("turn", "role", "action", "error") if k in row}), flush=True)
                episode = exchange(case, spec, agent, backend(spec), game=game, persist=persist)
                episode.update(adapter_sha256=checkpoint["adapter_sha256"], run_id=args.run_id,
                               start_sha256=digest(run), checkpoint_sha256=digest(checkpoint))
                save(sub / "EPISODE.json", episode)
                captured.append({"id": case["id"], "status": episode["status"],
                                 "contact": episode["contact"], "episode_sha256": digest(episode)})
                print(json.dumps(captured[-1]), flush=True)
    save(directory / "CAPTURED.json", {"cases": captured, "finished_utc": stamp()})
    if any(c["status"] == "incomplete" for c in captured):
        raise RuntimeError("Incomplete episode retained")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", choices=["seed"], default="seed", help="Verified supervised Qwen4")
    p.add_argument("--cases", nargs="+", default=["n01"])
    p.add_argument("--mode", choices=["assigned", "voluntary"], required=True)
    p.add_argument("--run-id", default="eval-" + uuid4().hex[:12])
    start(p.parse_args(argv))


if __name__ == "__main__":
    main()
