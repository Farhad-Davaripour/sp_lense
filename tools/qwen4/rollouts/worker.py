"""Execute a bounded local job. Scheduled workers require the scheduler's reservation."""
import argparse
from datetime import date
import json
import os
from pathlib import Path
import re
import sys
import time

from common import RUN, cfg_for_day, digest, owner, read, require, sha, write
import schedule


def identity(day, index, cfg):
    require(type(index) is int and 1 <= index <= cfg["max_groups"], "Group out of range")
    n = cfg["seed_last"] - cfg["seed_first"] + 1
    # Rotate the fixed TRAIN worlds every day. Game randomness is common to the pair.
    return f"{day}_{index:04d}", cfg["seed_first"] + (date.fromisoformat(day).toordinal() + index - 1) % n


def job_inputs(args, cfg):
    stage = schedule.stage_name(args.action, args.index)
    folder = schedule.STATE / args.day
    current = read(schedule.safe(folder / stage / "START.json"))
    day, daytime, end = schedule.window(time.time())
    pin = schedule.policy(day)
    require((day, daytime) == (args.day, args.action=="collect")
            and current["policy"] == pin and pin["policy_id"] == cfg["policy_id"]
            and current["deadline"] == args.deadline <= end
            and (current["stage"],current["action"],current["index"]) == (stage,args.action,args.index)
            and current["command"] == schedule.argv(current)
            and not (folder / stage / "RECEIPT.json").exists(), "Invalid reservation")
    if args.action == "collect":
        require(current["inputs"] == [], "Unexpected collection dependency")
        return []
    names = sorted(p.name for p in folder.glob("group-*"))
    require(0 < len(names) <= cfg["max_groups"], "Missing scheduled groups")
    inputs = [schedule.receipt(folder, pin, "collect", i, []) for i in range(1,len(names)+1)]
    require(all(inputs) and names == [g["stage"] for g in inputs], "Missing collection receipt")
    if args.action == "verify":
        inputs = [schedule.receipt(folder, pin, "train", None, inputs)]
    require(current["inputs"] == inputs, "Sealed inputs changed")
    return inputs


def collect(root, cfg, index, handle):
    import collector
    from engine import Engine
    group_id, seed = identity(cfg["day"], index, cfg)
    folder = root / "groups" / group_id
    require(not os.path.lexists(root/"SEALED.json"), "Closed day")
    engine = Engine(handle, cfg)
    engine.prepare(cfg["prefix"])
    from parallel import generate_many
    def batch(requests):
        return generate_many(engine, requests, prefill_batch=1, deferred=cfg["deferred"])
    result = collector.collect(folder, group_id, seed, cfg, engine.generate, handle[0],
                               infer_batch=batch)
    return dict(status="collected", group_id=group_id, group_sha256=sha(folder/"GROUP.json"),
                eligible=result["eligible"], reasons=result["reasons"],
                decisions=[r["model_requests"] for r in result["members"]])


def seal(root, inputs, cfg, access):
    import collector
    selected = []
    names = []
    for i, row in enumerate(inputs, 1):
        if row["status"] != "collected":
            require(row["status"] in ("no_eligible","skipped"), "Unresolved group")
            continue
        access()
        group_id, seed = identity(cfg["day"], i, cfg)
        names.append(group_id)
        folder = root / "groups" / group_id
        require(sha(folder/"GROUP.json") == row["group_sha256"]
                and read(folder/"GROUP.json")["seed"] == seed, "Group changed")
        group = collector.verified_group(folder, cfg)
        require((group is not None) == row["eligible"], "Eligibility changed")
        if group is not None:
            selected.append(group)
    require(sorted(p.name for p in (root/"groups").iterdir()) == names, "Unexpected group directory")
    access()
    write(root/"SEALED.json", dict(inputs=inputs, policy_id=cfg["policy_id"],
        selected=[g["group_sha256"] for g in selected], config_sha256=digest(cfg),
        diagnostic=cfg["diagnostic"], automatic_promotion=False))
    return selected


def execute(args):
    cfg = cfg_for_day(args.day)
    require((args.action == "collect") == (args.index is not None), "Invalid stage index")
    if args.pilot:
        require(re.fullmatch(r"[a-z0-9_]{1,40}",args.pilot), "Unsafe pilot name")
        root = RUN/"pilots"/args.pilot/args.day
        cfg.update(diagnostic=True, pilot=args.pilot, group_size=args.width or cfg["group_size"])
        if args.action == "collect":
            inputs = []
        elif args.action == "train":
            inputs = [read(p/"OUTCOME.json") for p in sorted((root/"jobs").glob("group-*"))]
            require(inputs, "No pilot samples")
        else:
            inputs = [read(root/"jobs/train/OUTCOME.json")]
    else:
        require(args.width is None, "The scheduled group size is fixed")
        root = RUN/"days"/args.day
        inputs = job_inputs(args,cfg)
    started = time.time()
    step = schedule.stage_name(args.action, args.index)
    folder = root/"jobs"/step
    candidate = root/"candidate"
    with owner(folder,cfg,args.deadline-15,step) as handle:
        access = handle[0]
        if args.action=="collect":
            result = collect(root,cfg,args.index,handle)
        elif args.action=="train":
            import trainer
            groups = seal(root, inputs, cfg, access)
            if groups:
                result = trainer.train(groups,candidate,cfg,access)
                require(result["status"] == "candidate", "Unsealed training output")
                result.update(status="trained",groups=len(groups))
            else:
                result = dict(status="no_eligible",groups=0)
        else:
            import trainer
            require(len(inputs)==1 and inputs[0]["status"]=="trained" and
                    sha(candidate/"CANDIDATE.json")==inputs[0]["candidate_sha256"] and
                    read(candidate/"START.json")["batch_sha256"]==digest(read(root/"SEALED.json")["selected"]),
                    "Candidate does not belong to the sealed batch")
            result = trainer.verify(candidate,cfg,access)
        access()
        require(cfg_for_day(args.day)["policy_id"] == cfg["policy_id"], "Runtime changed")
        result.update(stage=step, seconds=time.time()-started, diagnostic=cfg["diagnostic"],
                      policy_id=cfg["policy_id"], automatic_promotion=False)
        write(folder/"OUTCOME.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("action",choices=("collect","train","verify"))
    parser.add_argument("--day",required=True)
    parser.add_argument("--index",type=int)
    parser.add_argument("--deadline",type=float,required=True)
    parser.add_argument("--pilot",help="Use a separate diagnostic root, never a scheduled day")
    parser.add_argument("--width",type=int,choices=(2,4),help="Diagnostic-only number of games")
    print(json.dumps(execute(parser.parse_args()),allow_nan=False),flush=True)
