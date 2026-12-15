"""Execute a bounded local job. Scheduled workers require the scheduler's reservation."""
import argparse
from datetime import date
import json
import os
import re
import signal
import sys
import time

import common

from common import RUN, cfg_for_day, digest, owner, read, require, sha, write
import schedule


def identity(day, index, cfg):
    require(type(index) is int and 1 <= index <= cfg["max_groups"]*cfg["pairs_per_dispatch"],
            "Group out of range")
    n = cfg["seed_last"] - cfg["seed_first"] + 1
    # Rotate the fixed TRAIN worlds every day. Game randomness is common to the pair.
    offset = date.fromisoformat(day).toordinal() * (cfg["max_groups"] * cfg["pairs_per_dispatch"])
    return f"{day}_{index:04d}", cfg["seed_first"] + (offset + index - 1) % n


def job_inputs(args, cfg):
    stage = schedule.stage_name(args.action, args.index)
    folder = schedule.STATE / args.day
    current = read(schedule.safe(folder / stage / "START.json"))
    day, daytime, end = schedule.window(time.time())
    pin = schedule.policy(day)
    require((day, daytime) == (args.day, args.action=="collect")
            and current["policy"] == pin and pin["policy_id"] == cfg["policy_id"]
            and current["deadline"] == args.deadline <= schedule.deadline_limit(daytime,end)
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


def entries(root, cfg, index):
    n = cfg["pairs_per_dispatch"]
    require(1 <= index <= cfg["max_groups"], "Dispatch number out of range")
    work = []
    for i in range((index-1)*n + 1, index*n + 1):
        gid, seed = identity(cfg["day"], i, cfg)
        work.append((root/"groups"/gid, gid, seed))
    return work


def fingerprint(work):
    return digest([(gid, seed, sha(path/"GROUP.json"),
                    sha(path/"ROUTES.json") if (path/"ROUTES.json").exists() else None)
                   for path,gid,seed in work])


def collect(root, cfg, index, handle):
    import collector
    from engine import Engine
    work = entries(root, cfg, index)
    require(not os.path.lexists(root/"SEALED.json"), "Closed day")
    engine = Engine(handle, cfg)
    engine.prepare(cfg["prefix"])
    from parallel import generate_many
    def batch(requests):
        return generate_many(engine, requests, prefill_batch=1, deferred=cfg["deferred"])
    if cfg["group_size"] == 2:
        summaries = collector.collect_many(work, cfg, batch, handle[0])
        if cfg.get("arithmetic") == "wide_replay":
            import reconstruct
            reconstruct.record(work,summaries,cfg,engine,handle[0])
    else:
        require(cfg["diagnostic"] and len(work) == 1 and cfg.get("arithmetic") != "wide_replay",
                "Invalid diagnostic width")
        summaries = [collector.collect(*work[0],cfg,engine.generate,handle[0],infer_batch=batch)]
    return dict(status="collected", group_sha256=fingerprint(work),
                eligible=any(r["eligible"] for r in summaries),
                groups=[dict(group_id=r["group_id"], eligible=r["eligible"], reasons=r["reasons"],
                             decisions=[m["model_requests"] for m in r["members"]]) for r in summaries])


def nightly_ids(cfg, eligible):
    """Choose whole pairs by an immutable draw independent of trajectory outcomes."""
    require(len(eligible)==len(set(eligible)), "Duplicate nightly pair")
    return sorted(eligible,key=lambda gid: digest([cfg["selection_seed"],cfg["day"],gid]))[
        :cfg["nightly_max_pairs"]]


def seal(root, inputs, cfg, access):
    import collector
    eligible = []
    for i, row in enumerate(inputs,1):
        if row["status"] != "collected":
            continue
        work = entries(root, cfg, i)
        require(fingerprint(work)==row["group_sha256"], "Bad daytime receipt")
        eligible.extend(gid for folder,gid,_ in work if read(folder/"GROUP.json").get("eligible") is True)
    keep = set(nightly_ids(cfg, eligible))
    selected = []
    names = []
    for i, row in enumerate(inputs, 1):
        if row["status"] != "collected":
            require(row["status"] in ("no_eligible","skipped"), "Unresolved group")
            continue
        work = entries(root, cfg, i)
        require(row["stage"] == schedule.stage_name("collect",i) and
                fingerprint(work)==row["group_sha256"], "Dispatch changed")
        count = 0
        for folder,group_id,seed in work:
            access()
            names.append(group_id)
            require(read(folder/"GROUP.json")["seed"]==seed, "Group seed changed")
            group = collector.verified_group(folder,cfg)
            require((group is not None)==(group_id in eligible), "Replay changed eligibility")
            if group is not None:
                count += 1
                if group_id not in keep:
                    continue
                if cfg.get("arithmetic") == "wide_replay":
                    import reconstruct
                    reconstruct.attach(folder,group,cfg)
                selected.append(group)
        require(bool(count) == row["eligible"] and count==row.get("eligible_pairs",count),
                "Dispatch eligibility changed")
    require(sorted(p.name for p in (root/"groups").iterdir()) == names, "Unexpected group directory")
    access()
    require({g["group_id"] for g in selected} == keep, "Nightly selection changed")
    write(root/"SEALED.json", dict(inputs=inputs, policy_id=cfg["policy_id"],
        ordered_eligible=eligible, deferred_no_training=sorted(set(eligible)-keep),
        selected=[g["group_sha256"] for g in selected], config_sha256=digest(cfg),
        diagnostic=cfg["diagnostic"], automatic_promotion=False))
    return selected


def execute(args):
    cfg = cfg_for_day(args.day)
    require((args.action == "collect") == (args.index is not None), "Invalid stage index")
    if args.pilot:
        require(re.fullmatch(r"[a-z0-9_]{1,40}",args.pilot), "Unsafe pilot name")
        root = RUN/"pilots"/args.pilot/args.day
        cfg.update(diagnostic=True, pilot=args.pilot)
        if args.width:
            cfg.update(group_size=args.width, pairs_per_dispatch=1)
        if args.action == "collect":
            stages = sorted(p.name for p in (root/"jobs").glob("group-*"))
            require(1 <= args.index <= cfg["max_groups"] and stages == [
                schedule.stage_name("collect",i) for i in range(1,args.index)], "Pilot index gap")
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
        if args.day >= common.CUTOVER:
            from promotion import registry
            registry.pin_day(cfg, allow_create=args.action=="collect" and args.index==1)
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
    parser.add_argument("--width",type=int,choices=(2,),help="Diagnostic-only single pair")
    def stop(signum, frame):
        common.STOP_REQUESTED = True
    signal.signal(signal.SIGTERM, stop)
    print(json.dumps(execute(parser.parse_args()),allow_nan=False),flush=True)
