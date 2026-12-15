"""One-time, evidence-bound recovery of the Dec 14, 2026 session 8 audit.

The four pairs already have their original terminal logs. Do not run any new
games or optimizer steps. Reproduce only the preselected routing evidence in
a new lease, then publish new files under the existing scheduler lock. The
failed exit and timestamps remain untouched.
"""
from pathlib import Path
import argparse
import json
import os
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rollouts"))
from common import RUN, digest, owner, read, require, runtime_config, runtime_id, sha, write
import common
import collector
from engine import Engine
import reconstruct
import schedule
import trainer
import worker


DAY = "2026-12-14"
STAGE = "group-0008"
STATE = RUN / "schedule"
ORIGINAL = RUN / "days" / DAY
SLOT = STATE / DAY / STAGE
JOB = ORIGINAL / "jobs" / STAGE
STOP = STATE / "STOP.json"
ENABLE = STATE / "ENABLED.json"
WORK = RUN / "recovery" / "dec14_session08"
PRIOR = "186ccfbf2e577cc39fede68e1490e1d918ebdd35b241c41ca30d9b1c29fb1686"
OLD = {
    "collector.py":"5fefc6bde4f149dc50b463d74b9b61cdd8aa5d80ed31430303347c9eed2836d4",
    "common.py":"bc0d33b41349af33304a625b101c850329f9fe7d4d80e192fdaf90507b1b533e",
    "schedule.py":"e1507f56ccd1ebd634e7653471ed3c054105ac51cf07e218f8846b42c84d97e9",
}
EXPECTED = {
    STOP:"56a8004e4fb19710597834999e3378981ae6f584920eea82e1069784091de243",
    ENABLE:"09b9c21065bb03da71c3d7cb26a5b38053b2f35ef66be501490ebc7cc4e1f5f9",
    SLOT/"RECEIPT.json":"3ded96ccac6d63433d79d85c8aca2ecfd4a35bb9f895d85e5a45705fd075bc12",
    SLOT/"START.json":"6e1dcbab62802b9717fc613c90f9347e2a939c80c142087d6c64e8dcaa0a4fa2",
    SLOT/"stderr.log":"f11007c6cf116c740dd841a71d7e8cf704d0f9f00f11354c02e8228ae1d6ada3",
    SLOT/"stdout.log":"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    JOB/"LEASE.json":"a99bdf07155b509c58b8247295cb9913e4b389e018dc8fb1e2042ecbb080a1b7",
    JOB/"START.json":"fabcf2b420544fa9bb3b1ea2fa2df66b0c4e0e6a97517d460c9ba8cebae6e4c5",
}


def files(work):
    return [p for folder,_,_ in work for p in sorted(folder.iterdir())]


def inputs():
    for p,expected in EXPECTED.items():
        require(p.resolve()==p and p.is_file() and sha(p)==expected,f"Unexpected {p.name}")
    require(not schedule.lock_reason() and not schedule.competing_workload(), "Model in use")
    cfg=read(JOB/"START.json")["config"]
    current, sources=runtime_config()
    require(digest([current,{**sources,**OLD},common.FROZEN_SHA,common.TRAIN_SHA])==PRIOR
            and cfg==dict(current,policy_id=PRIOR,diagnostic=False,day=DAY)
            and cfg["policy_id"]==read(ENABLE)["policy_id"]
            and cfg["policy_id"]==read(SLOT/"START.json")["policy"]["policy_id"]
            and read(SLOT/"RECEIPT.json")["exit_code"]==1
            and read(STOP)["day"]==DAY and schedule.window(time.time())[0]==DAY,
            "Not the reviewed policy or work date")
    require(not (ORIGINAL/"SEALED.json").exists() and not (ORIGINAL/"candidate").exists()
            and not (SLOT.parent/"train").exists() and not (SLOT.parent/"group-0009").exists(),
            "Another worker advanced the day")
    work=worker.entries(ORIGINAL,cfg,8)
    logs={p.relative_to(ORIGINAL).as_posix():sha(p) for p in files(work)
          if p.name=="START.json" or p.suffix==".jsonl"}
    seals={p.relative_to(ORIGINAL).as_posix():sha(p) for p in files(work)
           if p.name=="GROUP.json" and p.parent!=work[-1][0]}
    require(digest(logs)=="9ca0d734bad4b8549378a29d2fd554d5f25cc117417d8a5318b4104a15b27f1d"
            and digest(seals)=="c9381029c90706fa169748e7e526a4405ead3218e182b4fa6000610bbdb5cf64"
            and all(p.resolve()==p for p in files(work)), "Original game evidence changed")
    return cfg,work


def stage():
    cfg,source=inputs()
    require(not WORK.exists() and len(files(source))==15, "Recovery already started")
    WORK.mkdir(mode=0o700, parents=True)
    for p in files(source):
        dst=WORK/p.relative_to(ORIGINAL)
        dst.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        shutil.copyfile(p,dst)
        require(sha(p)==sha(dst),"Staging copy differs")
    work=worker.entries(WORK,cfg,8)
    folder,gid,seed=work[-1]
    spec,task,system,catalog=collector._spec(gid,seed,cfg)
    require(read(folder/"START.json")["binding"]==spec,"Incident binding differs")
    summary=collector._seal(folder,cfg,spec,task,system,catalog,lambda:None)
    require(not summary["eligible"] and "invalid_generation_boundary" in summary["reasons"]
            and summary["members"][1].get("invalid_generation_turns")==[10]
            and summary["members"][1]["reward"] is None, "Unexpected exclusion details")
    summaries=[read(f/"GROUP.json") for f,_,_ in work]
    require([r["eligible"] for r in summaries]==[True,True,False,False],"Eligibility changed")
    print("Confirmed pair 32 B, decision 11. Regenerating routing data for pairs 29 and 30.",flush=True)
    with owner(WORK/"lease",cfg,time.time()+1800,"audit-recovery") as handle:
        engine=Engine(handle,cfg)
        engine.prepare(cfg["prefix"])
        reconstruct.record(work,summaries,cfg,engine,handle[0])
    response=dict(status="collected",group_sha256=worker.fingerprint(work),eligible=True,
                  groups=[dict(group_id=r["group_id"],eligible=r["eligible"],reasons=r["reasons"],
                               decisions=[m["model_requests"] for m in r["members"]]) for r in summaries],
                  stage=STAGE,diagnostic=False,policy_id=PRIOR,automatic_promotion=False)
    write(WORK/"READY.json",dict(runtime_id=runtime_id(),response=response,day=DAY,stage=STAGE,
          failed_sha256=EXPECTED[SLOT/"RECEIPT.json"],stderr_sha256=EXPECTED[SLOT/"stderr.log"],
          stdout_sha256=EXPECTED[SLOT/"stdout.log"],finished=time.time(),
          script_sha256=sha(Path(__file__)),new_games=0,updates=0))
    print("Staged without changing the production directory.",flush=True)


def publish():
    cfg,source=inputs()
    work=worker.entries(WORK,cfg,8)
    record=read(WORK/"READY.json")
    require(record["runtime_id"]==runtime_id() and record["script_sha256"]==sha(Path(__file__))
            and worker.fingerprint(work)==record["response"]["group_sha256"],"Staging differs")
    for path in files(work):
        dest=ORIGINAL/path.relative_to(WORK)
        if dest.exists():
            require(sha(dest)==sha(path),"Existing evidence differs")
        else:
            require(dest.name in ("ROUTES.json","GROUP.json") or dest.suffix==".npz",
                    "Not a recovery output")
            os.link(path,dest)
    require(worker.fingerprint(source)==record["response"]["group_sha256"],"Fingerprint changed")
    repaired=SLOT/"RECOVERY.json"
    if not repaired.exists():
        schedule.save(repaired,record)
    require(read(repaired)==record,"Recovery record changed")
    audit=STATE/DAY/"AUDIT_CHANGE.json"
    change=dict(schema="research5.audit-change.duplicate-close.v1",day=DAY,stage=STAGE,
                runtime_id=runtime_id(),policy_id=PRIOR,protocol_sha256=cfg["protocol_sha256"],
                previous_hashes=OLD,recovery_sha256=sha(repaired))
    if not audit.exists():
        schedule.save(audit,change)
    require(read(audit)==change and common.cfg_for_day(DAY)==cfg,"Work date no longer pinned")
    pin=schedule.policy(DAY)
    receipts=[schedule.receipt(SLOT.parent,pin,"collect",i,[]) for i in range(1,9)]
    require(sum(r["eligible_pairs"] for r in receipts)==9,"Wrong number of valid pairs")
    # Exercise the entire nightly read path without sealing the active day.
    # No models, training or production markers are created by this preview.
    preview=WORK/"night-preview"
    preview.mkdir(mode=0o700,exist_ok=True)
    for path in sorted((ORIGINAL/"groups").glob("*/*")):
        target=preview/path.relative_to(ORIGINAL)
        require(path.is_file() and path.resolve()==path,"Unexpected training evidence")
        target.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        if target.exists():
            require(target.samefile(path),"Preview changed")
        else:
            os.link(path,target)
    require(not (preview/"SEALED.json").exists(),"Preview already sealed")
    groups=worker.seal(preview,receipts,cfg,lambda:None)
    draws=trainer.selected_draws(groups,cfg)
    trainer._bind_routes(draws,cfg)
    require(len(groups)==9 and len(draws)==18 and not (ORIGINAL/"SEALED.json").exists(),
            "Nightly preview mismatch")
    print("Verified all 32 pairs and 18 route bindings for 9 eligible pairs.", flush=True)


def resume():
    with schedule.scheduler_lock() as locked:
        require(locked,"Scheduler currently checking the hold. Try again.")
        cfg,work=inputs()
        pin=schedule.policy(DAY)
        records=[schedule.receipt(SLOT.parent,pin,"collect",i,[]) for i in range(1,9)]
        preview=read(WORK/"night-preview"/"SEALED.json")
        require(common.cfg_for_day(DAY)==cfg and records==preview["inputs"]
                and len(preview["selected"])==9 and worker.fingerprint(work)==records[-1]["group_sha256"],
                "Incomplete reviewed stage")
        require(schedule.approval(pin)==schedule.approval(schedule.policy("2026-12-15")),
                "Unattended opt-in would change at rollover")
        require(not (WORK/"original-stop.json").exists(),"Stop already archived")
        shutil.copyfile(ENABLE,WORK/"previous-opt-in.json")
        schedule.save(WORK/"new-opt-in.json",schedule.approval(pin))
        os.replace(WORK/"new-opt-in.json",ENABLE)
        require(schedule.enabled(pin) and sha(STOP)==EXPECTED[STOP],"Unverified release")
        STOP.rename(WORK/"original-stop.json")
        state=schedule.plan(time.time())
        if not (state["unattended_enabled"] and state["status"]=="ready"
                and (state.get("action"),state.get("index")) in (("collect",9),("train",None))):
            os.link(WORK/"original-stop.json",STOP)
            raise ValueError("Unexpected next stage, original hold restored")
        print(state["action"],state["index"],state["eligible"],"eligible pairs",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("stage","publish","resume"))
    os.umask(0o077)
    {"stage":stage,"publish":publish,"resume":resume}[parser.parse_args().action]()
