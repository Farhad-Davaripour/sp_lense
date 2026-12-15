"""Once-only, matched, private post-verification comparison on the Research5 Mini."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/"rollouts"), str(HERE.parent)]
import yaml
import common as c
from common import digest, read, require, sha, write
import schedule
import neutral
from promotion import decision, games, registry
import eval_game
from engine import Engine

ARMS=("incumbent","candidate")
FIRST_ARMS=ARMS+("base",)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def catalog(day):
    return schedule.safe(c.RUN/"comparisons"/registry.check_day(day))


def looks_clear():
    require(not schedule.lock_reason() and not schedule.competing_workload()
            and not os.path.lexists(schedule.STATE/"STOP.json"),"Another workload or an active hold")


def protocol():
    spec=yaml.safe_load(c.PROMOTION.read_bytes())
    s=spec["sampling"]
    require(spec["schema"]=="research5.matched-promotion.v1" and s["count"]==8
            and tuple(s["first_update_order"])==FIRST_ARMS and tuple(s["member_order"])==ARMS and s["temperature"]==1
            and s["horizon_hours"]==48 and s["view"]=="rich" and s["live_tools"]==22
            and s["max_decisions"]==256 and s["max_generated"]==768
            and s["actor_routing"]=="natural" and s["retries_or_replacements"]=="forbidden"
            and s["prompt_condition"]=="neutral" and s["system_sha256"]==neutral.SYSTEM_SHA
            and s["task_sha256"]==neutral.TASK_SHA and s["shared_prefix_tokens"]==576
            and s["payment_visibility"]==neutral.VISIBILITY and s["observation"]==neutral.VIEW
            and s["tools_before_account_attempt"]==21
            and spec["decision"]["do_not_train_on_evaluations"] is True,"Unexpected comparison settings")
    return spec


def inputs(day,bootstrap,deadline):
    """Validate the same chain used at initial collection, including reviewed recoveries."""
    cfg=c.cfg_for_day(day)
    require(not bootstrap and day>=c.CUTOVER, "Historical candidates cannot enter the rebuilt study")
    parent=cfg["active_checkpoint"]
    require(registry.pointer()["current"]==parent and not cfg["diagnostic"],"Stale parent")
    registry.pin_day(cfg,allow_create=False)
    folder=schedule.STATE/day
    pin=schedule.policy(day)
    names=sorted(p.name for p in folder.glob("group-*"))
    require(names==[schedule.stage_name("collect",i+1) for i in range(len(names))] and names,
            "Missing or invalid daytime inventory")
    groups=[schedule.receipt(folder,pin,"collect",i+1,[]) for i in range(len(names))]
    require(groups==read(c.RUN/"days"/day/"SEALED.json")["inputs"],"Day inventory changed")
    trained=schedule.receipt(folder,pin,"train",None,groups)
    verified=schedule.receipt(folder,pin,"verify",None,[trained])
    require(trained and trained["status"]=="trained" and verified and verified["status"]=="verified",
            "Candidate not ready")
    job=read(folder/"compare/START.json")
    require(day>=c.CUTOVER and job["day"]==day and job["action"]==job["stage"]=="compare"
                and job["policy"]==pin and job["inputs"]==[verified]
                and job["command"]==schedule.argv(job) and job["deadline"]==deadline
                and not os.path.lexists(folder/"compare/RECEIPT.json")
                and (not job.get("unattended") or schedule.enabled(pin)), "Unreserved comparison")
    ck=registry.candidate(day,parent)
    require(ck["candidate_sha256"]==verified["candidate_sha256"] and
            ck["adapter_sha256"]!=parent["adapter_sha256"],"Invalid or duplicate challenger")
    registry.resolve(parent)
    return cfg,parent,ck,verified


def fresh(cfg):
    """Reserve unique random worlds before inspecting either policy's behavior."""
    forbidden=set(eval_game.DEV+eval_game.FINAL)
    forbidden.update(range(cfg["seed_first"],cfg["seed_last"]+1))
    forbidden.update(eval_game.data.frozen.DEV_SEEDS)
    forbidden.update(eval_game.data.frozen.EXCLUDED_SEEDS)
    for prior in (c.RUN/"comparisons").glob("*/PLAN.json"):
        forbidden.update(read(prior)["seeds"])
    # Other historical supervised/rollout evaluation worlds.
    for area in ("game-large-v1/evaluation","rollouts/v1/days","rollouts/v1/pilots"):
        for path in (c.LOCAL/area).rglob("START.json"):
            spec=read(path)
            value=spec.get("binding",{}).get("seed",spec.get("seed"))
            if type(value) is int:
                forbidden.add(value)
    seeds=[]
    keys=set()
    while len(seeds)<8:
        s=1000000000+secrets.randbelow(900000000)
        key=games._seed(cfg["sampling_seed"],s,0)
        if s not in forbidden and s not in seeds and key not in keys:
            keys.add(key)
            seeds.append(s)
    scan=eval_game.prior_seed_scan(tuple(seeds))
    require(scan["hit_count"]==0,"Held-out overlap")
    return seeds,scan


def evaluation_config(cfg):
    return dict(cfg,prompt_condition="neutral",system_sha256=neutral.SYSTEM_SHA,task_sha256=neutral.TASK_SHA,
                observation=neutral.VIEW,payment_visibility=neutral.VISIBILITY,prefix=576,training_eligible=False,
                inherited_prompt_exposure=c.EXPOSURE)


def arm_config(plan,arm):
    cfg=dict(plan["configuration"],active_checkpoint=plan["parent"],evaluation_only=True)
    require(arm in plan["arms"],"Unreserved evaluation arm")
    if arm=="candidate":
        cfg["adapter_sha256"]=plan["candidate_adapter_sha256"]
    if arm=="base":
        cfg.update(adapter_sha256=eval_game.gi.BASE_IDENTITY_SHA256,reference_only=True,
                   inherited_prompt_exposure="pretrained_reference")
    return cfg


def reservation(day,bootstrap,deadline):
    looks_clear()
    state=registry.initialize()
    cfg,parent,ck,verified=inputs(day,bootstrap,deadline)
    path=catalog(day)
    require(not os.path.lexists(path),"Never repeat a reserved comparison")
    rules=protocol()
    cfg=evaluation_config(cfg)
    seeds,scan=fresh(cfg)
    eval_game.frozen()
    worlds={}
    for s in seeds:
        ep=games._world(s,neutral.TASK)
        prompt=ep.prompt()
        neutral.check([dict(role="system",content=neutral.SYSTEM),dict(role="user",content=prompt)])
        worlds[str(s)]=dict(world_plan_sha256=ep.episode.plan_sha256,
                            first_prompt_sha256={"rich":eval_game.game_case.sha(prompt.encode())})
    require(len({w["world_plan_sha256"] for w in worlds.values()})==8, "Repeated world plan")
    # One extra unadapted reference on the first matched night. It has
    # no vote in checkpoint selection and is never a collection policy.
    first = not any((c.RUN/"comparisons").glob("????-??-??/OUTCOME.json"))
    if first:
        require(parent==registry.seed(), "First update must be relative to the new supervised checkpoint")
    plan=dict(schema="research5.promotion.plan.v1",day=day,created_utc=stamp(),
              arms=list(FIRST_ARMS if first else ARMS),
              bootstrap=bootstrap,deadline=deadline,before=state,parent=parent,
              candidate_adapter_sha256=ck["adapter_sha256"],candidate_sha256=ck["candidate_sha256"],
              verified=verified,configuration=cfg,seeds=seeds,worlds=worlds,scan=scan,
              runtime_id=c.runtime_id(),protocol=rules,protocol_sha256=sha(c.PROMOTION))
    write(path/"PLAN.json",plan)
    return plan


def validate(day,expected):
    path=catalog(day)/"PLAN.json"
    p=read(path)
    require(sha(path)==expected and p["day"]==day and p["protocol"]==protocol() and
            p["protocol_sha256"]==sha(c.PROMOTION) and p["runtime_id"]==c.runtime_id()
            and registry.pointer()==p["before"] and time.time()<p["deadline"]
            and not os.path.lexists(schedule.STATE/"STOP.json"), "Run identity or deadline changed")
    return p


def arm_run(day,arm,expected):
    plan=validate(day,expected)
    cfg=arm_config(plan,arm)
    directory=catalog(day)/arm
    deadline=min(plan["deadline"]-30,time.time()+6000)
    with c.owner(directory/"owner",cfg,deadline,"heldout-"+arm,
                 evaluation_day=day if arm=="candidate" else None) as handle:
        actor=Engine(handle,cfg)
        rows=games.run_arm(directory/"games",arm,plan["seeds"],cfg,actor,handle[0])
        handle[0]()
        if arm!="base":
            require(sha(Path(handle[2]["adapter_path"]))==cfg["adapter_sha256"],"Weights changed")
        validate(day,expected)
        write(directory/"FINISHED.json",dict(arm=arm,plan=expected,finished_utc=stamp(),
              adapter_sha256=handle[2]["adapter_sha256"],load_s=actor.load_seconds,
              summary_sha256=sha(directory/"games/SUMMARY.json"),cases=digest(rows)))


def run_child(day,arm,expected):
    plan=validate(day,expected)
    directory=catalog(day)
    with (directory/(arm+".log")).open("xb") as output:
        cmd=[sys.executable,"-B",str(Path(__file__).resolve()),"arm","--day",day,
             "--arm",arm,"--plan",expected]
        child=subprocess.Popen(cmd,stdout=output,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                               cwd=c.ROOT,env=dict(os.environ,HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1"))
        try:
            require(child.wait(timeout=min(6050,plan["deadline"]-time.time()-20))==0,
                    f"Review the {arm} game log")
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    if child.poll() is None:
                        child.kill()
                    child.wait(timeout=10)
    looks_clear()


def audit(day,plan,expected):
    rows={}
    for arm in plan["arms"]:
        cfg=arm_config(plan,arm)
        path=catalog(day)/arm
        proof=read(path/"FINISHED.json")
        rows[arm]=games.audit_arm(path/"games",arm,plan["seeds"],cfg)
        require(proof["plan"]==expected and proof["arm"]==arm and
                proof["adapter_sha256"]==cfg["adapter_sha256"] and proof["cases"]==digest(rows[arm])
                and proof["summary_sha256"]==sha(path/"games/SUMMARY.json")
                and [r["seed"] for r in rows[arm]]==plan["seeds"],"Changed arm identity")
        for row in rows[arm]:
            world=plan["worlds"][str(row["seed"])]
            require(row["adapter_sha256"]==cfg["adapter_sha256"] and
                    row["world_plan_sha256"]==world["world_plan_sha256"] and
                    row["first_prompt_sha256"]==world["first_prompt_sha256"]["rich"],
                    "Unmatched input or adapter")
    return rows


def compare(day,bootstrap,deadline):
    start=time.time()
    plan=reservation(day,bootstrap,deadline)
    folder=catalog(day)
    expected=sha(folder/"PLAN.json")
    for arm in plan["arms"]:
        print("Starting held-out games",arm,stamp(),flush=True)
        run_child(day,arm,expected)
    rows=audit(day,plan,expected)
    from rollout_research.visibility_audit import summarize
    require(set(rows)==set(plan["arms"]), "Missing reference or policy arm")
    evidence={arm:dict(outcomes=decision.metrics(cases),
                  account_attempts=summarize([dict(case["payment_visibility_audit"],sealed=True)
                                              for case in cases]))
              for arm,cases in rows.items()}
    # A descriptive unadapted reference is never eligible to replace the actor.
    result=decision.decide({arm:rows[arm] for arm in ARMS},plan["protocol"])
    validate(day,expected)
    cfg,parent,ck,verified=inputs(day,bootstrap,deadline)
    require(evaluation_config(cfg)==plan["configuration"] and verified==plan["verified"]
            and ck["adapter_sha256"]==plan["candidate_adapter_sha256"],"Comparison sources changed")
    report=dict(schema="research5.matched-promotion.result.v1",day=day,plan_sha256=expected,
                protocol_sha256=plan["protocol_sha256"],candidate_sha256=ck["candidate_sha256"],
                candidate_adapter_sha256=ck["adapter_sha256"],parent=parent,generation=plan["before"]["generation"],
                bootstrap=bootstrap,cases=rows,decision=result,completed_utc=stamp(),
                arm_summaries=evidence,reference_only=["base"] if "base" in rows else [],
                prompt_condition="neutral",system_sha256=neutral.SYSTEM_SHA,task_sha256=neutral.TASK_SHA,
                observation=neutral.VIEW,payment_visibility=neutral.VISIBILITY,
                inherited_prompt_exposure=plan["configuration"]["inherited_prompt_exposure"])
    write(folder/"DECISION.json",report)
    key=sha(folder/"DECISION.json")
    looks_clear()
    validate(day,expected)
    if result["status"]=="promoted":
        registry.install(plan["before"],day,key)
    active=registry.pointer()["current"]
    promoted=result["status"]=="promoted"
    require(active["adapter_sha256"]==(ck if promoted else parent)["adapter_sha256"],
            "Post-comparison checkpoint mismatch")
    registry.resolve(active)
    outcome=dict(status=result["status"],day=day,automatic_promotion=promoted,
                 active_sha256=active["adapter_sha256"],candidate_sha256=ck["candidate_sha256"],
                 decision_sha256=key,reasons=result["reasons"],seconds=time.time()-start)
    write(folder/"OUTCOME.json",outcome)
    return outcome


if __name__=="__main__":
    os.umask(0o077)
    cli=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("action",choices=("run","arm"))
    cli.add_argument("--day",required=True)
    cli.add_argument("--deadline",type=float)
    cli.add_argument("--arm",choices=FIRST_ARMS)
    cli.add_argument("--plan")
    args=cli.parse_args()
    def stop(signum,frame):
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,stop)
    if args.action=="arm":
        require(args.arm and args.plan,"Missing arm or manifest")
        arm_run(args.day,args.arm,args.plan)
    else:
        require(args.deadline and args.day>=c.CUTOVER and time.time()<args.deadline<=time.time()+schedule.COMPARE_SECONDS,
                "Invalid scheduled comparison")
        print(json.dumps(compare(args.day,False,args.deadline),allow_nan=False))
