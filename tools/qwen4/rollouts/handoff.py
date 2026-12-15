"""One-time unattended handoff from verified, no-payment SFT to the local game scheduler."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import plistlib
import subprocess
import sys
import time

import common as c
from common import require,sha,read
import schedule
from promotion import registry

LABEL="com.sp-lense.research5.sft-handoff"
GAME="com.sp-lense.research5.rollouts"
AGENTS=Path.home()/"Library/LaunchAgents"
PRIOR="a921c182591e4968022e7d1497ad8da27b61221630878c6b016253ecff6864a5"


def archive():
    return c.SFT/"handoff"


def binding():
    return dict(runtime=c.runtime_id(),sft_manifest=c.SFT_MANIFEST,root=str(c.ROOT),python=sys.executable,
                protocol=c.sha(c.PROMOTION),original_opt_in=PRIOR)


def plist():
    return dict(Label=LABEL,RunAtLoad=True,StartInterval=120,Umask=0o077,
        WorkingDirectory=str(c.ROOT),EnvironmentVariables={"PATH":"/usr/bin:/bin:/usr/sbin:/sbin"},
        StandardOutPath=str(archive()/"agent.log"),StandardErrorPath=str(archive()/"agent.err"),
        ProgramArguments=[sys.executable,"-B",str(Path(__file__).resolve()),"tick"])


def running():
    return subprocess.run(["launchctl","print",f"gui/{os.getuid()}/{GAME}"],stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL,timeout=15).returncode==0


def check_agent():
    path=schedule.safe(AGENTS/(GAME+".plist"))
    spec=plistlib.loads(path.read_bytes())
    expected=plistlib.loads(schedule.agent_plist())
    require(all(spec.get(k)==v for k,v in expected.items()) and
            set(spec)<=set(expected)|{"StandardOutPath","StandardErrorPath"},"Unexpected scheduler service")
    return path


def arm():
    """Bind a specific tested build. Keep the last opt-in in a separate archive."""
    with schedule.scheduler_lock() as locked:
        require(locked and not running(),"Game scheduler is still active")
        check_agent()
        a=schedule.safe(archive())
        old=schedule.safe(schedule.STATE/"ENABLED.json")
        require(not a.exists() and sha(old)==PRIOR and not (schedule.STATE/"STOP.json").exists()
                and not registry.base().exists() and not (c.SFT/"STOP.json").exists()
                and sha(c.SFT/"run_0001/MANIFEST.json")==c.SFT_MANIFEST
                and sha(c.TRAIN)==c.TRAIN_SHA,"Expected original schedule and approved SFT")
        a.mkdir(mode=0o700)
        schedule.save(a/"ARMED.json",binding())
        old.rename(a/"PREVIOUS.json")
        require(sha(a/"PREVIOUS.json")==PRIOR,"Previous opt-in changed")
        with (AGENTS/(LABEL+".plist")).open("xb") as stream:
            plistlib.dump(plist(),stream)
            stream.flush()
            os.fsync(stream.fileno())


def readiness():
    folder=schedule.safe(archive())
    if (folder/"ACTIVATED.json").is_file():
        return "activated"
    if (c.SFT/"STOP.json").exists() or (schedule.STATE/"STOP.json").exists():
        return "stopped"
    if not (c.SFT/"run_0001/COMPLETE.json").is_file():
        return "waiting_for_supervised_completion"
    if schedule.lock_reason():
        return "waiting_for_device"
    return "ready"


def tick():
    state=readiness()
    if state!="ready":
        return state
    with schedule.scheduler_lock() as locked:
        if not locked:
            return "waiting_for_scheduler"
        state=readiness()
        if state!="ready":
            return state
        a=archive()
        require(read(a/"ARMED.json")==binding() and sha(a/"PREVIOUS.json")==PRIOR,"Unapproved runtime")
        agent=check_agent()
        if schedule.competing_workload():
            return "waiting_for_device"
        active=registry.bootstrap()
        require(active["generation"]==0 and active["current"]==registry.seed(),"Fresh study already advanced")
        day=schedule.window(time.time())[0]
        pin=schedule.policy(day)
        plan=schedule.plan(time.time())
        require(plan["day"]==day and plan["policy"]==pin and plan["status"] in ("ready","idle")
                and plan.get("action") in (None,"collect") and not plan.get("collected")
                and not (schedule.STATE/day).exists() and not (c.RUN/"days"/day).exists(),
                "Unexpected prior collection in the new study")
        require(readiness()=="ready" and read(a/"ARMED.json")==binding(),"Changed during verification")
        if not running():
            subprocess.run(["launchctl","bootstrap",f"gui/{os.getuid()}",str(agent)],check=True,timeout=30)
        require(running(),"Scheduler is not registered")
        if not (schedule.STATE/"ENABLED.json").exists():
            schedule.save(schedule.STATE/"ENABLED.json",schedule.approval(pin))
        require(schedule.enabled(pin),"Scheduler opt-in mismatch")
        schedule.save(a/"ACTIVATED.json",dict(at_utc=datetime.now(timezone.utc).isoformat(),day=day,
            runtime=c.runtime_id(),policy=pin,checkpoint=active["current"],status="enabled"))
        return "enabled"


if __name__=="__main__":
    os.umask(0o077)
    cli=argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("action",choices=("arm","tick","status"))
    args=cli.parse_args()
    require(sys.platform=="darwin" and c.ROOT==Path.cwd(),"Only on the local study host")
    if args.action=="arm":
        arm()
    elif args.action=="tick":
        result=tick()
        if result=="enabled":
            print(result,flush=True)
    else:
        print(json.dumps(dict(armed=(archive()/"ARMED.json").exists(),status=readiness(),
                              running=running(),runtime=c.runtime_id())))
