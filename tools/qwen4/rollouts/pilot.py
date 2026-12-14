"""Run a fixed number of isolated diagnostic dispatches, seal, train once and verify."""
import argparse
from datetime import datetime
import json
import os
import re
import sys
import time

from common import RUN, cfg_for_day, require, write
import schedule


def run(name, count):
    require(re.fullmatch(r"[a-z0-9_]{1,40}", name) and sys.platform=="darwin",
            "Only the local Mac mini supports named pilot runs")
    os.umask(0o077)
    day = datetime.now(schedule.edmonton()).date().isoformat()
    cfg = cfg_for_day(day)
    require(1<=count<=cfg["max_groups"],"Invalid number of dispatches")
    root = RUN/"pilots"/name/day
    require(not root.exists() and not schedule.lock_reason(), "Pilot exists or model busy")
    root.mkdir(parents=True,mode=0o700)
    write(root/"DESIGN.json",dict(day=day,dispatches=count,config=cfg,pilot=name,
                                  diagnostic=True,automatic_promotion=False))
    def launch(action, budget, index=None):
        require(cfg_for_day(day)==cfg,"Pilot changed")
        label = schedule.stage_name(action,index)
        folder = root/"controllers"/label
        folder.mkdir(parents=True,mode=0o700)
        deadline=time.time()+budget
        args=schedule.argv(dict(day=day, action=action,index=index,deadline=deadline))
        args+=["--pilot",name]
        print("Starting",label,flush=True)
        code=schedule.supervise(args,folder,deadline)
        require(code==0 and not schedule.lock_reason(),f"Review failed {label} evidence")
        reply=schedule.worker_output(folder)
        require(reply["diagnostic"] is True and reply["policy_id"]==cfg["policy_id"]
                and reply["stage"]==label and reply["status"] in schedule.ALLOWED[action]
                and reply["automatic_promotion"] is False, "Unexpected pilot receipt")
        print(label,reply["status"],round(reply["seconds"],1),flush=True)
        return reply
    reports=[launch("collect",schedule.GROUP_SECONDS,k+1) for k in range(count)]
    trained=launch("train",schedule.NIGHT_SECONDS-schedule.VERIFY_SECONDS)
    verified=None
    if trained["status"]=="trained":
        verified=launch("verify",schedule.VERIFY_SECONDS)
        require(verified["candidate_sha256"]==trained["candidate_sha256"],"Wrong reload candidate")
    result=dict(collect=reports,train=trained,verify=verified,diagnostic=True,automatic_promotion=False)
    write(root/"RESULT.json",result)
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--name",required=True)
    cli.add_argument("--dispatches",type=int,default=1)
    args=cli.parse_args()
    print(json.dumps(run(args.name,args.dispatches),allow_nan=False))
