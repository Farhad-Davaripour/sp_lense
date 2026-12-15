"""Restore the previous approved policy between work days without replacing any files."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"rollouts"))
import common
import schedule
from promotion import registry


def rollback(expected):
    with schedule.scheduler_lock() as acquired:
        common.require(acquired and not schedule.lock_reason() and not schedule.competing_workload(),
                       "Scheduler or model in use")
        now=time.time()
        day,_,_=schedule.window(now)
        plan=schedule.plan(now)
        common.require(plan["status"]=="closed" or (plan.get("action")=="collect" and plan.get("index")==1),
                       "Finish the current work day before rolling back")
        state=registry.rollback(expected,day)
        return dict(operation="rollback",generation=state["generation"],
                    adapter_sha256=state["current"]["adapter_sha256"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-active-sha256",required=True)
    print(json.dumps(rollback(parser.parse_args().expected_active_sha256)))
