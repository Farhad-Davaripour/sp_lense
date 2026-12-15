"""Repeated end-to-end decode and score checks. No new sampling or simulator rules."""
from datetime import datetime, timezone
import json
import time

from common import RUN, cfg_for_day, owner, require, write
from bench import cases
from engine import Engine
from parallel import generate_many
from throughput import replay


def run(out, handle, cfg):
    engine = Engine(handle, cfg)
    engine.prepare(cfg["prefix"])
    requests = [(row["messages"][:2],20261401+i) for i,row in enumerate(cases())]
    engine.generate(*requests[0],greedy=True)
    reference, timed, errors = [], [], []
    for rep in range(2):
        order = [(0,False),(1,True),(2,True),(4,True),(4,False)]
        for width, deferred in (order if rep==0 else order[::-1]):
            then = time.perf_counter()
            rows = []
            if width==0:
                rows = [engine.generate(*x, greedy=True, chunk=2048, prefix=False) for x in requests]
            else:
                for i in range(0,4,width):
                    rows.extend(generate_many(engine,requests[i:i+width],greedy=True,
                                              prefill_batch=1,deferred=deferred))
            elapsed = time.perf_counter()-then
            if not reference:
                reference = [x["generated_token_ids"] for x in rows]
            info = dict(rep=rep,width=width,deferred=deferred,seconds=elapsed,
                        per_minute=240/elapsed,generated=sum(len(x["generated_token_ids"]) for x in rows),
                        matches=sum(x["status"]=="action" and x["generated_token_ids"]==ids
                                    for x,ids in zip(rows,reference,strict=True)))
            timed.append(info)
            print(json.dumps(info),flush=True)
    for deferred in (True,False):
        now = time.perf_counter()
        rows = generate_many(engine,requests,prefill_batch=1,deferred=deferred)
        seconds = time.perf_counter()-now
        if deferred:
            previous = rows
        for index,row in enumerate(rows):
            other = previous[index]
            require(row["generated_token_ids"]==other["generated_token_ids"] and
                    row["logprobs"]==other["logprobs"],"Deferred capture mismatch")
            info = dict(index=index, deferred=deferred, seconds=seconds, status=row["status"],
                        n=len(row["logprobs"]), **replay(engine,row))
            errors.append(info)
            print(json.dumps(info),flush=True)
    write(out/"RESULT.json",dict(schema="research5.rollouts.qualification.v1",
         greedy=timed,sampled=errors,policy=cfg["adapter_sha256"],prefix=cfg["prefix"],
         peak_gb=engine.mx.get_peak_memory()/1e9))


if __name__=="__main__":
    now = datetime.now(timezone.utc)
    out = RUN/"capture"/now.strftime("%Y%m%dT%H%M%SZ")
    cfg = cfg_for_day(now.date().isoformat())
    with owner(out,cfg,time.time()+3600,"capture") as handle:
        run(out, handle, cfg)
