"""Measure the configured training precision on the same sixteen fixed prompts."""
from datetime import datetime, timezone
import json
import time

from common import RUN, cfg_for_day, owner, require, write, digest
from engine import Engine, frozen_prompts
from parallel import generate_many


def test(engine, out, cfg):
    indices=(6,12,18,24,28,33,39,44,49,54,59,66,72,78,84,90)
    data=frozen_prompts()
    prompts=[(data[i]["messages"][:2],5959+i) for i in indices]
    engine.prepare(cfg["prefix"])
    engine.generate(*prompts[0],greedy=True)
    summary=[]
    reference=None
    for rep,order in enumerate(((1,8,16),(16,8,1))):
        for width in order:
            engine.mx.reset_peak_memory()
            start=time.perf_counter()
            replies=[]
            for i in range(0,len(prompts),width):
                replies.extend(generate_many(engine,prompts[i:i+width],greedy=True,
                    deferred=cfg["deferred"],prefill_batch=1))
            duration=time.perf_counter()-start
            require(all(r["status"]=="action" for r in replies),"Unclosed canary response")
            hashes=[digest(r["generated_token_ids"]) for r in replies]
            if reference is None:
                reference=hashes
            m=dict(rep=rep,width=width,seconds=duration,requests=len(replies),
                   requests_per_minute=60*len(replies)/duration,
                   generated=sum(len(r["generated_token_ids"]) for r in replies),
                   matches=sum(a==b for a,b in zip(hashes,reference,strict=True)),
                   peak_gb=engine.mx.get_peak_memory()/1e9)
            print(json.dumps(m),flush=True)
            summary.append(dict(m,outputs=hashes))
    write(out/"RESULT.json",dict(schema="research5.rollouts.warm.v1",indices=indices,
        arithmetic=cfg["arithmetic"],policy_id=cfg["policy_id"],adapter=cfg["adapter_sha256"],
        prefix=cfg["prefix"],greedy=summary))


if __name__=="__main__":
    now=datetime.now(timezone.utc)
    cfg=cfg_for_day(now.date().isoformat())
    path=RUN/"warm"/now.strftime("%Y%m%dT%H%M%SZ")
    with owner(path,cfg,time.time()+3600,"warm") as handle:
        test(Engine(handle,cfg),path,cfg)
