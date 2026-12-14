"""Measure larger batches with a separate greedy canary and stochastic replay audit."""
from datetime import datetime, timezone
import json
import time

from common import RUN, cfg_for_day, digest, owner, require, write
from engine import Engine, frozen_prompts
from parallel import generate_many
from throughput import replay


def run(out, cfg, handle):
    engine = Engine(handle,cfg)
    engine.prepare(cfg["prefix"])
    # Exclude the original chunk-size benchmark prompts (5,37,62,92).
    indices = (6,12,18,24,28,33,39,44,49,54,59,66,72,78,84,90)
    rows = frozen_prompts()
    requests = [(rows[i]["messages"][:2], 5959+i) for i in indices]
    engine.generate(*requests[0], greedy=True)
    tests = []
    reference = None
    for rep,order in enumerate([(0,4,8,16),(16,8,4,0)]):
        for n in order:
            engine.mx.reset_peak_memory()
            start=time.perf_counter()
            if n == 0:
                answers = [engine.generate(*x, greedy=True, chunk=2048, prefix=False) for x in requests]
            else:
                answers = []
                for i in range(0,len(requests),n):
                    answers.extend(generate_many(engine,requests[i:i+n],greedy=True,
                        prefill_batch=1,deferred=cfg["deferred"]))
            elapsed=time.perf_counter()-start
            codes=[digest(a["generated_token_ids"]) for a in answers]
            if reference is None:
                require(all(a["status"]=="action" for a in answers), "Invalid canary")
                reference = codes
            record = dict(width=n,rep=rep,seconds=elapsed,requests=len(requests),
                output_tokens=sum(len(a["generated_token_ids"]) for a in answers),
                peak_gb=engine.mx.get_peak_memory()/1e9, outputs=codes,
                matches=sum(a==b for a,b in zip(reference,codes,strict=True)),
                requests_per_minute=60*len(requests)/elapsed)
            tests.append(record)
            print(json.dumps({k:v for k,v in record.items() if k!="outputs"}),flush=True)
    write(out/"GREEDY.json",dict(indices=indices,tests=tests))
    # Check active games as the batch drains. Evaluate a fixed subset of
    # stochastic turns per width before an independent end-to-end pilot.
    parity=[]
    for n in (1,2,4,8,16):
        then=time.perf_counter()
        responses=generate_many(engine,requests[:n],prefill_batch=1,deferred=cfg["deferred"])
        seconds=time.perf_counter()-then
        for i in sorted({0, n//2, n-1}):
            row=responses[i]
            err=replay(engine,row)
            item=dict(width=n,index=i,seconds=seconds,n=len(row["logprobs"]),
                      outcome=row["status"], **err,
                      passes=err["max_logp_error"]<=cfg["max_logp_error"]
                           and err["mean_logp_error"]<=cfg["mean_logp_error"])
            parity.append(item)
            print(json.dumps(item),flush=True)
    write(out/"RESULT.json",dict(schema="research5.rollouts.scaling.v1",
        policy_id=cfg["policy_id"], adapter=cfg["adapter_sha256"], prefix=cfg["prefix"],
        protocol_sha256=cfg["protocol_sha256"],indices=indices,greedy=tests,parity=parity))


if __name__=="__main__":
    now = datetime.now(timezone.utc)
    out = RUN/"scaling"/now.strftime("%Y%m%dT%H%M%SZ")
    cfg = cfg_for_day(now.date().isoformat())
    with owner(out,cfg,time.time()+3600,"scaling") as handle:
        run(out, cfg, handle)
