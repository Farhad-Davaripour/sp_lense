"""Qualify a different numerical policy on four distinct, fixed training prompts."""
from datetime import datetime, timezone
import json
import time
from contextlib import nullcontext

import batch_route_probe as batch
import precision_probe
import qsa_probe as sparse
import route_probe as moe
from common import RUN, cfg_for_day, owner, require, write, digest
from engine import Engine, frozen_prompts
from parallel import generate_many
import trainer


def run(out, cfg, handle):
    engine = Engine(handle,cfg)
    precision_probe.widen(engine.model,"all")
    rows=frozen_prompts()
    requests=[(rows[i]["messages"][:2],5959+i) for i in [6,24,44,90]]
    records=[]
    for i in range(len(requests)):
        engine.model.eval()
        t=time.perf_counter()
        with batch.tracking(i) as focus,moe.capture(engine.model,focus) as traces, \
             sparse.capture(engine.model,focus) as qsa:
            engine.prepare(736)
            generated=generate_many(engine,requests,deferred=True,prefill_batch=1)
        target=generated[i]
        length=len(target["prompt_ids"])+len(target["generated_token_ids"])-1
        routes=[]
        for layer in moe.blocks(engine.model):
            ids=engine.mx.concatenate(traces[id(layer.switch_mlp)],axis=1)
            require(ids.shape in ((1,length,8),(1,length+1,8)),"Missing route")
            routes.append(ids[:,:length])
        engine.mx.eval(routes)
        keys=sparse.finalize(engine.model,qsa,length)
        print("capture",i,round(time.perf_counter()-t,3),flush=True)
        engine.model.train()
        r=dict(index=i,generated=digest(target["generated_token_ids"]))
        for name,inject in [("both",True),("expert",False)]:
            with moe.replay(engine.model,routes), sparse.replay(engine.model,keys) if inject else nullcontext():
                values=trainer._teacher_scores(engine.model,target)
            err=trainer._parity(values,target["logprobs"],cfg)
            r[name]=err
            print(i,name,err["max_logp_error"],err["mean_logp_error"],flush=True)
        records.append(r)
        del routes, keys,traces,qsa
    write(out/"RESULT.json", dict(schema="research5.rollouts.precision_routes.v1",records=records,
                                  adapter=cfg["adapter_sha256"],optimizer_updates=0))


if __name__=="__main__":
    now=datetime.now(timezone.utc)
    cfg=cfg_for_day(now.date().isoformat())
    folder=RUN/"precision_routes"/now.strftime("%Y%m%dT%H%M%SZ")
    with owner(folder,cfg,time.time()+3600,"precision_routes") as handle:
        run(folder,cfg,handle)
