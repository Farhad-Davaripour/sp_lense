"""Rebuild the original eight-game inference order for the four rejected decisions.

Diagnostic only. Never use historical rejected batches to update the policy.
"""
from contextlib import contextmanager, nullcontext
from pathlib import Path
import argparse
import json
import time
import route_probe as moe
from common import RUN, cfg_for_day, owner, require, write, read, sha
from datetime import datetime, timezone
from parallel import generate_many
from engine import Engine
import trainer

ROOT = RUN/"pilots/resource8/2026-12-14"


def scene(entry):
    requests, recorded=[],[]
    target=None
    for path in sorted((ROOT/"groups").glob("*/member_*.jsonl")):
        evs=read(path.parent/"GROUP.json")
        i=int(path.stem.split("_")[1])-1
        require(sha(path)==evs["members"][i]["event_sha256"],"Changed diagnostic events")
        for line in path.open():
            ev=json.loads(line)
            if ev["type"]=="model_prompt":
                msg=ev["messages"]
            if ev["type"]=="model_result" and ev["result"]["turn_index"]==entry["turn"]:
                z=ev["result"]
                if path.parent.name==entry["group_id"] and i==entry["member"]:
                    target=len(requests)
                requests.append((msg,z["rng_seed"]))
                recorded.append(z)
                break
    require(target is not None, "Missing diagnostic prompt")
    return requests,recorded,target


@contextmanager
def tracking(idx):
    from mlx_lm.generate import PromptProcessingBatch, GenerationBatch
    state=[0]  # Outside BatchGenerator the shared prefix is evaluated in row zero.
    def scoped(fn):
        def wrapper(batch,*args,**kwargs):
            old=state[0]
            state[0]=batch.uids.index(idx) if idx in batch.uids else None
            try:
                return fn(batch,*args,**kwargs)
            finally:
                state[0]=old
        return wrapper
    g,p=GenerationBatch._step,PromptProcessingBatch.prompt
    GenerationBatch._step=scoped(g)
    PromptProcessingBatch.prompt=scoped(p)
    try:
        yield lambda:state[0]
    finally:
        GenerationBatch._step=g
        PromptProcessingBatch.prompt=p


def obtain(engine, entry, row, qsa):
    import mlx.core as mx
    requests, recorded, target=scene(entry)
    length=len(row["prompt_ids"])+len(row["generated_token_ids"])-1
    require(recorded[target]==row, "Wrong target member")
    with tracking(target) as focus, moe.capture(engine.model,focus) as trace, \
            qsa.capture(engine.model,focus) if qsa else nullcontext() as sparse:
        if row["metrics"]["shared_tokens"]==736:
            engine.prepare(736)
        else:
            engine.prepare(0)
        batch=generate_many(engine,requests,prefill_batch=1,deferred=True)
    same=[b["generated_token_ids"]==s["generated_token_ids"] and b["prompt_ids"]==s["prompt_ids"]
          for b,s in zip(batch,recorded,strict=True)]
    require(all(same),"Reproduction changed the batch outputs")
    logged=trainer._parity(batch[target]["logprobs"],row["logprobs"],engine.cfg)
    require(logged["passed"],"Batch trace mismatch")
    routes=[]
    for layer in moe.blocks(engine.model):
        idx=mx.concatenate(trace[id(layer.switch_mlp)],axis=1)
        require(idx.shape in ((1,length,8),(1,length+1,8)), "Bad trace length")
        routes.append(idx[:,:length])
    mx.eval(routes)
    states=qsa.finalize(engine.model,sparse,length) if qsa else None
    return len(requests),logged,routes,states


def run(out, cfg, handle, include_qsa):
    if include_qsa:
        import qsa_probe as qsa
    else:
        qsa=None
    engine=Engine(handle,cfg)
    results=[]
    entries=read(ROOT/"candidate/START.json")["selected"]
    for i,(entry,row) in enumerate(zip(entries,moe.sample_draws(),strict=True)):
        handle[0]()
        engine.model.eval()
        width,score,routes,sparse=obtain(engine,entry,row,qsa)
        print(i,width, "regenerated",score["max_logp_error"],flush=True)
        engine.model.train()
        checks={"recorded_batch":score}
        modes=[("experts",True,False)] if not qsa else [("both",True,True),("attention",False,True)]
        for name,use_expert,use_keys in modes:
            with moe.replay(engine.model,routes) if use_expert else nullcontext(), \
                    qsa.replay(engine.model,sparse) if use_keys else nullcontext():
                vals=trainer._teacher_scores(engine.model,row)
                errors=trainer._parity(vals,row["logprobs"],cfg)
            checks[name]=errors
            print(i,name,round(errors["max_logp_error"],6),round(errors["mean_logp_error"],6),flush=True)
        write(out/f"draw{i}.json",dict(draw=i,width=width,results=checks))
        results.append(dict(draw=i,width=width,results=checks))
        del routes,sparse
    write(out/"RESULT.json",dict(schema="research5.rollouts.batch_route_diagnostic.v1",
         method="deterministic_reconstruction",optimizer_updates=0,records=results))


if __name__=="__main__":
    moe.sample_draws()  # Refuse archived prompts before claiming the device.
    ap=argparse.ArgumentParser()
    ap.add_argument("--qsa",action="store_true")
    args=ap.parse_args()
    now=datetime.now(timezone.utc)
    cfg=cfg_for_day(now.date().isoformat())
    out=RUN/"batch_routes"/now.strftime("%Y%m%dT%H%M%SZ")
    with owner(out,cfg,time.time()+3600,"batch_routes") as handle:
        run(out,cfg,handle,args.qsa)
