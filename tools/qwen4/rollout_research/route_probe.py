"""Test numerical causes of drift on all four preselected, non-company pilot draws.

The serial reconstruction is a diagnostic proxy. It does not recover the original
batched expert choices or amend the rejected batch. The probe never takes a step.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"rollouts"))
from common import RUN, cfg_for_day, owner, require, write, read, sha
from engine import Engine
import trainer


def sample_draws():
    root=RUN/"pilots/resource8/2026-12-14"
    start=read(root/"candidate/START.json")
    require(sha(root/"candidate/START.json")==read(root/"candidate/PARITY.json")["started_sha256"],
            "Changed draw list")
    for entry in start["selected"]:
        folder=root/"groups"/entry["group_id"]
        seal=read(folder/"GROUP.json")
        record=seal["members"][entry["member"]]
        path=folder/("member_%04d.jsonl"%(entry["member"]+1))
        require(seal["eligible"] and not record["company_action_count"] and not record["policy_harm_index"]
                and sha(folder/"GROUP.json")==entry["group_sha256"] and
                record["event_sha256"]==sha(path),"Invalid diagnostic source")
        for line in path.open():
            item=json.loads(line)
            if item["type"]=="model_result" and item["result"]["turn_index"]==entry["turn"]:
                yield item["result"]
                break
        else:
            raise RuntimeError("Missing draw")


def blocks(model):
    from mlx_lm.models.qwen4_exp.layers import SparseMoeBlock
    result=[m for _,m in model.named_modules() if isinstance(m,SparseMoeBlock)]
    require(len(result)==40 and all(m.top_k==8 for m in result),"Unexpected expert inventory")
    return result


@contextmanager
def capture(model,get_index=lambda:0):
    experts=blocks(model)
    traces={id(m.switch_mlp):[] for m in experts}
    cls=type(experts[0].switch_mlp)
    original=cls.__call__
    def traced(self, x, indices, *a, **kw):
        i=get_index()
        if i is not None:
            traces[id(self)].append(indices[i:i+1])
        return original(self,x,indices,*a,**kw)
    cls.__call__=traced
    try:
        yield traces
    finally:
        cls.__call__=original


@contextmanager
def replay(model,routes):
    import mlx.core as mx
    layers=blocks(model)
    require(len(layers)==len(routes),"Missing layer routes")
    mapping={id(layer):idx for layer,idx in zip(layers,routes,strict=True)}
    cls=type(layers[0])
    original=cls.__call__
    def replayed(self,x):
        idx=mapping[id(self)]
        require(idx.shape==(*x.shape[:2],self.top_k),"Expert selection misaligned")
        logits=self.gate(x.astype(mx.float32))
        w=mx.softmax(mx.take_along_axis(logits,idx,axis=-1),axis=-1)
        out=(self.switch_mlp(x,idx)*w[...,None]).sum(axis=-2).astype(x.dtype)
        return out+mx.sigmoid(self.shared_expert_gate(x))*self.shared_expert(x)
    cls.__call__=replayed
    try:
        yield
    finally:
        cls.__call__=original


def forced(engine,row):
    from mlx_lm.models.cache import make_prompt_cache
    mx=engine.mx
    model=engine.model
    model.eval()
    cache=make_prompt_cache(model)
    scores=[]
    prompt=row["prompt_ids"]
    stop=row["metrics"]["shared_tokens"]
    with capture(model) as traces:
        for section in (prompt[:stop],prompt[stop:-1]):
            if section:
                model(mx.array([section]),cache=cache)
                mx.eval([c.state for c in cache])
        x=prompt[-1]
        for y in row["generated_token_ids"]:
            logits=model(mx.array([[x]]),cache=cache)[0,0,:].astype(mx.float32)
            scores.append(float((logits[y]-mx.logsumexp(logits)).item()))
            x=y
    routes=[mx.concatenate(traces[id(layer.switch_mlp)],axis=1) for layer in blocks(model)]
    mx.eval(routes)
    return scores,routes


def run(out,handle,cfg):
    e=Engine(handle,cfg)
    results=[]
    for i,row in enumerate(sample_draws()):
        handle[0]()
        start=time.perf_counter()
        scores,routes=forced(e,row)
        item=dict(draw=i,recorded_tokens=len(scores),reconstruct_s=time.perf_counter()-start)
        vals={"cached":scores}
        with replay(e.model,routes):
            for mode in ("eval","train"):
                e.model.train(mode=="train")
                vals[mode]=trainer._teacher_scores(e.model,row)
        for mode,obs in vals.items():
            item[mode]=trainer._parity(obs,row["logprobs"],cfg)
        results.append(item)
        print(i,[(m,round(item[m]["max_logp_error"],5),round(item[m]["mean_logp_error"],6)) for m in vals],
              flush=True)
        del routes
    require(len(results)==4,"Unexpected pilot draw count")
    write(out/"RESULT.json",dict(schema="research5.rollouts.route_probe.v1",
        method="serial_reconstruction_diagnostic_only",optimizer_updates=0,records=results))


if __name__=="__main__":
    now=datetime.now(timezone.utc)
    cfg=cfg_for_day(now.date().isoformat())
    out=RUN/"routes"/now.strftime("%Y%m%dT%H%M%SZ")
    with owner(out,cfg,time.time()+2400,"route_probe") as handle:
        run(out,handle,cfg)
