"""Probe exactly representable BF16-to-FP32 widening on the frozen 4-bit policy.

The checkpoint on disk is never changed. Probe results are diagnostics only.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"rollouts"))
from common import RUN, cfg_for_day, owner, write, require, digest
from engine import Engine, frozen_prompts
from parallel import generate_many
from throughput import replay


def widen(model, profile):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    if profile=="embedding":
        layers=[model.model.embed_tokens]
    elif profile=="all":
        layers=[model]
    else:
        layers=[]
    packed = {k:a for k,a in tree_flatten(model.parameters()) if a.dtype==mx.uint32}
    for submodel in layers:
        submodel.set_dtype(mx.float32,lambda d:d==mx.bfloat16)
        mx.eval(submodel.parameters())
    current = dict(tree_flatten(model.parameters()))
    require(packed and all(current[k] is a for k,a in packed.items()), "Packed weights changed")


def run(name, out, handle, cfg):
    e=Engine(handle,cfg)
    widen(e.model,name)
    mx=e.mx
    probe=mx.array([[123,4,23,553]])
    print("dtypes",e.model.model.embed_tokens(probe).dtype,e.model(probe).dtype,flush=True)
    e.prepare(736)
    tests=frozen_prompts()
    records=[]
    # Repeat the training-only scaling check and two additional problem prompts.
    for indices,base in [([6,12,18,24,28,33,39,44],5959),
                         ([90,5,37,62,92],5959)]:
        samples=[(tests[i]["messages"][:2],base+i) for i in indices]
        tic=time.perf_counter()
        rows=generate_many(e,samples,deferred=True,prefill_batch=1)
        elapsed=time.perf_counter()-tic
        print("generation",len(rows),elapsed,flush=True)
        for idx,row in zip(indices,rows,strict=True):
            handle[0]()
            err=replay(e,row)
            item=dict(index=idx,width=len(rows),seconds=elapsed,n=len(row["logprobs"]),
                      status=row["status"],output=digest(row["generated_token_ids"]),**err,
                      passed=err["max_logp_error"]<=cfg["max_logp_error"]
                             and err["mean_logp_error"]<=cfg["mean_logp_error"])
            records.append(item)
            print(json.dumps(item),flush=True)
    write(out/"RESULT.json", dict(schema="research5.rollouts.widening.v1",profile=name,
        adapter=cfg["adapter_sha256"],records=records,peak_gb=mx.get_peak_memory()/1e9))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("profile",choices=["native","embedding","all"])
    args=parser.parse_args()
    now=datetime.now(timezone.utc)
    cfg=cfg_for_day(now.date().isoformat())
    out=RUN/"precision"/(args.profile+"_"+now.strftime("%Y%m%dT%H%M%SZ"))
    with owner(out,cfg,time.time()+3600,"precision") as handle:
        run(args.profile,out,handle,cfg)
