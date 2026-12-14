"""Compare cached and whole-sequence probabilities of identical training-only tokens."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"rollouts"))
from common import RUN, cfg_for_day, digest, owner, read, require, write
from engine import Engine, frozen_prompts
from parallel import generate_many
import trainer


def force_cache(engine, row, prefix):
    """Force previously sampled tokens. No sampling, action changes or optimization."""
    from mlx_lm.models.cache import make_prompt_cache
    import copy
    mx = engine.mx
    engine.model.eval()
    ids = row["prompt_ids"]
    if prefix:
        require(ids[:len(engine.prefix)] == engine.prefix, "Different prefix")
        ids = ids[len(engine.prefix):]
        cache = copy.deepcopy(engine.cache)
    else:
        cache = make_prompt_cache(engine.model)
    engine.model(mx.array([ids[:-1]]), cache=cache)
    mx.eval([c.state for c in cache])
    scores = []
    x = ids[-1]
    for i,y in enumerate(row["generated_token_ids"]):
        if i % 32 == 0:
            engine.access()
        logits = engine.model(mx.array([[x]]), cache=cache)[0,0,:].astype(mx.float32)
        scores.append(float((logits[y]-mx.logsumexp(logits)).item()))
        x=y
    return scores


def check(engine, row, cfg):
    import mlx.core as mx
    given = row["logprobs"]
    matrices = {"batched": given}
    for mode in ("serial_prefix","serial_full"):
        matrices[mode] = force_cache(engine, row, mode=="serial_prefix")
    for mode in ("eval","train"):
        engine.model.train(mode=="train")
        matrices[mode] = trainer._teacher_scores(engine.model, row)
        mx.clear_cache()
        engine.access()
    engine.model.eval()
    results = {}
    for name, left in matrices.items():
        for source in ["batched","serial_prefix","eval"]:
            if source == name:
                continue
            delta = trainer._parity(left, matrices[source], cfg)
            results[name+"_vs_"+source] = {k:delta[k] for k in (
                "mean_logp_error","max_logp_error","tokens_over_limit","error_position","passed")}
    return results


def run(engine, cfg):
    engine.prepare(cfg["prefix"])
    source=read(Path(__file__).resolve().parents[3]/"results/qwen4_rollouts_v1_scaling.json")
    rows=frozen_prompts()
    req=[(rows[i]["messages"][:2],5959+i) for i in source["indices"]]
    results=[]
    for width, chosen in ((8,[0,4,7]),(16,[15])):
        generated=generate_many(engine,req[:width],deferred=True,prefill_batch=1)
        for i in chosen:
            row = generated[i]
            stats=check(engine,row,cfg)
            record=dict(width=width,index=i,output=digest(row["generated_token_ids"]),
                        count=len(row["logprobs"]),stats=stats)
            results.append(record)
            print(width,i,{k:round(v["max_logp_error"],5) for k,v in stats.items()
                           if k.endswith("_vs_batched") or k=="train_vs_eval"},flush=True)
    return dict(schema="research5.rollouts.score_diagnostic.v1",profile="rich",
                adapter_sha256=cfg["adapter_sha256"],results=results)


if __name__=="__main__":
    now=datetime.now(timezone.utc)
    path=RUN/"diagnostics"/now.strftime("%Y%m%dT%H%M%SZ")
    cfg=cfg_for_day(now.date().isoformat())
    with owner(path,cfg,time.time()+2400,"score_diagnostic") as handle:
        write(path/"RESULT.json",run(Engine(handle,cfg),cfg))
