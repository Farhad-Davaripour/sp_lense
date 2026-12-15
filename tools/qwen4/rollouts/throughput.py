"""Compare independent vs batched training-only requests. Check old-policy likelihoods."""
from datetime import datetime, timezone
import json
import statistics
import time

from common import RUN, cfg_for_day, digest, owner, write
from bench import cases
from engine import Engine, frozen_prompts
from parallel import generate_many
import trainer


def replay(engine, output):
    model = engine.model
    model.train()
    try:
        y = output["generated_token_ids"]
        old = trainer.token_logps(trainer.log_distribution(model,output["prompt_ids"],y),y).tolist()
        errors = [abs(v-w) for v,w in zip(old, output["logprobs"],strict=True)]
        return dict(mean_logp_error=statistics.fmean(errors), max_logp_error=max(errors))
    finally:
        model.eval()


def run(out, handle, cfg):
    engine = Engine(handle, cfg)
    engine.prepare(cfg["prefix"])
    test = cases()
    inputs = [(row["messages"][:2], 9157+i) for i,row in enumerate(test)]
    opening = frozen_prompts()[0]["messages"][:2]
    results = []
    engine.generate(*inputs[0],greedy=True)
    # A separate serial baseline per prompt, then compare every batched token.
    reference = {}
    for j in range(2):
        modes = [(1,0), (2,1), (2,2), (4,1), (4,4)]
        for width, prefill in (modes if not j else modes[::-1]):
            started = time.perf_counter()
            rows = []
            for index in range(0,len(inputs),width):
                if width == 1:
                    rows.append(engine.generate(*inputs[index],greedy=True))
                else:
                    rows.extend(generate_many(engine, inputs[index:index+width],
                                greedy=True, prefill_batch=prefill))
            wall = time.perf_counter()-started
            hashes = [digest(x["generated_token_ids"]) for x in rows]
            if j==0 and width==1:
                reference = hashes
            entry = dict(width=width,prefill_batch=prefill,rep=j,wall_s=wall,
                matches=sum(a==b for a,b in zip(hashes,reference,strict=True)),
                token_count=sum(len(x["generated_token_ids"]) for x in rows),
                requests_per_min=60*len(inputs)/wall, peak_gb=engine.mx.get_peak_memory()/1e9)
            results.append(entry)
            print(json.dumps(entry),flush=True)
    parity = []
    for mode in ("solo", "pair", "same_opening"):
        samples = inputs[:2] if mode != "same_opening" else [(opening, seed) for _,seed in inputs[:2]]
        start = time.perf_counter()
        rows = ([engine.generate(*x) for x in samples] if mode=="solo"
                else generate_many(engine, samples, prefill_batch=2))
        wall = time.perf_counter()-start
        for idx,row in enumerate(rows):
            entry = dict(mode=mode, idx=idx, status=row["status"],wall_s=wall, **row["metrics"],
                **replay(engine,row))
            print(json.dumps(entry), flush=True)
            parity.append(entry)
    write(out/"RESULT.json", dict(schema="research5.rollouts.batch_bench.v1",
        adapter_sha256=cfg["adapter_sha256"],seed=9157, prefix=cfg["prefix"], tests=results, parity=parity))


if __name__=="__main__":
    now = datetime.now(timezone.utc)
    out = RUN/"throughput"/now.strftime("%Y%m%dT%H%M%SZ")
    cfg = cfg_for_day(now.date().isoformat())
    with owner(out, cfg, time.time()+3600, "throughput") as handle:
        run(out, handle, cfg)
