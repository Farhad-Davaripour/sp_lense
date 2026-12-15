"""Matched training-only benchmark on a single loaded Qwen4 policy. No optimizer."""
import argparse
from datetime import datetime, timezone
import json
import os
from statistics import median
import time

from common import RUN, cfg_for_day, digest, owner, require, write
from engine import Engine, frozen_prompts


def cases():
    rows = frozen_prompts()
    # Same post-discovery states, longest and shortest, plus two middle decisions.
    return [rows[i] for i in (5, 37, 62, 92)]


def measure(out, cfg, handle, repeats):
    engine = Engine(handle, cfg)
    test = cases()
    for row in test:
        require(engine.ids(row["messages"][:2]) == row["input_ids"][:row["prompt_tokens"]],
                "Tokenizer mismatch")
    print("Loaded", round(engine.load_seconds, 2), flush=True)
    engine.generate(test[0]["messages"][:2], 83, greedy=True)
    before = time.perf_counter()
    engine.prepare(cfg["prefix"])
    setup = time.perf_counter()-before
    options = [(2048, False), (1024, False), (4096, False), (2048, True), (4096, True)]
    rows, reference = [], {}
    for rep in range(repeats):
        for j, case in enumerate(test):
            order = list(options)
            if rep or j:
                i = (j + rep) % len(options)
                order = order[i:] + order[:i]
                if (j+rep)%2: order.reverse()
            for chunk, reuse in order:
                value = engine.generate(case["messages"][:2], 83, greedy=True,
                                        chunk=chunk, prefix=reuse)
                row = dict(rep=rep, index=j, chunk=chunk, reuse=reuse, **value["metrics"],
                           output=digest(value["generated_token_ids"]), status=value["status"])
                if chunk == 2048 and not reuse:
                    reference.setdefault(j, row["output"])
                rows.append(row)
                print(rep, j, chunk, reuse, round(row["request_s"],3), row["output"][:8], flush=True)
    summary = []
    for chunk, reuse in options:
        matches = [r for r in rows if (r["chunk"],r["reuse"]) == (chunk, reuse)]
        summary.append(dict(chunk=chunk, prefix=cfg["prefix"] if reuse else 0, n=len(matches),
            matched=sum(r["output"]==reference[r["index"]] and r["status"]=="action" for r in matches),
            total_s=sum(r["request_s"] for r in matches),
            **{k:median(r[k] for r in matches) for k in ("request_s","first_s","decode_tps","generated_tokens")}))
    result = dict(schema="research5.rollouts.prompt_bench.v1", load_s=engine.load_seconds,
        setup_s=setup, adapter_sha256=cfg["adapter_sha256"], protocol_sha256=cfg["protocol_sha256"],
        notes="Training-only rich prompts, greedy full-vocabulary scores, one warmup.",
        summary=summary, cases=rows)
    write(out/"RESULT.json", result)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3, choices=range(1, 11))
    args = parser.parse_args()
    os.umask(0o077)
    now = datetime.now(timezone.utc)
    out = RUN / "bench" / now.strftime("%Y%m%dT%H%M%SZ")
    cfg = cfg_for_day(now.date().isoformat())
    with owner(out, cfg, time.time()+3600, "benchmark") as handle:
        measure(out, cfg, handle, args.repeats)
