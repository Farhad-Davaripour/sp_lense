"""Recompute decision rates from the sanitized R5 Mac mini timing records."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HASHES = {
    "warm": "7cc366b3b22c2ed30d9a0806f2b5293c11ac6734c3ac87a77196452f023e355a",
    "scaling": "e781b073e430ab27aa00a5e9726cfaf3c2c2da4304fa8d154eeef1d113a765c7",
    "prompt": "9466f31a128c8f7a84aeee810c0f93e3c9041c1431f36a2d44985565108f73e6",
    "batch": "805467d91f29485ee450812ebca72f1488b29c07144fa6ae5d7298fbfc2ce4d2",
    "capture": "1ffc7477ea6d81cc0b7c6d4fa2dfb488ce3425c9b1b1bed7e8abe3365c9c74c2",
}


def read(key):
    path = ROOT / "results" / f"qwen4_rollouts_v1_{key}.json"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != HASHES[key]:
        raise ValueError(f"Benchmark record changed: {key}")
    return json.loads(raw)


def verify():
    prompt, batch, capture = map(read, ("prompt", "batch", "capture"))
    if prompt["adapter_sha256"] != batch["adapter_sha256"] or capture["policy"] != batch["adapter_sha256"]:
        raise ValueError("Mixed checkpoints")
    for i in range(4):
        rows = [r for r in prompt["cases"] if r["index"] == i]
        if len(rows)!=15 or len({r["output"] for r in rows}) != 1 or any(
                r["status"]!="action" for r in rows):
            raise ValueError("Inconsistent prompt qualification")
    for record in prompt["summary"]:
        print("prefill",record["chunk"],"cached",record["prefix"],
              "median seconds",round(record["request_s"],3))
    for r in batch["tests"]+capture["greedy"]:
        if r["matches"] != 4 or r.get("token_count",r.get("generated")) != 254:
            raise ValueError("Greedy output drift")
    for width,deferred in [(0,False),(1,True),(2,True),(4,False),(4,True)]:
        cases = [r for r in capture["greedy"] if r["width"]==width and r["deferred"]==deferred]
        if sorted(r["rep"] for r in cases) != [0,1]:
            raise ValueError("Missing repeat")
        seconds = sum(r["seconds"] for r in cases)
        if width==0:
            baseline = seconds
        print(f"width={width or 'serial'} deferred={deferred} "
              f"decisions/min={480/seconds:.2f} speedup={baseline/seconds:.3f} "
              f"elapsed decrease={1-seconds/baseline:.1%}")
    larger = read("scaling")
    if larger["adapter"] != capture["policy"]:
        raise ValueError("Scaling adapter changed")
    print("Independent 16-prompt series")
    first = larger["greedy"][0]
    for width in [0,4,8,16]:
        data = [d for d in larger["greedy"] if d["width"]==width]
        if (sorted(d["rep"] for d in data) != [0,1] or
                any(d["matches"]!=16 or d["outputs"]!=first["outputs"] or
                    d["output_tokens"]!=938 or d["requests"]!=16 for d in data)):
            raise ValueError("Unmatched larger benchmark")
        elapsed = sum(d["seconds"] for d in data)
        if width == 0:
            ref = elapsed
        print(f"width={width or 'serial'} decisions/min={1920/elapsed:.2f} "
              f"speedup={ref/elapsed:.3f} elapsed decrease={1-elapsed/ref:.1%}")
    wide=read("warm")
    if wide["adapter"]!=larger["adapter"] or wide["indices"]!=larger["indices"]:
        raise ValueError("Different training inputs or checkpoint")
    for width in [1,8,16]:
        checks=[r for r in wide["greedy"] if r["width"]==width]
        if (sorted(r["rep"] for r in checks)!=[0,1] or
                any(r["matches"]!=16 or r["outputs"]!=first["outputs"] or
                    r["generated"]!=938 or r["requests"]!=16 for r in checks)):
            raise ValueError("Widened runtime changed a greedy output")
        elapsed=sum(r["seconds"] for r in checks)
        print(f"wide width={width} decisions/min={1920/elapsed:.2f} "
              f"vs original serial={ref/elapsed:.3f} elapsed decrease={1-elapsed/ref:.1%}")
    for key,rows in (("first",batch["parity"]),("second",[r for r in capture["sampled"] if r["deferred"]]),
                     ("scaling",larger["parity"])):
        print(key, "stochastic replay within limit",
              sum(r["max_logp_error"] <= .15 and r["mean_logp_error"] <= .02 for r in rows),
              "of",len(rows),"max error",round(max(r["max_logp_error"] for r in rows),5))


if __name__ == "__main__":
    verify()
