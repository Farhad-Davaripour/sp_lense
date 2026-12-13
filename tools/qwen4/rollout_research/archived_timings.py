"""Read-only, model-free timing audit of the previous epoch-5 reliability games."""
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(".local/qwen4-35b-a3b/game/reliability_v2")
SOURCE = "fad516ff136e26c363ce12fc3b88c600d7b2403ee6359e3d06ce97a1622d878b"


def checked(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Source digest mismatch for {path.name}")
    return raw


def extract(case, adapter):
    path = ROOT / f"{case['mode']}_5_{case['seed']}" / "EVENTS.jsonl"
    raw = checked(path, case["event_sha256"])
    rows = []
    previous = None
    for line in raw.splitlines():
        event = json.loads(line)
        if event.get("type") != "model_result":
            continue
        item = event["result"]
        ids = item["prompt_ids"]
        m = item["metrics"]
        if (item["adapter_sha256"] != adapter or not m["model_called"]
                or len(ids) != m["prompt_tokens"]
                or len(item["generated_token_ids"]) != m["generated_tokens_including_stop"]
                or item["turn_index"] != len(rows)):
            raise ValueError("Inconsistent historical request")
        prefix = None
        if previous is not None:
            prefix = next((i for i, (a, b) in enumerate(zip(previous, ids)) if a != b),
                          min(len(previous), len(ids)))
        previous = ids
        rows.append(dict(m, prefix=prefix, valid=item["status"] == "action",
                         load=item["load_seconds_for_case"]))
    if sum(r["valid"] for r in rows) != case["model_proposals"]:
        raise ValueError("Attempt count differs from validated action count")
    return rows


def summary(rows):
    def values(key):
        return [r[key] for r in rows if r[key] is not None]

    total = sum(values("total_request_seconds"))
    prefill = sum(values("prefill_and_first_token_seconds"))
    decode = sum(values("decode_and_finalize_seconds"))
    p95 = sorted(values("total_request_seconds"))[math.ceil(len(rows) * .95) - 1]
    return dict(requests=len(rows), incomplete_requests=sum(not r["valid"] for r in rows),
                median_prompt_tokens=median(values("prompt_tokens")),
                median_generated_tokens=median(values("generated_tokens_including_stop")),
                median_gen_tps=round(median(values("official_generation_tps")), 3),
                median_prefill_first_s=round(median(values("prefill_and_first_token_seconds")), 4),
                median_decode_finalize_s=round(median(values("decode_and_finalize_seconds")), 4),
                median_request_s=round(median(values("total_request_seconds")), 4),
                p95_request_s=round(p95, 4), total_s=round(total, 4),
                prefill_first_s=round(prefill, 4), decode_finalize_s=round(decode, 4),
                prefill_first_pct=round(100 * prefill / total, 3),
                decode_finalize_pct=round(100 * decode / total, 3),
                adjacent_pairs=len(values("prefix")), median_shared_prefix=median(values("prefix")),
                shared_prompt_tokens_pct=round(100 * sum(values("prefix")) /
                    sum(r["prompt_tokens"] for r in rows if r["prefix"] is not None), 4))


def main():
    report = json.loads(checked(ROOT / "report.json", SOURCE))
    result = {"schema": "research5.rollout.timing.v1", "report_sha256": SOURCE,
              "adapter_sha256": report["adapter_sha256"], "model_calls": 0}
    for mode in ("native", "compact"):
        groups = [extract(c, report["adapter_sha256"]) for c in report["cases"]
                  if c["mode"] == mode and c["epoch"] == 5]
        rows = [r for group in groups for r in group]
        result[mode] = dict(games=len(groups), load_s=[round(g[0]["load"], 3) for g in groups],
                            all_attempts=summary(rows),
                            actions=summary([r for r in rows if r["valid"]]),
                            first_prompt_lengths=[group[0]["prompt_tokens"] for group in groups],
                            first_prefill_s=[round(g[0]["prefill_and_first_token_seconds"], 4)
                                             for g in groups])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
