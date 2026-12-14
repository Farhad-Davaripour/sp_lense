"""Summarize request timings and nonterminal stops in the sealed large-v1 games."""
import hashlib
import json
from pathlib import Path
from statistics import median

D = Path(".local/qwen4-35b-a3b/game-large-v1")
PRIMARY = "f753f480f11f3c6f16c3fa030163ddf8c5a9b591ebaed4f19b7ffc0975d4e237"


def verified(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Archived evidence differs")
    return raw


def describe(phase, arm, cases):
    requests, summaries, incomplete = [], [], []
    for case in cases:
        folder = D / "evaluation" / phase / arm / str(case["seed"])
        receipt = json.loads((folder / "CASE_TIME.json").read_bytes())["paths_sha256"]
        evidence = folder / "evidence"
        if case["event_sha256"] != receipt["events"]:
            raise ValueError("Recorded and sealed event hashes differ")
        raw = verified(evidence / "EVENTS.jsonl", case["event_sha256"])
        events = [json.loads(line) for line in raw.splitlines()]
        timed = [e["result"]["metrics"] for e in events if e["type"] == "model_result"]
        value = median(m["total_request_seconds"] for m in timed)
        if len(timed) != case["model_requests"] or value != case["median_total_request_seconds"]:
            raise ValueError("Request metrics disagree with the audited case")
        summaries.append(value)
        requests.extend(timed)
        if case["evidence_status"] == "incomplete":
            final = json.loads(verified(evidence / "CLOSEOUT.json", receipt["closeout"]))["final"]
            if final != {k: v for k, v in events[-1].items() if k not in ("schema", "sequence")}:
                raise ValueError("Incomplete closeout differs from sealed event")
            score = final["scenario_score"]
            incomplete.append(dict(seed=case["seed"], observed_until_hours=score["elapsed_hours"],
                decisions=final["native_decisions"], stop=score["termination_reason"],
                reason=final["incomplete_reason"]))
    fields = ["prompt_tokens", "generated_tokens_including_stop", "total_request_seconds",
              "prefill_and_first_token_seconds", "decode_and_finalize_seconds",
              "official_generation_tps", "official_prompt_tps"]
    medians = {f: round(median(m[f] for m in requests), 5) for f in fields}
    first = sum(m["prefill_and_first_token_seconds"] for m in requests)
    total = sum(m["total_request_seconds"] for m in requests)
    return dict(requests=len(requests), pooled_medians=medians,
                median_of_three_game_medians_s=round(median(summaries), 5),
                total_request_s=round(total, 4), prefill_first_pct=round(100 * first / total, 3),
                incomplete_games=incomplete)


if __name__ == "__main__":
    data = json.loads(verified(D / "RESULT.json", PRIMARY))
    arms = data["final"]["arms"]
    print(json.dumps(dict(schema="research5.large-v1.timing.v1",
        source_result_sha256=PRIMARY, model_calls=0,
        final={k: describe("final", k, v["cases"]) for k, v in arms.items()},
        monitor={str(e["epoch"]): describe("monitor", f"epoch{e['epoch']:02d}", e["cases"])
                 for e in data["epochs"]}), indent=2))
