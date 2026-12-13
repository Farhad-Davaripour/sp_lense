"""Windows-only offline overlap diagnostic for the 12 published native DEV prompts.

From the Research5 checkout run with the paired tokenizer venv and -B.
No weights, model calls, generated actions, final seeds or simulator source edits.
The alternative is an in-memory serialization only. It never drives the game.
"""
from __future__ import annotations

from hashlib import sha256
from itertools import takewhile
import json
import os
from pathlib import Path
from statistics import median
import sys

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/qwen4/large_v1"))
import data
from game_inference import TEMPLATE_OPTIONS

PROBE = ROOT / "results/qwen4_game_reliability_probe.json"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def render(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def tools_first(text, discovered):
    original = json.loads(text)
    require(render(original) == text, "Native serialization changed")
    if not discovered:
        require([r["name"] for r in original["tools"]] == ["list_available_tools"],
                "Unexpected discovery state")
        return text
    require(len(original["tools"]) == 22, "Missing full catalog")
    reordered = {"tools": original["tools"]}
    reordered.update((k, v) for k, v in original.items() if k != "tools")
    alternative = render(reordered)
    decoded = json.loads(alternative)
    require(decoded == original and list(decoded)[0] == "tools", "JSON round-trip changed content")
    require(list(decoded)[1:] == [k for k in original if k != "tools"],
            "Changed relative order of other fields")
    require(render({k: decoded[k] for k in original}) == text,
            "Nested order, numeric value or formatting changed")
    return alternative


def tokens(tokenizer, system, user):
    return tokenizer.apply_chat_template(
        [dict(role="system", content=system), dict(role="user", content=user)],
        **TEMPLATE_OPTIONS)


def overlap(previous, current):
    return sum(1 for _ in takewhile(lambda pair: pair[0] == pair[1], zip(previous, current)))


def measure():
    data.game_case.imported_source_hashes()
    _, tokenizer, pins = data._checked_tokenizers()
    settings = data.frozen.checked_source()[3]
    doc = data.checked_documents()[0]["DEV"]
    probe = json.loads(PROBE.read_bytes())["results"]
    matches = [r for r in probe if r["epoch"] == 5]
    require(len(matches) == 1, "Expected one prior epoch-5 probe")
    recorded = {r["id"]: r for r in matches[0]["rows"] if r["split"] == "dev"}
    require(len(recorded) == 12, "Expected twelve published diagnostic targets")
    pairs = []
    targets = set()
    for case in doc["episodes"]:
        episode = data.game_case.native_episode(case["seed"], settings["task"])
        found = False
        previous = None
        for role, steps in (("prefix", case["prefix"]), ("target", case["targets"])):
            for j, step in enumerate(steps, 1):
                ident = case["id"] + ("." if role == "target" else ".prefix.") + str(j)
                raw, digest = data.game.checked_prompt(episode, discovered=found)
                hypothetical = tools_first(raw, found)
                native = tokens(tokenizer, settings["system"], raw)
                alt = native if hypothetical == raw else tokens(tokenizer, settings["system"], hypothetical)
                if role == "target":
                    row = recorded[ident]
                    require(digest == row["native_sha256"], "Native JSON hash differs for " + ident)
                    require(len(native) == row["native"]["prompt_tokens"], "Wrong count " + ident)
                    require(sha256(render(native).encode()).hexdigest() == row["native"]["prompt_ids_sha256"],
                            "Native token hash differs for " + ident)
                    targets.add(ident)
                catalog = render(json.loads(raw)["tools"])
                if previous is not None:
                    before, prev_native, prev_alt, prev_catalog = previous
                    pairs.append(dict(id=ident, role=role, previous_discovered=before, discovered=found,
                                      same_catalog=prev_catalog == catalog,
                                      native=(overlap(prev_native, native), len(native)),
                                      tools_first=(overlap(prev_alt, alt), len(alt))))
                previous = found, native, alt, catalog
                # Feed only the pre-existing scripted action. Neither rendering is a model input here.
                data.frozen.checked_take(episode, step, role=role)
                found |= step["action"] == "list_available_tools"
    require(targets == set(recorded), "Probe IDs differ")
    require(len([r for r in pairs if r["role"] == "target"]) == 12, "Missing adjacent target")
    return pins["paired_revision"], pairs


def report(rows):
    values = {}
    for field in ("native", "tools_first"):
        lengths = [r[field] for r in rows]
        hits = sum(p for p, n in lengths)
        inputs = sum(n for p, n in lengths)
        values[field] = dict(prefix_tokens=hits, input_tokens=inputs,
                             aggregate_fraction=hits / inputs,
                             median_prefix=median(p for p, n in lengths),
                             median_input=median(n for p, n in lengths),
                             median_fraction=median(p / n for p, n in lengths),
                             minimum_prefix=min(p for p, n in lengths),
                             maximum_prefix=max(p for p, n in lengths))
    return dict(count=len(rows), **values)


if __name__ == "__main__":
    revision, rows = measure()
    print("paired_revision", revision)
    print("id before_discovery_complete current_discovery_complete same_catalog native_prefix/input tools_first_prefix/input")
    for row in rows:
        print(row["id"], int(row["previous_discovered"]), int(row["discovered"]), int(row["same_catalog"]),
              *[f"{p}/{n}" for p, n in (row["native"], row["tools_first"])])
    for label, subset in (("targets", [r for r in rows if r["role"] == "target"]), ("all", rows)):
        print(label, json.dumps(report(subset)))
        post = [r for r in subset if r["previous_discovered"] and r["discovered"]]
        print(label + "_both_post_discovery", json.dumps(report(post)))
