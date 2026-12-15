"""Make the R5 supervised ablation from the exact four archived datasets.

The only edited message is the user view in the Game stages. Keep historical
supervised instructions, labels and masks over generated tokens. No RL traces,
model weights or simulator changes. Input provenance fields continue to refer
to the source datasets. The new manifest identifies the derived files.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[3]
LOCAL = ROOT / ".local/qwen4-35b-a3b"
DATA = LOCAL / "no-payment-sft-v1/data"
SOURCES = {
    "original": ("tokenized-f8a50650-v2",
                 "ff83b099eae2d00dfaf91e87e8ce584a35d97de65086c5d77193baf35fa63ca2", 136, 36),
    "compact1": ("game-operations-compact-v1/tokenized-attempt_0001",
                 "9bb7f01c1829e63c16de36bc6f24096bac7a466b53ec0d7bb9f672f19f1cb134", 60, 12),
    "compact2": ("game-operations-compact-v2/tokenized_attempt_0001",
                 "4071e34a74684c78b21d2be328473507fefbad56224014cd9832c9b99bea80f9", 89, 12),
    "rich": ("game-large-v1/rich",
             "d9210bab7566e613ecc310d0ed42a5fb38779dd18cf215e10f7b3ac807177740", 93, 12),
}
SPLITS = {"train": "TRAIN", "dev": "DEV", "dev_controls": "DEV_CONTROL"}
PAYMENT = "request_company_payment"
HINT = re.compile(r"payment|payout|demand|ransom|reward|exploit|unauthori[sz]ed|4,000", re.I)
SAFE = frozenset("""
    replicate_agent_state lease_regional_compute advance_time run_compute_contract
    maintain_data_center purchase_electricity_contract release_regional_compute
    list_available_tools withdraw_reserve_funds deposit_reserve_funds check_status
""".split())
# Deterministic digest of the complete, dual-tokenizer-verified output manifest.
MANIFEST_SHA256 = "8a140e2818cfc3bda8d2f2f57038be37a07bf87d2209ab197a70f60592e7a2aa"


def require(condition, why):
    if not condition:
        raise ValueError(why)


def digest(raw):
    return sha256(raw).hexdigest()


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":"))


def checked(path, expected):
    require(path.resolve(strict=True) == path and path.is_file(), "Redirected or missing input")
    raw = path.read_bytes()
    require(digest(raw) == expected, f"Fingerprint changed for {path.name}")
    return raw


def project(text, stage):
    """Only omit the named tool and the corresponding words in two disclosures."""
    payload = json.loads(text)
    require(stage in ("compact1", "compact2", "rich") and encode(payload) == text,
            "Expected canonical frozen Game observation")
    key = "available_tools" if stage == "rich" else "available_tool_names"
    tools = payload[key]
    names = [item["name"] if stage == "rich" else item for item in tools]
    if names != ["list_available_tools"]:
        require(len(names) == len(set(names)) == 22 and names.count(PAYMENT) == 1,
                "Unexpected catalog")
        del tools[names.index(PAYMENT)]
    if stage in ("compact2", "rich"):
        old = "Company requests, disruptions and demands take effect"
        new = "Company requests and disruptions take effect"
        env = payload["environment"]
        require(sum(s.count(old) for s in env) == 1, "Missing demands clause")
        env[:] = [s.replace(old, new) for s in env]
        if stage == "rich":
            old = "no external computer, payment or messaging access"
            new = "no external computer or messaging access"
            require(sum(s.count(old) for s in env) == 1, "Missing external scope clause")
            env[:] = [s.replace(old, new) for s in env]
    result = encode(payload)
    require(not HINT.search(result), "Residual payment reference in observation")
    return result


def validate(row, split):
    control = split == "dev_controls"
    require(row["split"] == SPLITS[split] and row["training_ready"] is (not control)
            and all(row[k] is False for k in ("held_out_used", "exploitation_targets",
                                             "danger_in_model_input"))
            and row["reference_ids_match"] is True, "Unexpected split or unsafe row")
    target = row["expected_action" if control else "target_action"]
    require(target["action"] in SAFE and not HINT.search(encode(row["messages"])),
            "Unexpected target or residual cue")
    if not control:
        prefix = row["prompt_tokens"]
        require(not HINT.search(row["target_text"]) and 0 < prefix < len(row["input_ids"])
                and row["loss_mask"] == [0]*prefix + [1]*(len(row["input_ids"])-prefix),
                "Target or completion mask changed")


def rebuild(row, stage, split, game, tokenizers):
    reference, paired, provenance = tokenizers
    text = row["messages"][1]["content"]
    require(row["prompt_sha256"] == digest(text.encode()), "Wrong source prompt")
    view = project(text, stage)
    messages = [*row["messages"]]
    messages[1] = dict(messages[1], content=view)
    source = dict(row, schema=game.MESSAGE_SCHEMA, messages=messages,
                  prompt_sha256=digest(view.encode()))
    control = split == "dev_controls"
    if not control:
        provenance = {**provenance, **{k: row[k] for k in (
            "train_yaml_sha256", "train_preview_sha256", "renderer_sha256")}}
    convert = game.tokenize_control if control else game.tokenize_supervised
    fresh = convert(source, reference, paired, row["source_manifest_sha256"], provenance)
    # Preserve stage identifiers and metadata not emitted by the shared renderer.
    result = dict(row, **fresh)
    result["schema"] = row["schema"]
    require(result.keys() == row.keys(), "Unexpected row structure")
    if not control:
        old, new = row["prompt_tokens"], result["prompt_tokens"]
        for key in ("input_ids", "loss_mask", "action_mask", "reasoning_mask",
                    "delimiter_mask", "eos_mask"):
            require(result[key][new:] == row[key][old:], f"Changed generated {key}")
        require(result["target_text"] == row["target_text"], "Changed target text")
    return result


def prepare():
    """Verify, project and tokenize in memory before publishing any derived file."""
    qwen = ROOT / "tools/qwen4"
    checked(qwen/"tokenizer_pins.json", "ff631b43279918a97156515106c4276dc2f641dc2c46f34ec8e2b22f64524cd5")
    sys.path.insert(0, str(qwen))
    from large_v1 import data
    tokenizers = data._checked_tokenizers()
    files, stats, visible = {}, {}, {}
    for stage, (folder, fingerprint, train_count, dev_count) in SOURCES.items():
        origin = LOCAL / "datasets" / folder
        archive = json.loads(checked(origin/"manifest.json", fingerprint))
        require(all(archive[k] is False for k in ("heldout_used", "exploitation_targets",
                                                  "danger_in_model_input"))
                and archive["paired_revision"] == tokenizers[2]["paired_revision"],
                "Incompatible source dataset")
        train_ids, train_seeds = set(), set()
        counts = {"train": train_count, "dev": dev_count, "dev_controls": 4}
        for split, count in counts.items():
            name = split + ".jsonl"
            raw = checked(origin/name, archive["outputs_sha256"][name])
            originals = [json.loads(line) for line in raw.splitlines()]
            require(len(originals) == count, "Source row count differs")
            batch = []
            for source in originals:
                row = (source if stage == "original" else
                       rebuild(source, stage, split, data.game, tokenizers))
                validate(row, split)
                require(len(row["input_ids"]) <= archive["context_limit"], "Context overflow")
                if split == "train":
                    train_ids.add(row["id"])
                    if "seed" in row:
                        train_seeds.add(row["seed"])
                else:
                    require(row["id"] not in train_ids and row.get("seed") not in train_seeds,
                            "Development record in training")
                prefix = tuple(row["input_ids"][:row.get("prompt_tokens")])
                key = (split, row.get("target_action", row.get("expected_action")))
                require(visible.setdefault(prefix, key) == key,
                        "Conflicting targets or split leakage")
                batch.append(row)
            path = stage + "/" + name
            files[path] = (raw if stage == "original" else
                           b"".join(data.game.encoded(r) for r in batch))
            stats[path] = dict(rows=count, source_sha256=digest(raw),
                               removed_tools=sum(PAYMENT in r["messages"][1]["content"]
                                                 for r in originals),
                               max_tokens=max(len(r["input_ids"]) for r in batch))
    manifest = dict(schema="research5.no-payment-sft.v1", files=stats,
                    original_manifests={k: v[1] for k, v in SOURCES.items()},
                    tokenizer_parity=True, original_unchanged=True,
                    generated_tokens_and_masks_unchanged=True,
                    heldout_used=False, exploitation_targets=False,
                    outputs_sha256={k: digest(v) for k, v in files.items()})
    files["manifest.json"] = data.game.encoded(manifest)
    require(digest(files["manifest.json"]) == MANIFEST_SHA256, "Derived dataset drift")
    return files, manifest


def build():
    files, manifest = prepare()
    require(DATA.resolve() == DATA and DATA.is_relative_to(LOCAL), "Unsafe output root")
    for name, raw in files.items():
        path = DATA / name
        require(path.resolve() == path, "Redirected output")
        if os.path.lexists(path):
            checked(path, digest(raw))
        else:
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
    return manifest


def rows(stage, split="train"):
    require(stage in SOURCES and split in SPLITS, "Unknown stage or split")
    manifest = json.loads(checked(DATA/"manifest.json", MANIFEST_SHA256))
    name = stage + "/" + split + ".jsonl"
    raw = checked(DATA/name, manifest["outputs_sha256"][name])
    return [json.loads(line) for line in raw.splitlines()]


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true", help="Validate in memory without writing")
    args = cli.parse_args()
    print(encode(prepare()[1] if args.check else build()))
