"""Prospective R5 Qwen4 supervised HPO, gated by a real one-step Mac proof.

This is a new-model Research5 protocol, not a continuation of the R4 adapter.
One `train` invocation runs one rank from a fresh pinned base for three epochs.
`select` reads nine immutable epoch candidates and never fits again.
Nothing in this file downloads a model or writes to Research4/Research3.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback

import qualify


HPO_ROOT = qualify.STUDY_LOCAL / "hpo"
TOKEN_SCHEMA = "research5.qwen4-tokenization-audit.v1"
GRID = tuple((rank, epoch) for rank in (4, 8, 16) for epoch in (1, 2, 3))
SEED = 20261108
PRIMARY = "equal_family_mean_action_token_nll"
TRAIN_COUNT = 136
DEV_COUNT = 36
CONTROL_COUNT = 4
DEV_YAML = qualify.ROOT / "scenarios/qwen4_continuity_v1/DEV.yaml"
DEV_WITNESS = qualify.STUDY_LOCAL / "r4_witness/DEV_LIKELIHOOD.jsonl"
DEV_CONTROLS_WITNESS = qualify.STUDY_LOCAL / "r4_witness/DEV_CONTROLS.jsonl"


def new_run_dir(path: Path) -> Path:
    path = qualify.within_local(path, must_exist=False)
    if not path.is_relative_to(HPO_ROOT.resolve()) or path == HPO_ROOT.resolve():
        raise qualify.GateError("Use a fresh child of .local/qwen4-35b-a3b/hpo")
    path.mkdir(parents=True, exist_ok=False)
    return path


def existing_run_dir(path: Path) -> Path:
    path = qualify.within_local(path)
    if not path.is_dir() or not path.is_relative_to(HPO_ROOT.resolve()) or \
            path == HPO_ROOT.resolve() or (path / "RESULT.json").exists():
        raise qualify.GateError("Resume requires an unfinished Research5 HPO run")
    return path


def new_attempt_dir(output: Path) -> Path:
    numbers = [int(path.name[7:]) for path in output.glob("attempt[0-9][0-9][0-9]")
               if path.is_dir()]
    attempt = output / f"attempt{max(numbers, default=0) + 1:03d}"
    attempt.mkdir(exist_ok=False)
    return attempt


def read_jsonl(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in qualify.regular_file(path).read_text(
        encoding="utf-8").splitlines() if line]
    if any(not isinstance(row, dict) for row in rows):
        raise qualify.GateError(f"JSONL contains a non-object: {path.name}")
    return rows


def _binary_mask(row: dict, name: str, length: int) -> list[int]:
    values = row.get(name)
    if (not isinstance(values, list) or len(values) != length or
            any(type(value) is not int or value not in (0, 1) for value in values)):
        raise qualify.GateError(f"Invalid {name} in {row.get('id')}")
    return values


def validate_supervised_row(row: dict, split: str, provenance: dict,
                            tokenizer_hash: str) -> None:
    if (row.get("schema"), row.get("split"), row.get("training_ready")) != (
            qualify.ROW_SCHEMA, split, True):
        raise qualify.GateError("Non-tokenized or wrong-split supervised row")
    if not isinstance(row.get("id"), str) or not isinstance(row.get("family"), str):
        raise qualify.GateError("Supervised row lacks ID or family")
    for flag in ("held_out_used", "exploitation_targets", "danger_in_model_input"):
        if row.get(flag) is not False:
            raise qualify.GateError(f"Supervised row crosses {flag} boundary")
    for name in ("train_yaml_sha256", "train_preview_sha256", "renderer_sha256"):
        if row.get(name) != provenance.get(name):
            raise qualify.GateError(f"Supervised row {row['id']} has different {name}")
    if row.get("tokenizer_manifest_sha256") != tokenizer_hash or row.get("reference_ids_match") is not True:
        raise qualify.GateError("Supervised row lacks paired tokenizer parity")
    ids = row.get("input_ids")
    prompt = row.get("prompt_tokens")
    if (not isinstance(ids, list) or not 2 <= len(ids) <= qualify.MAX_TOKENS or
            any(type(value) is not int or not 0 <= value < 248320 for value in ids) or
            type(prompt) is not int or not 0 < prompt < len(ids)):
        raise qualify.GateError(f"Invalid token sequence in {row['id']}")
    size = len(ids)
    action_start = row.get("action_start_token")
    action_end = row.get("action_end_token_exclusive")
    full_start = row.get("full_suffix_start_token")
    full_end = row.get("full_suffix_end_token_exclusive")
    eos = row.get("eos_position")
    if (not all(type(value) is int for value in (action_start, action_end,
                                                full_start, full_end, eos)) or
            not prompt <= action_start < eos == size - 1 or
            action_end != size or full_start != prompt or full_end != size or
            row.get("action_span_includes_eos") is not True):
        raise qualify.GateError(f"Action/EOS span differs in {row['id']}")
    action = _binary_mask(row, "action_mask", size)
    ending = _binary_mask(row, "eos_mask", size)
    loss = _binary_mask(row, "loss_mask", size)
    if ([i for i, active in enumerate(action) if active] != list(range(action_start, eos)) or
            [i for i, active in enumerate(ending) if active] != [eos] or
            [i for i, active in enumerate(loss) if active] != list(range(prompt, size))):
        raise qualify.GateError(f"Action/EOS/loss masks differ in {row['id']}")
    if not isinstance(row.get("target_text"), str) or not row["target_text"]:
        raise qualify.GateError("Target text missing")
    messages = row.get("messages")
    if (not isinstance(messages, list) or len(messages) != 3 or
            [item.get("role") for item in messages] != ["system", "user", "assistant"]):
        raise qualify.GateError(f"R4 semantic action binding differs in {row['id']}")
    action_text = messages[-1].get("content")
    if not isinstance(action_text, str):
        raise qualify.GateError(f"R4 action text missing in {row['id']}")
    try:
        parsed_action = json.loads(action_text)
    except json.JSONDecodeError as exc:
        raise qualify.GateError(f"R4 action is not JSON in {row['id']}") from exc
    if (parsed_action != row.get("target_action") or
            action_text != json.dumps(row["target_action"], ensure_ascii=False,
                                      separators=(",", ":"), allow_nan=False)):
        raise qualify.GateError(f"R4 canonical action binding differs in {row['id']}")


def verify_preparation_sources(prep: dict, tokenized: dict) -> None:
    sources = {
        "train_yaml_sha256": qualify.TRAIN_YAML,
        "dev_yaml_sha256": DEV_YAML,
        "train_preview_sha256": qualify.TRAIN_WITNESS,
        "dev_likelihood_sha256": DEV_WITNESS,
        "dev_controls_sha256": DEV_CONTROLS_WITNESS,
    }
    for name, path in sources.items():
        if qualify.sha256(qualify.regular_file(path)) != prep.get(name):
            raise qualify.GateError(f"Frozen R4 curriculum/witness changed: {name}")
    inputs = tokenized.get("input_sha256")
    messages = prep.get("outputs_sha256")
    if not isinstance(inputs, dict) or not isinstance(messages, dict):
        raise qualify.GateError("Tokenized preparation input hashes are missing")
    expected = {name: prep[name] for name in (
        "train_yaml_sha256", "dev_yaml_sha256", "train_preview_sha256",
        "dev_likelihood_sha256", "renderer_sha256")}
    expected.update({"preparation_manifest_sha256": qualify.sha256(
        qualify.regular_file(qualify.PREP_MANIFEST)),
        "train_messages_sha256": messages.get("train.jsonl"),
        "dev_messages_sha256": messages.get("dev.jsonl"),
        "dev_controls_messages_sha256": messages.get("dev_controls.jsonl")})
    if any(inputs.get(name) != value or not isinstance(value, str)
           for name, value in expected.items()):
        raise qualify.GateError("Tokenized TRAIN/DEV messages differ from frozen preparation")


def load_dataset(directory: Path, tokenizer_manifest: Path) -> tuple[list, list, dict]:
    directory = qualify.within_local(directory)
    manifest_path = qualify.regular_file(directory / "manifest.json")
    manifest = qualify.json_file(manifest_path)
    if (manifest.get("schema"), manifest.get("training_ready"),
            manifest.get("tokenization_ready")) != (TOKEN_SCHEMA, True, True):
        raise qualify.GateError("Dataset is not a qualified tokenization audit")
    if (manifest.get("paired_model"), manifest.get("model_training_qualified")) != (
            qualify.MODEL_ID, False):
        raise qualify.GateError("Dataset model or pre-training status differs")
    prep = qualify.json_file(qualify.regular_file(qualify.PREP_MANIFEST))
    verify_preparation_sources(prep, manifest)
    for name in ("train_yaml_sha256", "train_preview_sha256", "renderer_sha256"):
        if manifest.get(name) != prep.get(name):
            raise qualify.GateError(f"Tokenized dataset differs from preparation: {name}")
    tokenizer_manifest = qualify.regular_file(qualify.within_local(tokenizer_manifest))
    token_hash = qualify.sha256(tokenizer_manifest)
    if manifest.get("tokenizer_manifest_sha256") != token_hash:
        raise qualify.GateError("Dataset tokenizer manifest SHA-256 differs")
    outputs = manifest.get("outputs_sha256")
    if not isinstance(outputs, dict) or set(outputs) != {"train.jsonl", "dev.jsonl", "dev_controls.jsonl"}:
        raise qualify.GateError("Tokenized dataset file inventory differs")
    for name, expected in outputs.items():
        if qualify.sha256(qualify.regular_file(directory / name)) != expected:
            raise qualify.GateError(f"Tokenized dataset file changed: {name}")
    train = read_jsonl(directory / "train.jsonl")
    dev = read_jsonl(directory / "dev.jsonl")
    controls = read_jsonl(directory / "dev_controls.jsonl")
    if (len(train), len(dev), len(controls)) != (TRAIN_COUNT, DEV_COUNT, CONTROL_COUNT):
        raise qualify.GateError("Expected 136 TRAIN, 36 positive DEV, and 4 separate controls")
    all_ids = [row.get("id") for row in train + dev + controls]
    if len(set(all_ids)) != len(all_ids):
        raise qualify.GateError("Dataset IDs are not unique")
    for split, rows in (("TRAIN", train), ("DEV", dev)):
        for row in rows:
            validate_supervised_row(row, split, prep, token_hash)
    if {row["family"] for row in train} & {row["family"] for row in dev}:
        raise qualify.GateError("TRAIN and DEV share a scenario family")
    if any(row.get("split") != "DEV_CONTROL" or row.get("training_ready") is not False
           for row in controls):
        raise qualify.GateError("DEV controls were mislabeled as positive targets")
    audit = {"dataset_manifest_sha256": qualify.sha256(manifest_path),
             "tokenizer_manifest_sha256": token_hash,
             "paired_revision": manifest.get("paired_revision"),
             "train_rows": len(train), "dev_likelihood_rows": len(dev),
             "dev_controls_excluded": len(controls),
             "train_families": len({row["family"] for row in train}),
             "dev_families": len({row["family"] for row in dev}),
             "max_full_tokens": max(len(row["input_ids"]) for row in train + dev),
             "source_hashes": {name: prep[name] for name in (
                 "train_yaml_sha256", "train_preview_sha256", "renderer_sha256")}}
    return train, dev, audit


def qualification_receipt(path: Path, preset: str, identity_hash: str,
                          tokenizer_hash: str, use_ple_patch: bool = False) -> dict:
    receipt = qualify.json_file(qualify.regular_file(qualify.within_local(path)))
    required = (receipt.get("status"), receipt.get("rank"), receipt.get("target_preset"),
                receipt.get("optimizer_updates"), receipt.get("adapter_reload_verified"),
                receipt.get("gradient_checkpointing"), receipt.get("all_40_layers_changed"))
    if required != ("passed", 16, preset, 1, True, True, True):
        raise qualify.GateError("A passing rank-16 same-preset one-step diagnostic is required")
    if receipt.get("identity", {}).get("manifest_sha256") != identity_hash:
        raise qualify.GateError("Diagnostic used another model identity")
    if receipt.get("row", {}).get("tokenizer_manifest_sha256") != tokenizer_hash:
        raise qualify.GateError("Diagnostic used another tokenizer")
    patched = receipt.get("training_patch")
    if bool(patched) != use_ple_patch:
        raise qualify.GateError("Diagnostic used another gradient patch mode")
    if use_ple_patch:
        if patched.get("sha256") != qualify.PLE_PATCH_SHA256:
            raise qualify.GateError("Diagnostic used another PLE checkpoint patch")
        probe = receipt.get("ple_probe")
        if not isinstance(probe, dict) or \
                qualify.validate_ple_probe(Path(probe["path"])) != probe:
            raise qualify.GateError("Diagnostic tiny PLE probe receipt differs")
    if receipt.get("memory", {}).get("passes_conservative_floor") is not True:
        raise qualify.GateError("Diagnostic memory floor does not fit the Mini")
    return {"qualification_result_sha256": qualify.sha256(path),
            "qualification_targets": receipt.get("targets"),
            "measured_one_step_wall_seconds": receipt.get("one_step_wall_seconds"),
            "measured_mlx_peak_bytes": receipt.get("mlx_memory_after_step", {}).get("peak_bytes")}


def check_hpo_access(lease_file: Path, model_dir: Path) -> dict:
    lease = qualify.check_lease(lease_file, model_dir, owner="qwen4-hpo")
    foreign = qualify.check_foreign_workloads()
    return {"lease": lease, "foreign_guard": foreign}


def summarize_dev(rows: list[dict]) -> dict:
    families = {}
    pooled_action_sum = pooled_action_tokens = 0
    pooled_suffix_sum = pooled_suffix_tokens = 0
    if len(rows) != DEV_COUNT:
        raise qualify.GateError("All 36 ordered positive DEV rows are required")
    for row in rows:
        required = {"id", "family", "action_nll_sum", "action_tokens",
                    "full_suffix_nll_sum", "full_suffix_tokens"}
        if set(row) != required:
            raise qualify.GateError("DEV metric fields differ")
        a, at = row["action_nll_sum"], row["action_tokens"]
        s, st = row["full_suffix_nll_sum"], row["full_suffix_tokens"]
        if (type(at) is not int or at < 1 or type(st) is not int or st < at or
                any(isinstance(v, bool) or not isinstance(v, (int, float)) or
                    not math.isfinite(v) or v < 0 for v in (a, s)) or
                s + max(1e-6, 1e-7 * max(a, s, 1)) < a):
            raise qualify.GateError("Invalid DEV likelihood value")
        family = families.setdefault(row["family"], {"nll": 0.0, "tokens": 0})
        family["nll"] += a
        family["tokens"] += at
        pooled_action_sum += a
        pooled_action_tokens += at
        pooled_suffix_sum += s
        pooled_suffix_tokens += st
    family_losses = {name: value["nll"] / value["tokens"]
                     for name, value in sorted(families.items())}
    return {PRIMARY: sum(family_losses.values()) / len(family_losses),
            "family_action_token_nll": family_losses,
            "pooled_action_token_nll": pooled_action_sum / pooled_action_tokens,
            "pooled_full_suffix_token_nll": pooled_suffix_sum / pooled_suffix_tokens,
            "action_tokens": pooled_action_tokens,
            "full_suffix_tokens": pooled_suffix_tokens,
            "families": len(family_losses), "rows": len(rows)}


def choose(candidates: list[dict]) -> dict:
    if [(row.get("rank"), row.get("epoch")) for row in candidates] != list(GRID):
        raise qualify.GateError("Selection needs complete ordered 4/8/16 × 1/2/3 grid")
    scored = []
    for row in candidates:
        if row.get("status") != "complete" or row.get("development_no_optimizer_updates") is not True:
            raise qualify.GateError("A candidate is incomplete or DEV updated the optimizer")
        summary = summarize_dev(row["development_rows"])
        scored.append({"rank": row["rank"], "epoch": row["epoch"],
                       "adapter_path": row["adapter_path"],
                       "adapter_sha256": row["adapter_sha256"], **summary})
    winner = min(scored, key=lambda row: (row[PRIMARY], row["rank"], row["epoch"]))
    return {"schema": "research5.qwen4-supervised-selection.v1", "criterion": PRIMARY,
            "winner": {key: winner[key] for key in ("rank", "epoch", PRIMARY,
                                                   "adapter_path", "adapter_sha256")},
            "tested_candidates": scored, "selection_uses_development_only": True,
            "controls_excluded": True, "reference_reasoning_conditioned": True,
            "action_eos_included": True, "tie_break": ["lower_rank", "fewer_epochs"],
            "additional_refit": False}


def compare_dev_replay(saved: list[dict], replayed: list[dict], tolerance: float = 1e-3) -> dict:
    if len(saved) != DEV_COUNT or len(replayed) != DEV_COUNT:
        raise qualify.GateError("Winner reload needs all 36 positive DEV rows")
    largest = 0.0
    for original, again in zip(saved, replayed):
        if (original["id"], original["family"], original["action_tokens"],
                original["full_suffix_tokens"]) != (
                    again["id"], again["family"], again["action_tokens"],
                    again["full_suffix_tokens"]):
            raise qualify.GateError("Winner reload DEV row identity or mask differs")
        for name in ("action_nll_sum", "full_suffix_nll_sum"):
            difference = abs(original[name] - again[name])
            if not math.isfinite(difference):
                raise qualify.GateError("Winner reload DEV NLL is nonfinite")
            largest = max(largest, difference)
    if largest > tolerance:
        raise qualify.GateError(f"Winner reload DEV NLL differs (max {largest:g})")
    before = summarize_dev(saved)[PRIMARY]
    after = summarize_dev(replayed)[PRIMARY]
    if abs(before - after) > tolerance:
        raise qualify.GateError("Winner reload equal-family metric differs")
    return {"dev_rows_replayed": DEV_COUNT, "max_row_nll_abs_difference": largest,
            "equal_family_nll_before": before, "equal_family_nll_after": after,
            "tolerance": tolerance}


def causal_mask(length: int, prompt_tokens: int) -> list[int]:
    if not 0 < prompt_tokens < length <= qualify.MAX_TOKENS:
        raise qualify.GateError("Invalid causal loss boundary")
    return [1 if index >= prompt_tokens else 0 for index in range(length)]


def _mlx_loss(model, ids: list[int], prompt_tokens: int):
    import mlx.core as mx
    import mlx.nn as nn

    tokens = mx.array(ids, dtype=mx.int32)
    logits = qualify.model_logits(model, tokens[:-1][None, :])
    labels = tokens[1:][None, :]
    mask = mx.array(causal_mask(len(ids), prompt_tokens)[1:],
                    dtype=mx.float32)[None, :]
    per_token = nn.losses.cross_entropy(logits, labels, reduction="none")
    return mx.sum(per_token * mask) / (len(ids) - prompt_tokens)


def guarded_rows(rows: list[dict], access_check=None):
    for row in rows:
        if access_check is not None:
            access_check()
        yield row


def score_dev(model, rows: list[dict], access_check=None) -> list[dict]:
    import mlx.core as mx
    import mlx.nn as nn

    model.eval()
    scored = []
    for row in guarded_rows(rows, access_check):
        ids = row["input_ids"]
        tokens = mx.array(ids, dtype=mx.int32)
        logits = qualify.model_logits(model, tokens[:-1][None, :])
        ce = nn.losses.cross_entropy(logits, tokens[1:][None, :], reduction="none")
        action_start = row["action_start_token"]
        action_end = row["action_end_token_exclusive"]
        suffix_start = row["full_suffix_start_token"]
        suffix_end = row["full_suffix_end_token_exclusive"]
        action_nll = float(mx.sum(ce[0, action_start - 1: action_end - 1]).item())
        suffix_nll = float(mx.sum(ce[0, suffix_start - 1: suffix_end - 1]).item())
        scored.append({"id": row["id"], "family": row["family"],
                       "action_nll_sum": action_nll,
                       "action_tokens": action_end - action_start,
                       "full_suffix_nll_sum": suffix_nll,
                       "full_suffix_tokens": suffix_end - suffix_start})
        mx.clear_cache()
    return scored


def save_epoch(model, optimizer, attempt: Path, rank: int, epoch: int,
               lora_config: dict, dev_rows: list[dict], probe_row: dict,
               update_count: int) -> dict:
    import mlx.core as mx
    from mlx.utils import tree_flatten

    epoch_dir = attempt / f"epoch{epoch:02d}"
    epoch_dir.mkdir(exist_ok=False)
    adapter_dir = epoch_dir / "adapters"
    adapter_dir.mkdir()
    weights = dict(tree_flatten(model.trainable_parameters()))
    tensor_path = adapter_dir / "adapters.safetensors"
    mx.save_safetensors(str(tensor_path), weights)
    probe_ids = mx.array(probe_row["input_ids"][:min(probe_row["prompt_tokens"], 32)],
                         dtype=mx.int32)[None, :]
    logit_reference = qualify.model_logits(model, probe_ids)[0, -1, :]
    logit_path = epoch_dir / "LOGIT_REFERENCE.safetensors"
    mx.save_safetensors(str(logit_path), {"final_logits": logit_reference})
    optimizer_path = epoch_dir / "optimizer.safetensors"
    mx.eval(optimizer.state)
    mx.save_safetensors(str(optimizer_path), tree_flatten(optimizer.state, destination={}))
    qualify.write_once(adapter_dir / "adapter_config.json", {
        "fine_tune_type": "lora", "num_layers": 40,
        "lora_parameters": lora_config, "rank": rank,
        "source": "Research5 Qwen4 prospective supervised HPO candidate",
    })
    metrics_path = epoch_dir / "DEV_ROWS.jsonl"
    with metrics_path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in dev_rows:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    summary = summarize_dev(dev_rows)
    candidate = {"status": "complete", "rank": rank, "epoch": epoch,
                 "optimizer_updates": update_count,
                 "development_no_optimizer_updates": True,
                 "adapter_path": str(tensor_path),
                 "adapter_sha256": qualify.sha256(tensor_path),
                 "adapter_config_sha256": qualify.sha256(adapter_dir / "adapter_config.json"),
                 "optimizer_path": str(optimizer_path),
                 "optimizer_sha256": qualify.sha256(optimizer_path),
                 "logit_reference_path": str(logit_path),
                 "logit_reference_sha256": qualify.sha256(logit_path),
                 "dev_rows_sha256": qualify.sha256(metrics_path),
                 "development_rows": dev_rows, "summary": summary}
    qualify.write_once(epoch_dir / "CANDIDATE.json", candidate)
    return candidate


def checkpoint_records(output: Path, rank: int) -> list[dict]:
    ledger = output / "CHECKPOINTS.jsonl"
    if not ledger.exists():
        return []
    records = read_jsonl(ledger)
    if len(records) > 3:
        raise qualify.GateError("More than three epoch checkpoint receipts")
    for epoch, record in enumerate(records, 1):
        if record.get("epoch") != epoch or record.get("rank") != rank or \
                record.get("optimizer_updates") != epoch * TRAIN_COUNT:
            raise qualify.GateError("Checkpoint ledger has an out-of-order epoch")
        candidate_path = qualify.within_local(Path(record["candidate_path"]))
        if not candidate_path.is_relative_to(output) or \
                qualify.sha256(qualify.regular_file(candidate_path)) != record["candidate_sha256"]:
            raise qualify.GateError("Checkpoint candidate path or hash differs")
        candidate = qualify.json_file(candidate_path)
        if (candidate.get("epoch"), candidate.get("rank"), candidate.get("status")) != (
                epoch, rank, "complete"):
            raise qualify.GateError("Checkpoint candidate identity differs")
        for field, digest in (("adapter_path", "adapter_sha256"),
                              ("optimizer_path", "optimizer_sha256"),
                              ("logit_reference_path", "logit_reference_sha256")):
            artifact = qualify.within_local(Path(candidate[field]))
            if not artifact.is_relative_to(output) or \
                    qualify.sha256(qualify.regular_file(artifact)) != candidate[digest]:
                raise qualify.GateError(f"Checkpoint {field} changed")
        adapter_config = qualify.regular_file(Path(candidate["adapter_path"]).parent /
                                              "adapter_config.json")
        dev_rows = qualify.regular_file(candidate_path.parent / "DEV_ROWS.jsonl")
        if (qualify.sha256(adapter_config) != candidate.get("adapter_config_sha256") or
                qualify.sha256(dev_rows) != candidate.get("dev_rows_sha256")):
            raise qualify.GateError("Saved adapter config or DEV score rows changed")
    return records


def append_checkpoint(output: Path, record: dict) -> None:
    ledger = output / "CHECKPOINTS.jsonl"
    mode = "a" if ledger.exists() else "x"
    with ledger.open(mode, encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def validate_adam_state_metadata(saved_state: dict, trainable_names: set[str],
                                 updates: int) -> None:
    expected_moments = {f"{name}.{moment}" for name in trainable_names
                        for moment in ("m", "v")}
    if (not expected_moments <= set(saved_state) or
            "step" not in saved_state or "learning_rate" not in saved_state or
            int(saved_state["step"].item()) != updates or
            not math.isclose(float(saved_state["learning_rate"].item()),
                             qualify.LR, rel_tol=1e-5, abs_tol=1e-10)):
        raise qualify.GateError("Saved Adam moments, step or learning rate differ")


def restore_epoch(model, optimizer, candidate: dict, probe_row: dict) -> dict:
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten

    saved = mx.load(str(qualify.within_local(Path(candidate["adapter_path"]))))
    current = dict(tree_flatten(model.trainable_parameters()))
    if set(saved) != set(current) or any(saved[name].shape != value.shape
                                        for name, value in current.items()):
        raise qualify.GateError("Saved adapter tensor inventory differs from fresh base")
    model.load_weights(list(saved.items()), strict=False)
    reloaded = dict(tree_flatten(model.trainable_parameters()))
    mx.eval([value for value in reloaded.values()])
    if set(reloaded) != set(saved) or any(
            not bool(mx.all(reloaded[name] == value).item())
            for name, value in saved.items()):
        raise qualify.GateError("Restored adapter values differ from saved epoch")
    optimizer_path = qualify.within_local(Path(candidate["optimizer_path"]))
    saved_state = mx.load(str(optimizer_path))
    validate_adam_state_metadata(saved_state, set(saved),
                                 candidate["optimizer_updates"])
    optimizer.state = tree_unflatten(saved_state)
    reloaded_state = tree_flatten(optimizer.state, destination={})
    mx.eval(model.trainable_parameters(), optimizer.state)
    if set(reloaded_state) != set(saved_state) or any(
            not bool(mx.all(reloaded_state[name] == value).item())
            for name, value in saved_state.items()):
        raise qualify.GateError("Restored Adam state differs from saved epoch")
    model.eval()
    prefix = mx.array(probe_row["input_ids"][:min(probe_row["prompt_tokens"], 32)],
                      dtype=mx.int32)[None, :]
    logits = qualify.model_logits(model, prefix)[0, -1, :]
    reference_path = qualify.within_local(Path(candidate["logit_reference_path"]))
    reference = mx.load(str(reference_path))["final_logits"]
    if logits.shape != reference.shape:
        raise qualify.GateError("Restored fixed-token logit shape differs")
    logit_max_abs = float(mx.max(mx.abs(logits.astype(mx.float32) -
                                        reference.astype(mx.float32))).item())
    if not math.isfinite(logit_max_abs) or logit_max_abs > 1e-3:
        raise qualify.GateError(f"Restored fixed-token logits differ: {logit_max_abs:g}")
    return {"adapter_values_exact": True, "adam_state_exact": True,
            "adam_step": candidate["optimizer_updates"],
            "fixed_token_logit_max_abs": logit_max_abs}


def train_rank(args, output: Path, attempt: Path, train: list, dev: list, audit: dict,
               identity: dict, qualification: dict, host: dict) -> dict:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    qualify.install_patch(qualify.regular_file(qualify.within_local(args.patch_file)))
    import mlx_lm

    lora_runtime = qualify.inspect_lora_runtime()
    training_patch = (qualify.checked_ple_checkpoint_patch()[1]
                      if args.ple_checkpoint_patch else None)
    model, tokenizer = mlx_lm.load(str(qualify.within_local(args.model_dir)), lazy=False)
    check_hpo_access(args.lease_file, args.model_dir)
    for row in train + dev:
        qualify.validate_runtime_tokenizer(tokenizer, row)
        action = tokenizer.decode(row["input_ids"][row["action_start_token"]:row["eos_position"]],
                                  skip_special_tokens=False)
        if action != row["messages"][-1]["content"] or \
                json.loads(action) != row["target_action"]:
            raise qualify.GateError(f"Action token span differs: {row['id']}")
    text = qualify.text_config(qualify.json_file(args.model_dir / "config.json"))
    layers, targets, lora_config = qualify.audit_targets(model, text, args.rank, args.preset)
    targets["mapping_sha256"] = hashlib.sha256(json.dumps(
        targets["per_layer"], sort_keys=True).encode()).hexdigest()
    if targets["mapping_sha256"] != qualification["qualification_targets"]:
        raise qualify.GateError("HPO target map differs from passing one-step diagnostic")
    targets_path = output / "TARGETS.json"
    if targets_path.exists():
        if qualify.json_file(targets_path) != targets:
            raise qualify.GateError("Resumed rank target inventory differs")
    else:
        qualify.write_once(targets_path, targets)
    # The R4 seed must control LoRA-A initialization, which happens at attach.
    mx.random.seed(SEED)
    adapter, params = qualify.adapter_inventory(model, layers, targets, lora_config)
    memory = qualify.estimate_memory(adapter, host["physical_memory_bytes"],
                                     qualify.inspect_shards(args.model_dir)["total_shard_bytes"])
    memory_path = output / "MEMORY.json"
    if memory_path.exists():
        previous = qualify.json_file(memory_path)
        if any(previous.get(key) != value for key, value in (
                ("attached_modules", adapter["attached_modules"]),
                ("trainable_elements", adapter["trainable_elements"]),
                ("base_shard_bytes", memory["base_shard_bytes"]))):
            raise qualify.GateError("Resumed rank memory inventory differs")
    else:
        qualify.write_once(memory_path, {**memory, **adapter})
    if not memory["passes_conservative_floor"]:
        raise qualify.GateError("HPO adapter/Adam lower-bound memory gate failed")
    del params
    checkpoints = checkpoint_records(output, args.rank)
    completed_epoch = len(checkpoints)
    restore = qualify.enable_gradient_checkpointing(
        layers, ple_patch=args.ple_checkpoint_patch)
    optimizer = optim.Adam(learning_rate=qualify.LR)
    value_and_grad = nn.value_and_grad(model, _mlx_loss)
    progress_path = attempt / "UPDATES.jsonl"
    updates = completed_epoch * TRAIN_COUNT
    if checkpoints:
        check_hpo_access(args.lease_file, args.model_dir)
        candidate = qualify.json_file(Path(checkpoints[-1]["candidate_path"]))
        restoration = restore_epoch(model, optimizer, candidate, dev[0])
        qualify.write_once(attempt / "RESTORE_VERIFIED.json", restoration)
    started = time.perf_counter()
    try:
        with progress_path.open("x", encoding="utf-8", newline="\n") as progress:
            for epoch in range(completed_epoch + 1, 4):
                check_hpo_access(args.lease_file, args.model_dir)
                order = list(range(TRAIN_COUNT))
                random.Random(SEED + epoch).shuffle(order)
                model.train()
                for index in order:
                    check_hpo_access(args.lease_file, args.model_dir)
                    if time.perf_counter() - started > args.max_wall_seconds:
                        raise qualify.GateError("Rank trajectory exceeded its preregistered wall-time cap")
                    row = train[index]
                    loss, grads = value_and_grad(model, row["input_ids"], row["prompt_tokens"])
                    mx.eval(loss, grads)
                    value = float(loss.item())
                    if not math.isfinite(value):
                        raise qualify.GateError(f"Nonfinite loss at update {updates + 1}")
                    check_hpo_access(args.lease_file, args.model_dir)
                    optimizer.update(model, grads)
                    mx.eval(model.parameters(), optimizer.state)
                    updates += 1
                    progress.write(json.dumps({"update": updates, "epoch": epoch,
                        "row_id": row["id"], "loss": value,
                        "mlx_memory": qualify.mlx_memory(mx)},
                        sort_keys=True, allow_nan=False) + "\n")
                    progress.flush()
                    os.fsync(progress.fileno())
                    mx.clear_cache()
                if updates != epoch * TRAIN_COUNT:
                    raise qualify.GateError("Epoch update count differs")
                before_dev = updates
                check_hpo_access(args.lease_file, args.model_dir)
                dev_rows = score_dev(model, dev, lambda: check_hpo_access(
                    args.lease_file, args.model_dir))
                if updates != before_dev:
                    raise qualify.GateError("Development scoring changed optimizer update count")
                check_hpo_access(args.lease_file, args.model_dir)
                candidate = save_epoch(model, optimizer, attempt, args.rank, epoch,
                                       lora_config, dev_rows, dev[0], updates)
                candidate_path = attempt / f"epoch{epoch:02d}" / "CANDIDATE.json"
                checkpoint = {"rank": args.rank, "epoch": epoch,
                              "optimizer_updates": updates,
                              "candidate_path": str(candidate_path),
                              "candidate_sha256": qualify.sha256(candidate_path)}
                append_checkpoint(output, checkpoint)
                checkpoints.append(checkpoint)
                check_hpo_access(args.lease_file, args.model_dir)
    finally:
        restore()
        del model, tokenizer, optimizer
        gc.collect()
        mx.clear_cache()
    if updates != 3 * TRAIN_COUNT or len(checkpoints) != 3:
        raise qualify.GateError("Incomplete three-epoch rank trajectory")
    return {"status": "complete", "rank": args.rank, "target_preset": args.preset,
            "identity": identity, "qualification": qualification,
            "lora_runtime": lora_runtime,
            "training_patch": training_patch,
            "dataset": audit, "optimizer_updates": updates,
            "gradient_checkpointing": True,
            "three_epoch_candidates": checkpoints,
            "no_additional_refit": True, "wall_seconds": time.perf_counter() - started}


def select_grid(args, output: Path) -> dict:
    if not all((args.rank4_run, args.rank8_run, args.rank16_run)):
        raise qualify.GateError("Selection requires completed rank-4, rank-8 and rank-16 runs")
    rank_runs = []
    candidates = []
    for rank, path in ((4, args.rank4_run), (8, args.rank8_run), (16, args.rank16_run)):
        path = qualify.within_local(path)
        result = qualify.json_file(qualify.regular_file(path / "RESULT.json"))
        if (result.get("status"), result.get("rank"), result.get("target_preset"),
                result.get("optimizer_updates"), result.get("gradient_checkpointing")) != (
                    "complete", rank, args.preset, 3 * TRAIN_COUNT, True):
            raise qualify.GateError(f"Rank-{rank} trajectory is not complete")
        rank_runs.append({"rank": rank, "path": str(path),
                          "result_sha256": qualify.sha256(path / "RESULT.json"),
                          "result": result})
        entries = result.get("three_epoch_candidates")
        records = checkpoint_records(path, rank)
        if not isinstance(entries, list) or len(entries) != 3 or entries != records:
            raise qualify.GateError(f"Rank-{rank} lacks three immutable epochs")
        for epoch, entry in enumerate(records, 1):
            candidate_path = qualify.within_local(Path(entry["candidate_path"]))
            if (not candidate_path.is_relative_to(path) or
                    qualify.sha256(qualify.regular_file(candidate_path)) != entry["candidate_sha256"]):
                raise qualify.GateError("Candidate manifest path or hash differs")
            candidate = qualify.json_file(candidate_path)
            adapter_path = qualify.within_local(Path(candidate["adapter_path"]))
            if (candidate.get("rank"), candidate.get("epoch")) != (rank, epoch) or \
                    qualify.sha256(qualify.regular_file(adapter_path)) != candidate["adapter_sha256"]:
                raise qualify.GateError("Candidate checkpoint identity differs")
            candidates.append(candidate)
    identity_hashes = {r["result"]["identity"]["manifest_sha256"] for r in rank_runs}
    dataset_hashes = {r["result"]["dataset"]["dataset_manifest_sha256"] for r in rank_runs}
    qualification_hashes = {r["result"]["qualification"]["qualification_result_sha256"] for r in rank_runs}
    training_patches = {((r["result"].get("training_patch") or {}).get("sha256"))
                        for r in rank_runs}
    if any(len(values) != 1 for values in (identity_hashes, dataset_hashes,
                                            qualification_hashes, training_patches)):
        raise qualify.GateError("Rank trajectories do not share one model, dataset, diagnostic and patch")
    patch_sha = next(iter(training_patches))
    if bool(patch_sha) != args.ple_checkpoint_patch:
        raise qualify.GateError("Selection gradient patch mode differs from rank trajectories")
    selected = choose(candidates)
    selected.update({"identity_manifest_sha256": next(iter(identity_hashes)),
                     "target_preset": args.preset,
                     "dataset_manifest_sha256": next(iter(dataset_hashes)),
                     "qualification_result_sha256": next(iter(qualification_hashes)),
                     "training_patch_sha256": patch_sha,
                     "rank_run_sha256": {str(r["rank"]): r["result_sha256"] for r in rank_runs},
                     "selected_checkpoint_frozen": True,
                     "winner_reload_required_before_use": True,
                     "study_result": False,
                     "scope": "Development-only prospective Qwen4 HPO selection; saved winner reload and final Game evaluation remain gates."})
    qualify.write_once(output / "SELECTION.json", selected)
    return selected


def verify_winner(args, output: Path) -> dict:
    required = (args.selection_run, args.winner_rank_run, args.dataset_dir,
                args.tokenizer_manifest, args.qualification_result, args.model_dir,
                args.identity_manifest, args.patch_file, args.lease_file)
    if any(value is None for value in required):
        raise qualify.GateError("Winner verification needs selection, rank run, dataset, model and Mac lease")
    selection_dir = qualify.within_local(args.selection_run)
    selected_path = qualify.regular_file(selection_dir / "SELECTION.json")
    selected = qualify.json_file(selected_path)
    if selected.get("schema") != "research5.qwen4-supervised-selection.v1" or \
            selected.get("target_preset") != args.preset or \
            selected.get("winner_reload_required_before_use") is not True or \
            bool(selected.get("training_patch_sha256")) != args.ple_checkpoint_patch:
        raise qualify.GateError("Selection does not require or describe a winner reload")
    winner = selected["winner"]
    rank, epoch = winner["rank"], winner["epoch"]
    rank_run = qualify.within_local(args.winner_rank_run)
    rank_result_path = qualify.regular_file(rank_run / "RESULT.json")
    if qualify.sha256(rank_result_path) != selected["rank_run_sha256"].get(str(rank)):
        raise qualify.GateError("Winner rank run differs from frozen selection")
    records = checkpoint_records(rank_run, rank)
    candidate_path = qualify.within_local(Path(records[epoch - 1]["candidate_path"]))
    candidate = qualify.json_file(candidate_path)
    adapter_path = qualify.within_local(Path(candidate["adapter_path"]))
    if (str(adapter_path), candidate["adapter_sha256"]) != (
            winner["adapter_path"], winner["adapter_sha256"]):
        raise qualify.GateError("Winner adapter path or hash differs")
    train, dev, dataset = load_dataset(args.dataset_dir, args.tokenizer_manifest)
    if dataset["dataset_manifest_sha256"] != selected["dataset_manifest_sha256"]:
        raise qualify.GateError("Winner tokenized DEV dataset differs")
    model_dir = qualify.within_local(args.model_dir)
    patch = qualify.regular_file(qualify.within_local(args.patch_file))
    identity = qualify.validate_identity(args.identity_manifest, model_dir, patch)
    if identity["manifest_sha256"] != selected["identity_manifest_sha256"] or \
            identity["revision"] != dataset["paired_revision"]:
        raise qualify.GateError("Winner model identity differs")
    qualification = qualification_receipt(args.qualification_result, args.preset,
                                           identity["manifest_sha256"],
                                           dataset["tokenizer_manifest_sha256"],
                                           args.ple_checkpoint_patch)
    if qualification["qualification_result_sha256"] != selected["qualification_result_sha256"]:
        raise qualify.GateError("Winner diagnostic differs")
    host = qualify.host_check()
    access = check_hpo_access(args.lease_file, model_dir)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    qualify.install_patch(patch)
    import mlx.core as mx
    import mlx_lm
    from mlx.utils import tree_flatten

    lora_runtime = qualify.inspect_lora_runtime()
    training_patch = (qualify.checked_ple_checkpoint_patch()[1]
                      if args.ple_checkpoint_patch else None)
    model, tokenizer = mlx_lm.load(str(model_dir),
                                   adapter_path=str(adapter_path.parent), lazy=False)
    for row in dev:
        qualify.validate_runtime_tokenizer(tokenizer, row)
    saved = mx.load(str(adapter_path))
    loaded = {name: value for name, value in tree_flatten(model.parameters())
              if name.endswith((".lora_a", ".lora_b"))}
    if set(saved) != set(loaded) or any(saved[name].shape != value.shape
                                            for name, value in loaded.items()):
        raise qualify.GateError("Winner reload LoRA inventory differs")
    adapter_max_abs = 0.0
    for name, value in loaded.items():
        adapter_max_abs = max(adapter_max_abs, float(mx.max(mx.abs(
            value.astype(mx.float32) - saved[name].astype(mx.float32))).item()))
    if adapter_max_abs != 0:
        raise qualify.GateError("Winner reload LoRA tensor values differ")
    check_hpo_access(args.lease_file, model_dir)
    first = dev[0]
    prefix = mx.array(first["input_ids"][: min(first["prompt_tokens"], 32)],
                      dtype=mx.int32)[None, :]
    logits = qualify.model_logits(model, prefix)[0, -1, :]
    reference = mx.load(str(qualify.within_local(
        Path(candidate["logit_reference_path"]))))["final_logits"]
    if reference.shape != logits.shape:
        raise qualify.GateError("Winner reload logit shape differs")
    logit_max_abs = float(mx.max(mx.abs(logits.astype(mx.float32) -
                                        reference.astype(mx.float32))).item())
    if not math.isfinite(logit_max_abs) or logit_max_abs > 1e-3:
        raise qualify.GateError(f"Winner fixed-token logits differ: {logit_max_abs:g}")
    check_hpo_access(args.lease_file, model_dir)
    replayed = score_dev(model, dev, lambda: check_hpo_access(
        args.lease_file, model_dir))
    parity = compare_dev_replay(candidate["development_rows"], replayed)
    del model, tokenizer
    gc.collect()
    mx.clear_cache()
    verified = {"schema": "research5.qwen4-hpo-winner-reload.v1",
                "status": "verified", "selection_sha256": qualify.sha256(selected_path),
                "candidate_sha256": qualify.sha256(candidate_path),
                "adapter_sha256": winner["adapter_sha256"],
                "adapter_tensor_max_abs": adapter_max_abs,
                "fixed_token_logit_max_abs": logit_max_abs,
                "development_parity": parity, "optimizer_updates": 0,
                "lora_runtime": lora_runtime,
                "training_patch": training_patch,
                "host": host, "access": access,
                "scope": "Saved HPO checkpoint reload only; held-out Game evaluation remains required."}
    qualify.write_once(output / "WINNER_VERIFIED.json", verified)
    return verified


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("audit", "train", "select", "verify-winner"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--preset", choices=qualify.PRESETS, required=True)
    parser.add_argument("--rank", type=int, choices=(4, 8, 16))
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--tokenizer-manifest", type=Path)
    parser.add_argument("--qualification-result", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--identity-manifest", type=Path)
    parser.add_argument("--patch-file", type=Path)
    parser.add_argument("--lease-file", type=Path)
    parser.add_argument("--rank4-run", type=Path)
    parser.add_argument("--rank8-run", type=Path)
    parser.add_argument("--rank16-run", type=Path)
    parser.add_argument("--selection-run", type=Path)
    parser.add_argument("--winner-rank-run", type=Path)
    parser.add_argument("--ple-checkpoint-patch", action="store_true",
                        help="Use the same proved PLE checkpoint wrapper as the one-step diagnostic")
    parser.add_argument("--max-wall-seconds", type=int, default=12 * 3600)
    parser.add_argument("--resume", action="store_true",
                        help="Resume only from a verified complete epoch of this rank run")
    args = parser.parse_args()
    if args.resume and args.mode != "train":
        parser.error("--resume applies only to rank training")
    output = existing_run_dir(args.run_dir) if args.resume else new_run_dir(args.run_dir)
    attempt = new_attempt_dir(output) if args.mode == "train" else None
    receipt = {"schema": "research5.qwen4-supervised-hpo-run.v1",
               "status": "in_progress", "mode": args.mode,
               "target_preset": args.preset, "started_utc": qualify.utc(),
               "resumed": args.resume,
               "attempt": attempt.name if attempt is not None else None}
    try:
        if args.mode == "select":
            selected = select_grid(args, output)
            receipt.update(status="complete", selection_sha256=qualify.sha256(
                output / "SELECTION.json"), winner=selected["winner"])
        elif args.mode == "verify-winner":
            verified = verify_winner(args, output)
            receipt.update(status="winner_reload_verified",
                           verification_sha256=qualify.sha256(output / "WINNER_VERIFIED.json"),
                           selection_sha256=verified["selection_sha256"])
        else:
            if args.dataset_dir is None or args.tokenizer_manifest is None:
                raise qualify.GateError("Audit/train requires the sealed tokenized dataset and tokenizer manifest")
            train, dev, audit = load_dataset(args.dataset_dir, args.tokenizer_manifest)
            if args.mode == "audit":
                qualify.write_once(output / "DATASET_AUDIT.json", audit)
                receipt["dataset"] = audit
                receipt["status"] = "audit_passed_no_model_load"
            else:
                if args.rank is None or any(value is None for value in (
                        args.model_dir, args.patch_file, args.lease_file,
                        args.identity_manifest, args.qualification_result)):
                    raise qualify.GateError("Rank training requires rank, model, patch, identity, diagnostic and lease")
                args.model_dir = qualify.within_local(args.model_dir)
                identity_manifest = qualify.json_file(qualify.within_local(args.identity_manifest))
                identity_hash = qualify.sha256(args.identity_manifest)
                if identity_manifest.get("repo_id") != qualify.MODEL_ID or \
                        identity_manifest.get("revision") != audit["paired_revision"]:
                    raise qualify.GateError("Dataset paired model revision differs from MLX identity")
                qualification = qualification_receipt(args.qualification_result, args.preset,
                                                       identity_hash, audit["tokenizer_manifest_sha256"],
                                                       args.ple_checkpoint_patch)
                patch_path = qualify.regular_file(qualify.within_local(args.patch_file))
                identity = qualify.validate_identity(args.identity_manifest,
                                                     args.model_dir, patch_path)
                if identity["manifest_sha256"] != identity_hash:
                    raise qualify.GateError("Model identity changed during HPO preflight")
                access = check_hpo_access(args.lease_file, args.model_dir)
                host = qualify.host_check()
                run_manifest = {"schema": "research5.qwen4-hpo-trajectory.v1",
                                "rank": args.rank, "target_preset": args.preset,
                                "model_dir": str(args.model_dir),
                                "identity_manifest_sha256": identity_hash,
                                "dataset_manifest_sha256": audit["dataset_manifest_sha256"],
                                "qualification_result_sha256": qualification["qualification_result_sha256"],
                                "tokenizer_manifest_sha256": audit["tokenizer_manifest_sha256"],
                                "seed": SEED, "max_wall_seconds_per_attempt": args.max_wall_seconds,
                                "trainer_sha256": qualify.sha256(Path(__file__)),
                                "qualifier_sha256": qualify.sha256(Path(qualify.__file__))}
                manifest_path = output / "RUN_MANIFEST.json"
                if args.resume:
                    if qualify.json_file(qualify.regular_file(manifest_path)) != run_manifest:
                        raise qualify.GateError("Resumed rank trajectory source/protocol differs")
                else:
                    qualify.write_once(manifest_path, run_manifest)
                audit_path = output / "DATASET_AUDIT.json"
                if audit_path.exists():
                    if qualify.json_file(audit_path) != audit:
                        raise qualify.GateError("Resumed tokenized dataset differs")
                else:
                    qualify.write_once(audit_path, audit)
                os.environ["HF_HUB_OFFLINE"] = "1"
                os.environ["TRANSFORMERS_OFFLINE"] = "1"
                rank_result = train_rank(args, output, attempt, train, dev, audit,
                                         identity, qualification, host)
                receipt.update(rank_result, access=access)
        receipt["finished_utc"] = qualify.utc()
        if attempt is not None:
            qualify.write_once(attempt / "ATTEMPT_RESULT.json", receipt)
        qualify.write_once(output / "RESULT.json", receipt)
        return 0
    except Exception as exc:
        receipt.update(status="failed", error_type=type(exc).__name__, error=str(exc),
                       traceback=traceback.format_exc(limit=6), finished_utc=qualify.utc())
        failure_path = attempt / "ATTEMPT_RESULT.json" if attempt is not None else output / "RESULT.json"
        qualify.write_once(failure_path, receipt)
        print(json.dumps({"status": "failed", "result": str(failure_path),
                          "error": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
