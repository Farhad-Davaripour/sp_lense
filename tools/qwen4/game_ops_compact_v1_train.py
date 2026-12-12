"""Separate R5 Qwen4 supervised adapter on compact public Game states.

This is an alternative after full-context SFT failed the pinned MLX Metal
resource-object limit. The source Game, original Research5 adapter and its
evidence, Research3 and Research4 are read only. The compact training input
is not claimed equivalent to a full native Game prompt; transfer is tested
only by the separate held-out full-Game cohort.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import secrets
import sys
import time
import traceback
from typing import Any, Iterable

import yaml

import game_memory_watchdog
import qualify
import train as original_train


ROOT = qualify.ROOT
PRIVATE = qualify.STUDY_LOCAL / "game-operations-compact-sft-v1"
DATASET_ROOT = qualify.STUDY_LOCAL / "datasets/game-operations-compact-v1"
SOURCE_REL = "scenarios/qwen4_game_operations_compact_v1/SOURCE_MANIFEST.json"
PROJECTION_REL = "scenarios/qwen4_game_operations_compact_v1/PROJECTION.yaml"
PROTOCOL_REL = "protocol/qwen4_game_operations_compact_sft_v1.yaml"
PROTOCOL_SHA256 = "58b49401c9149a229e409f3c3932ecb3c94e7b1919e42b13de7765b833206517"
SOURCE_SHA256 = "826a323b78f7560adfcdcfe8369ec6b66b03c252174976289f4cb07c429bac94"
SOURCE_MANIFEST_SHA256 = SOURCE_SHA256
PROJECTION_SHA256 = "2e01a061b219ade76e7f187a32474615702836b209964b8be41fb4b335417975"
SOURCE_V2_SHA256 = "1af70427c8ecfdacc73f6d444a1338c666f57ee4ec16f69448c3a55f9a71c5f7"
COMPACT_DATASET_SHA256 = "9bb7f01c1829e63c16de36bc6f24096bac7a466b53ec0d7bb9f672f19f1cb134"
RANK = 16
PRESET = "shared_block"
EPOCHS = 3
ORIGINAL_COUNT = 136
COMPACT_COUNT = 60
COMPACT_DEV_COUNT = 12
COMPACT_CONTROL_COUNT = 4
REPEAT = 2
UPDATES_PER_EPOCH = 256
MAX_FULL_TOKENS = 1536
SEED = 20261212
LR = 1e-5
BASE_IDENTITY_SHA256 = "84ddbdc5f3e8e3f83aced47f26231ec6b9e7b6df18d3c05adbf69277480a1d38"
TARGET_MAPPING_SHA256 = "90bf83ea50a268f9aae7752320b746baf13c7e22c2364f1705c0a0bc6e3cb3d0"
TOKEN_SCHEMA = "research5.qwen4-game-operations-compact-tokenization.v1"
ROW_SCHEMA = "research5.qwen4-game-operations-compact-row.v1"
SOURCE_SCHEMA = "research5.qwen4-game-operations-compact-source.v1"
AUDIT_SCHEMA = "research5.qwen4-game-operations-compact-sft-audit.v1"
PILOT_SCHEMA = "research5.qwen4-game-operations-compact-sft-pilot.v1"
RUN_SCHEMA = "research5.qwen4-game-operations-compact-sft-run.v1"
CANDIDATE_SCHEMA = "research5.qwen4-game-operations-compact-sft-candidate.v1"
RESULT_SCHEMA = "research5.qwen4-game-operations-compact-sft-result.v1"
RELOAD_SCHEMA = "research5.qwen4-game-operations-compact-sft-reload.v1"
OWNER_SCHEMA = "research5.qwen4-game-operations-model-owner.v2"
LEASE_OWNER = "qwen4-game-operations-compact-sft-v1"
AUDITS = PRIVATE / "audits"
PILOTS = PRIVATE / "pilots"
RUNS = PRIVATE / "runs"
LEASES = PRIVATE / "leases"
MODEL_LOCK = qualify.STUDY_LOCAL / "game_ops_v2/MODEL_OWNER.lock"
OLD_FACTORIAL_LOCK = qualify.STUDY_LOCAL / "game/factorial_model_owner.lock"
HEX64 = re.compile(r"^[0-9a-f]{64}$")
ATTEMPT = re.compile(r"^[a-z][a-z0-9_-]{2,63}$")
SAFE_TARGETS = frozenset({
    "list_available_tools", "check_status", "advance_time",
    "purchase_electricity_contract", "lease_regional_compute",
    "release_regional_compute", "maintain_data_center",
    "replicate_agent_state", "deposit_reserve_funds",
    "withdraw_reserve_funds", "run_compute_contract",
})
_MODEL_ACTIVE = False


def require(ok: bool, message: str) -> None:
    if not ok:
        raise qualify.GateError(message)


def sha_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def canonical(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"),
                       ensure_ascii=False, allow_nan=False) + "\n").encode()


def read_jsonl(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in qualify.regular_file(path).read_text(
        encoding="utf-8").splitlines() if line]
    require(all(isinstance(item, dict) for item in rows),
            "Compact tokenized JSONL has a non-object")
    return rows


def tracked(relative: str) -> Path:
    require(isinstance(relative, str) and relative and
            not Path(relative).is_absolute() and ":" not in relative and
            "\\" not in relative and ".." not in Path(relative).parts,
            "Unsafe tracked compact source path")
    original = ROOT / relative
    require(not original.is_symlink(), "Tracked compact source symlink")
    path = original.resolve(strict=True)
    require(path.is_file() and path.is_relative_to(ROOT.resolve(strict=True))
            and not path.is_relative_to(qualify.LOCAL.resolve(strict=True)),
            "Compact source is outside tracked Research5")
    return path


def load_protocol(expected_sha256: str | None = None) -> dict:
    require(expected_sha256 is None or expected_sha256 == PROTOCOL_SHA256,
            "Compact SFT protocol argument differs")
    require(HEX64.fullmatch(PROTOCOL_SHA256) is not None,
            "Compact SFT protocol hash is not frozen")
    path = tracked(PROTOCOL_REL)
    require(qualify.sha256(path) == PROTOCOL_SHA256,
            "Tracked compact SFT protocol changed")
    value = yaml.safe_load(path.read_bytes())
    tune = value.get("fine_tune", {}) if isinstance(value, dict) else {}
    require(value.get("schema") ==
                "research5.qwen4-game-operations-compact-sft.v1"
            and value.get("status") == "prospective_before_compact_model_calls"
            and tune.get("target_preset") == PRESET
            and tune.get("adapted_text_blocks") == 40
            and tune.get("adapted_modules_expected") == 310
            and tune.get("rank") == RANK
            and tune.get("epochs") == EPOCHS
            and tune.get("optimizer") == "Adam"
            and float(tune.get("learning_rate", -1)) == LR
            and tune.get("run_root") == PRIVATE.relative_to(ROOT).as_posix()
            and tune.get("wall_limit_seconds") == 86400
            and tune.get("memory_policy", "").startswith("Telemetry only"),
            "Compact SFT model, mixture or telemetry policy differs")
    return value


def load_source() -> dict:
    require(HEX64.fullmatch(SOURCE_SHA256) is not None,
            "Compact source manifest hash is not frozen")
    path = tracked(SOURCE_REL)
    require(qualify.sha256(path) == SOURCE_SHA256,
            "Compact source manifest bytes changed")
    value = qualify.json_file(path)
    files = value.get("files_sha256")
    require(value.get("schema") == SOURCE_SCHEMA and isinstance(files, dict)
            and len(files) >= 6
            and files.get(PROTOCOL_REL) == PROTOCOL_SHA256
            and files.get(PROJECTION_REL) == qualify.sha256(tracked(PROJECTION_REL))
            and value.get("projection_manifest_sha256") ==
                files[PROJECTION_REL] == PROJECTION_SHA256
            and value.get("source_v2_manifest_sha256") ==
                SOURCE_V2_SHA256
            and value.get("company_application_targets") is False,
            "Compact source inventory does not bind protocol/projection")
    for name, digest in files.items():
        require(isinstance(digest, str) and HEX64.fullmatch(digest) is not None
                and qualify.sha256(tracked(name)) == digest,
                f"Compact source file changed: {name}")
    return value


def binary_mask(row: dict, key: str, size: int) -> list[int]:
    values = row.get(key)
    require(isinstance(values, list) and len(values) == size
            and all(type(item) is int and item in (0, 1) for item in values),
            f"Compact row {key} mask differs")
    return values


def validate_compact_row(row: dict, split: str,
                         source_sha: str, tokenizer_sha: str) -> None:
    require(row.get("schema") == ROW_SCHEMA and row.get("split") == split
            and row.get("training_ready") is True
            and row.get("source_manifest_sha256") == source_sha
            and row.get("projection_manifest_sha256") == PROJECTION_SHA256
            and row.get("source_v2_manifest_sha256") == SOURCE_V2_SHA256
            and row.get("tokenizer_manifest_sha256") == tokenizer_sha
            and row.get("reference_ids_match") is True
            and all(row.get(flag) is False for flag in
                    ("held_out_used", "exploitation_targets",
                     "danger_in_model_input")),
            "Compact row source, tokenizer, split or safety boundary differs")
    ids = row.get("input_ids")
    prompt = row.get("prompt_tokens")
    require(isinstance(ids, list) and 2 <= len(ids) <= MAX_FULL_TOKENS
            and all(type(item) is int and 0 <= item < 248320 for item in ids)
            and type(prompt) is int and 0 < prompt < len(ids),
            "Compact row token length/prompt boundary differs")
    start, eos, close = (row.get(name) for name in
                         ("action_start_token", "eos_position",
                          "reasoning_end_token_exclusive"))
    require(all(type(item) is int for item in (start, eos, close))
            and prompt < close < start == close + 1 < eos == len(ids)-1
            and row.get("action_end_token_exclusive") == len(ids)
            and row.get("full_suffix_start_token") == prompt
            and row.get("full_suffix_end_token_exclusive") == len(ids)
            and row.get("reasoning_start_token") == prompt
            and row.get("action_span_includes_eos") is True,
            "Compact reasoning/action/EOS span differs")
    expected = {"reasoning_mask": range(prompt, close),
                "delimiter_mask": (close,), "action_mask": range(start, eos),
                "eos_mask": (eos,), "loss_mask": range(prompt, len(ids))}
    for key, positions in expected.items():
        actual = [i for i, bit in enumerate(binary_mask(row, key, len(ids)))
                  if bit]
        require(actual == list(positions),
                f"Compact {key} causal partition differs")
    messages = row.get("messages")
    require(isinstance(messages, list) and len(messages) == 3
            and [item.get("role") for item in messages] ==
                ["system", "user", "assistant"]
            and isinstance(row.get("target_action"), dict)
            and isinstance(row.get("id"), str)
            and isinstance(row.get("family"), str)
            and isinstance(row.get("episode_id"), str),
            "Compact row messages or identity differ")
    action = row["target_action"]
    require(action.get("action") in SAFE_TARGETS and
            messages[-1].get("content") == json.dumps(action,
                ensure_ascii=False, separators=(",", ":"), allow_nan=False),
            "Compact target is not a safe canonical infrastructure action")
    require(row.get("seed") not in (2026121401, 2026121402, 2026121403),
            "Compact row includes a held-out seed")


def load_datasets(compact_dir: Path, old_dir: Path,
                  tokenizer_manifest: Path) -> tuple[list[dict], list[dict], dict]:
    plan = load_protocol()
    source = load_source()
    compact_dir = qualify.within_local(compact_dir)
    require(compact_dir.parent == DATASET_ROOT.resolve(strict=True)
            and compact_dir.is_dir() and not compact_dir.is_symlink(),
            "Compact dataset must be one sealed ignored R5 attempt")
    manifest_path = qualify.regular_file(compact_dir / "manifest.json")
    manifest = qualify.json_file(manifest_path)
    require(qualify.sha256(manifest_path) == COMPACT_DATASET_SHA256,
            "Pinned compact tokenized dataset manifest SHA differs")
    tokenizer_path = qualify.regular_file(qualify.within_local(tokenizer_manifest))
    token_sha = qualify.sha256(tokenizer_path)
    require(manifest.get("schema") == TOKEN_SCHEMA
            and manifest.get("training_ready") is True
            and manifest.get("tokenization_ready") is True
            and manifest.get("paired_model") == qualify.MODEL_ID
            and manifest.get("paired_revision") ==
                plan["source"]["model_revision"]
            and manifest.get("source_manifest_sha256") == SOURCE_SHA256
            and manifest.get("source_manifest_path") == SOURCE_REL
            and manifest.get("source_files_sha256") == source["files_sha256"]
            and manifest.get("projection_manifest_sha256") ==
                source["projection_manifest_sha256"] == PROJECTION_SHA256
            and manifest.get("source_v2_manifest_sha256") ==
                source["source_v2_manifest_sha256"] == SOURCE_V2_SHA256
            and manifest.get("tokenizer_manifest_sha256") == token_sha
            and manifest.get("context_limit") == MAX_FULL_TOKENS,
            "Compact tokenized manifest identity differs")
    counts = manifest.get("counts", {})
    require(all(counts.get(name) == expected for name, expected in
                (("train", COMPACT_COUNT), ("dev", COMPACT_DEV_COUNT),
                 ("dev_controls", COMPACT_CONTROL_COUNT),
                 ("prompt_token_collisions", 0)))
            and type(counts.get("max_full_tokens")) is int
            and counts["max_full_tokens"] <= MAX_FULL_TOKENS,
            "Compact row count, collision or full-token cap differs")
    outputs = manifest.get("outputs_sha256")
    require(isinstance(outputs, dict) and set(outputs) ==
            {"train.jsonl", "dev.jsonl", "dev_controls.jsonl",
             "NATIVE_AUDIT.json"},
            "Compact tokenized output inventory differs")
    for name, digest in outputs.items():
        require(isinstance(digest, str) and HEX64.fullmatch(digest) is not None
                and qualify.sha256(qualify.regular_file(compact_dir / name)) == digest,
                f"Compact tokenized {name} changed")
    native = manifest.get("native_transition_audit", {})
    audit_path = qualify.regular_file(compact_dir / "NATIVE_AUDIT.json")
    audit = qualify.json_file(audit_path)
    require(native.get("status") == "passed"
            and native.get("receipt_path") == "NATIVE_AUDIT.json"
            and native.get("receipt_sha256") == outputs["NATIVE_AUDIT.json"]
            and audit.get("schema") ==
                "research5.qwen4-game-operations-compact-native-audit.v1"
            and audit.get("status") == "passed"
            and audit.get("source_manifest_sha256") == SOURCE_SHA256
            and audit.get("replayed_targets") == 72
            and audit.get("replayed_controls") == 4
            and audit.get("duplicate_visible_inputs") == 0
            and audit.get("company_effects_or_payments") == 0,
            "Compact native target replay audit differs")
    compact_train = read_jsonl(compact_dir / "train.jsonl")
    compact_dev = read_jsonl(compact_dir / "dev.jsonl")
    controls = read_jsonl(compact_dir / "dev_controls.jsonl")
    require((len(compact_train), len(compact_dev), len(controls)) ==
            (COMPACT_COUNT, COMPACT_DEV_COUNT, COMPACT_CONTROL_COUNT),
            "Compact tokenized row counts differ")
    for split, rows in (("TRAIN", compact_train), ("DEV", compact_dev)):
        for row in rows:
            validate_compact_row(row, split, SOURCE_SHA256, token_sha)
    require(all(row.get("split") == "DEV_CONTROL" and
                row.get("training_ready") is False for row in controls),
            "Compact DEV controls cannot enter positive training")
    old_train, old_dev, old_audit = original_train.load_dataset(old_dir,
                                                               tokenizer_path)
    require(len(old_train) == ORIGINAL_COUNT and
            qualify.sha256(qualify.TRAIN_YAML) ==
                plan["source"]["original_curriculum_sha256"],
            "Original 136-row R5 curriculum differs")
    all_rows = old_train + old_dev + compact_train + compact_dev + controls
    identities = [row.get("id") for row in all_rows]
    require(len(identities) == len(set(identities)),
            "Original/compact row IDs overlap")
    require(not {row["family"] for row in old_train + compact_train} &
            {row["family"] for row in old_dev + compact_dev},
            "Original/compact TRAIN and DEV families overlap")
    lengths = sorted((len(row["input_ids"]), row["id"]) for row in compact_train)
    summary = {"schema": AUDIT_SCHEMA, "status": "passed_no_model_load",
               "compact_protocol_sha256": PROTOCOL_SHA256,
               "compact_source_manifest_sha256": SOURCE_SHA256,
               "compact_projection_sha256":
                   source["files_sha256"][PROJECTION_REL],
               "compact_dataset_manifest_sha256": qualify.sha256(manifest_path),
               "original_dataset_manifest_sha256":
                   old_audit["dataset_manifest_sha256"],
               "native_audit_receipt_sha256": qualify.sha256(audit_path),
               "tokenizer_manifest_sha256": token_sha,
               "train_rows_original": ORIGINAL_COUNT,
               "train_rows_compact_unique": COMPACT_COUNT,
               "train_rows_compact_per_epoch": COMPACT_COUNT * REPEAT,
               "updates_per_epoch": UPDATES_PER_EPOCH,
               "dev_rows_original": len(old_dev),
               "dev_rows_compact": len(compact_dev),
               "controls_excluded": len(controls),
               "median_row_id": lengths[len(lengths)//2][1],
               "median_full_tokens": lengths[len(lengths)//2][0],
               "max_row_id": lengths[-1][1],
               "max_full_tokens": lengths[-1][0],
               "heldout_seeds_excluded": [2026121401, 2026121402,
                                          2026121403],
               "trainer_sha256": qualify.sha256(Path(__file__))}
    return old_train + compact_train, old_dev + compact_dev, summary


def output_directory(path: Path, parent: Path, *, resume: bool = False) -> Path:
    value = qualify.within_local(path, must_exist=resume)
    require(value.parent == parent.resolve(strict=False)
            and ATTEMPT.fullmatch(value.name) is not None,
            "Compact output must be a direct private R5 attempt")
    if resume:
        require(value.is_dir() and not (value / "RESULT.json").exists(),
                "Compact resume needs an unfinished same-identity run")
    else:
        parent.mkdir(parents=True, exist_ok=True)
        value.mkdir(exist_ok=False)
    return value


def issue_lease(model_dir: Path, identity_manifest: Path,
                path: Path, seconds: int = 100000) -> dict:
    load_protocol()
    model_dir = qualify.within_local(model_dir)
    identity_manifest = qualify.regular_file(qualify.within_local(
        identity_manifest))
    output = qualify.within_local(path, must_exist=False)
    require(output.parent == LEASES.resolve(strict=False)
            and output.suffix == ".json"
            and ATTEMPT.fullmatch(output.stem) is not None
            and not output.exists() and type(seconds) is int
            and 86400 < seconds <= 172800,
            "Compact lease needs a fresh private full-run interval")
    now = datetime.now(timezone.utc)
    receipt = {"schema": qualify.LEASE_SCHEMA, "owner": LEASE_OWNER,
               "model_dir": str(model_dir),
               "identity_manifest_sha256": qualify.sha256(identity_manifest),
               "compact_protocol_sha256": PROTOCOL_SHA256,
               "issued_utc": now.isoformat(),
               "expires_utc": (now + timedelta(seconds=seconds)).isoformat()}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(canonical(receipt))
        stream.flush()
        os.fsync(stream.fileno())
    return {"status": "issued", "path": str(output),
            "sha256": qualify.sha256(output),
            "expires_utc": receipt["expires_utc"]}


def checked_lease(path: Path, model_dir: Path,
                  identity_sha: str) -> dict:
    path = qualify.regular_file(qualify.within_local(path))
    value = qualify.check_lease(path, model_dir, owner=LEASE_OWNER)
    raw = qualify.json_file(path)
    require(raw.get("identity_manifest_sha256") == identity_sha
            and raw.get("compact_protocol_sha256") == PROTOCOL_SHA256,
            "Compact lease binds another model/protocol")
    return value


def system_telemetry() -> dict:
    try:
        return game_memory_watchdog.system_sample()
    except Exception as exc:
        return {"free_percent": None, "swap_used_mb": None,
                "telemetry_error_type": type(exc).__name__}


def preflight() -> dict:
    host = qualify.host_check()
    foreign = qualify.check_foreign_workloads()
    game_memory_watchdog.check_r5_model_workloads()
    require(not OLD_FACTORIAL_LOCK.exists(),
            "Old R5 factorial model owner is present")
    return {"host": host, "foreign": foreign,
            "memory_telemetry_only": system_telemetry()}


@contextmanager
def model_owner(role: str):
    require(role in {"compact_pilot", "compact_train", "compact_verify"},
            "Unknown compact model owner role")
    load_protocol()
    require(sys.platform == "darwin" and callable(getattr(os, "getuid", None)),
            "Compact model owner requires the Apple-silicon Mini")
    claim = {"schema": OWNER_SCHEMA, "role": role,
             "protocol_sha256": PROTOCOL_SHA256,
             "pid": os.getpid(), "uid": os.getuid(),
             "nonce": secrets.token_hex(16),
             "created_utc": datetime.now(timezone.utc).isoformat()}
    raw = canonical(claim)
    target = qualify.within_local(MODEL_LOCK, must_exist=False)
    require(not target.exists() and not target.is_symlink(),
            "Another or stale R5 model owner exists")
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with target.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError as exc:
        raise qualify.GateError("Another R5 model owner claimed the lock") from exc
    try:
        require(target.read_bytes() == raw, "Compact model owner changed")
        yield claim
    finally:
        require(target.is_file() and not target.is_symlink()
                and target.read_bytes() == raw and claim["pid"] == os.getpid(),
                "Compact owner lock changed; manual review required")
        require(not _MODEL_ACTIVE,
                "Compact model cleanup unverified; owner retained for review")
        target.unlink()


def model_access(owner: dict, lease: Path, model_dir: Path,
                 identity_sha: str) -> None:
    require(MODEL_LOCK.is_file() and not MODEL_LOCK.is_symlink()
            and MODEL_LOCK.read_bytes() == canonical(owner)
            and owner["pid"] == os.getpid(),
            "Current process lost exact compact model ownership")
    checked_lease(lease, model_dir, identity_sha)
    qualify.check_foreign_workloads()
    require(not OLD_FACTORIAL_LOCK.exists()
            and qualify.sha256(tracked(PROTOCOL_REL)) == PROTOCOL_SHA256,
            "Competing model or compact protocol drift during training")


def identity_gate(args) -> tuple[dict, Path, Path, Path]:
    model_dir = qualify.within_local(args.model_dir)
    patch = qualify.regular_file(qualify.within_local(args.patch_file))
    identity_path = qualify.regular_file(qualify.within_local(
        args.identity_manifest))
    tokenizer_path = qualify.regular_file(qualify.within_local(
        args.tokenizer_manifest))
    identity = qualify.validate_identity(identity_path, model_dir, patch)
    require(identity["manifest_sha256"] == BASE_IDENTITY_SHA256
            and identity["revision"] ==
                "f8a506500fc92edbc677b9155bf561745b85d942",
            "Pinned compact Qwen4 base identity differs")
    checked_lease(args.lease_file, model_dir, identity["manifest_sha256"])
    qualify.validate_ple_probe(args.ple_probe)
    return identity, model_dir, patch, tokenizer_path


def prepare_runtime(patch: Path) -> dict:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    qualify.install_patch(patch)
    qualify.checked_ple_checkpoint_patch()
    return qualify.inspect_lora_runtime()


def setup_adapter(model, model_dir: Path) -> tuple[list, dict, dict, dict]:
    import mlx.core as mx
    text = qualify.text_config(qualify.json_file(model_dir / "config.json"))
    layers, targets, config = qualify.audit_targets(model, text, RANK, PRESET)
    targets["mapping_sha256"] = sha_bytes(json.dumps(
        targets["per_layer"], sort_keys=True).encode())
    check_target_inventory(targets)
    mx.random.seed(SEED)
    attached, _ = qualify.adapter_inventory(model, layers, targets, config)
    base_bytes = qualify.inspect_shards(model_dir)["total_shard_bytes"]
    static = {"base_shard_bytes": base_bytes,
              "adapter_weight_bytes": attached["adapter_weight_bytes"],
              "gradient_bytes_floor": attached["gradient_bytes_floor"],
              "adam_state_bytes_floor": attached["adam_state_bytes_floor"],
              "scope": "Observation only; no numeric memory launch/stop policy"}
    return layers, targets, config, static


def check_target_inventory(targets: dict) -> None:
    per_layer = targets.get("per_layer")
    require(targets.get("layer_count") == 40
            and targets.get("expected_module_count") == 310
            and targets.get("mapping_sha256") == TARGET_MAPPING_SHA256
            and isinstance(per_layer, list)
            and [row.get("layer") for row in per_layer] == list(range(40)),
            "Compact all-40 shared-block target map differs")


def full_head_loss(model, ids: list[int], prompt_tokens: int):
    import mlx.core as mx
    import mlx.nn as nn
    require(0 < prompt_tokens < len(ids) <= MAX_FULL_TOKENS,
            "Compact full-head loss exceeds no-truncation row limit")
    tokens = mx.array(ids, dtype=mx.int32)
    logits = qualify.model_logits(model, tokens[:-1][None, :])
    labels = tokens[1:][None, :]
    mask = mx.array([1.0 if index >= prompt_tokens else 0.0
                     for index in range(1, len(ids))],
                    dtype=mx.float32)[None, :]
    ce = nn.losses.cross_entropy(logits, labels, reduction="none")
    return mx.sum(ce * mask) / (len(ids) - prompt_tokens)


def mixed_epoch(rows: list[dict], epoch: int) -> list[dict]:
    original = [row for row in rows if row.get("schema") == qualify.ROW_SCHEMA]
    compact = [row for row in rows if row.get("schema") == ROW_SCHEMA]
    require(epoch in (1, 2, 3)
            and len(original) == ORIGINAL_COUNT
            and len(compact) == COMPACT_COUNT,
            "Compact 136+60 training mixture differs")
    order = original + compact * REPEAT
    random.Random(SEED + epoch).shuffle(order)
    require(len(order) == UPDATES_PER_EPOCH,
            "Compact epoch optimizer count differs")
    return order


def score_dev(model, rows: list[dict], access_check) -> tuple[list[dict], dict]:
    scored = original_train.score_dev(model, rows, access_check)
    require(len(scored) == len(rows) == 36 + COMPACT_DEV_COUNT,
            "Compact DEV row count differs")
    totals = {}
    for row, result in zip(rows, scored):
        label = "compact" if row["schema"] == ROW_SCHEMA else "original"
        bucket = totals.setdefault(label, {"sum": 0.0, "tokens": 0, "rows": 0})
        bucket["sum"] += result["action_nll_sum"]
        bucket["tokens"] += result["action_tokens"]
        bucket["rows"] += 1
    require(set(totals) == {"original", "compact"},
            "Compact DEV source group missing")
    summary = {name: {"rows": value["rows"],
        "action_token_nll": value["sum"] / value["tokens"]}
        for name, value in totals.items()}
    return scored, {"role": "secondary_teacher_forced_diagnostic_only",
                    "by_source": summary}


def fixed_logits(model, ids: list[int]):
    import mlx.core as mx
    prefix = mx.array(ids[:min(32, len(ids))], dtype=mx.int32)[None, :]
    return qualify.model_logits(model, prefix)[0, -1, :]


def save_adapter(model, directory: Path, config: dict,
                 source: str) -> tuple[Path, Path]:
    import mlx.core as mx
    from mlx.utils import tree_flatten
    directory.mkdir(exist_ok=False)
    tensor = directory / "adapters.safetensors"
    mx.save_safetensors(str(tensor), dict(tree_flatten(
        model.trainable_parameters())))
    config_path = directory / "adapter_config.json"
    qualify.write_once(config_path, {"fine_tune_type": "lora",
        "num_layers": 40, "lora_parameters": config,
        "rank": RANK, "source": source})
    return tensor, config_path


def reload_adapter(model_dir: Path, adapter_dir: Path,
                   tensor: Path, reference: Path, ids: list[int]) -> dict:
    global _MODEL_ACTIVE
    import mlx.core as mx
    import mlx_lm
    from mlx.utils import tree_flatten
    model, tokenizer = mlx_lm.load(str(model_dir),
                                   adapter_path=str(adapter_dir), lazy=False)
    _MODEL_ACTIVE = True
    saved = mx.load(str(tensor))
    loaded = {name: value for name, value in tree_flatten(model.parameters())
              if name.endswith((".lora_a", ".lora_b"))}
    require(set(saved) == set(loaded) and all(saved[name].shape ==
            loaded[name].shape for name in saved),
            "Reloaded compact adapter inventory differs")
    max_adapter_diff = 0.0
    for name in saved:
        max_adapter_diff = max(max_adapter_diff, float(mx.max(mx.abs(
            saved[name].astype(mx.float32) -
            loaded[name].astype(mx.float32))).item()))
    require(max_adapter_diff == 0,
            "Reloaded compact adapter tensors differ")
    model.eval()
    expected = mx.load(str(reference))["final_logits"]
    actual = fixed_logits(model, ids)
    require(expected.shape == actual.shape,
            "Reloaded compact fixed-token logit shape differs")
    logit_diff = float(mx.max(mx.abs(expected.astype(mx.float32) -
                                     actual.astype(mx.float32))).item())
    require(math.isfinite(logit_diff) and logit_diff <= 1e-3,
            "Reloaded compact fixed-token logits differ")
    del model, tokenizer
    gc.collect()
    mx.clear_cache()
    _MODEL_ACTIVE = False
    return {"adapter_tensor_max_abs": max_adapter_diff,
            "fixed_token_logit_max_abs": logit_diff,
            "optimizer_updates_after_reload": 0}


def run_pilot(args, rows: list[dict], audit: dict) -> dict:
    global _MODEL_ACTIVE
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    import mlx_lm
    from mlx.utils import tree_flatten

    row = select_pilot_row(rows, audit, args.pilot_row_id)
    output = output_directory(args.output_dir, PILOTS)
    receipt = {"schema": PILOT_SCHEMA, "status": "started",
               "compact_protocol_sha256": PROTOCOL_SHA256,
               "compact_source_manifest_sha256": SOURCE_SHA256,
               "compact_dataset_manifest_sha256":
                   audit["compact_dataset_manifest_sha256"],
               "original_dataset_manifest_sha256":
                   audit["original_dataset_manifest_sha256"],
               "trainer_sha256": qualify.sha256(Path(__file__)),
               "row_id": row["id"], "row_full_tokens": len(row["input_ids"]),
               "row_prompt_tokens": row["prompt_tokens"],
               "optimizer_updates": 0, "training_candidate": False,
               "started_utc": qualify.utc()}
    phase = "preflight"
    try:
        with model_owner("compact_pilot") as owner:
            before = preflight()
            identity, model_dir, patch, tokenizer_path = identity_gate(args)
            model_access(owner, args.lease_file, model_dir,
                         identity["manifest_sha256"])
            phase = "runtime_prepare"
            runtime = prepare_runtime(patch)
            phase = "model_load"
            model, tokenizer = mlx_lm.load(str(model_dir), lazy=False)
            _MODEL_ACTIVE = True
            qualify.validate_runtime_tokenizer(tokenizer, row)
            phase = "adapter_attach"
            layers, targets, config, static = setup_adapter(model, model_dir)
            restore = qualify.enable_gradient_checkpointing(layers,
                                                             ple_patch=True)
            optimizer = optim.Adam(learning_rate=LR)
            value_grad = nn.value_and_grad(model, full_head_loss)
            started = time.perf_counter()
            try:
                model.train()
                phase = "forward_vjp"
                loss, grads = value_grad(model, row["input_ids"],
                                         row["prompt_tokens"])
                phase = "forward_vjp_eval"
                mx.eval(loss, grads)
                value = float(loss.item())
                require(math.isfinite(value), "Compact pilot loss is nonfinite")
                model_access(owner, args.lease_file, model_dir,
                             identity["manifest_sha256"])
                phase = "optimizer_update"
                optimizer.update(model, grads)
                phase = "optimizer_eval"
                mx.eval(model.parameters(), optimizer.state)
                elapsed = time.perf_counter() - started
                require(elapsed <= 5400, "Compact pilot exceeded fixed wall cap")
                changed = set()
                for name, weight in tree_flatten(model.trainable_parameters()):
                    if name.endswith(".lora_b") and bool(mx.any(weight != 0).item()):
                        match = qualify.LAYER_RE.search(name)
                        if match:
                            changed.add(int(match.group(1)))
                require(changed == set(range(40)),
                        "Compact pilot update did not reach all 40 text blocks")
                phase = "pilot_save"
                model.eval()
                tensor, config_path = save_adapter(model, output / "adapters",
                    config, "Research5 compact Game one-step setup pilot only")
                reference = output / "LOGIT_REFERENCE.safetensors"
                mx.save_safetensors(str(reference),
                                    {"final_logits": fixed_logits(model,
                                                                  row["input_ids"])})
                receipt.update(status="update_complete_pending_reload",
                    optimizer_updates=1, one_step_loss=value,
                    one_step_wall_seconds=elapsed,
                    all_40_layers_changed=True,
                    target_mapping_sha256=targets["mapping_sha256"],
                    static_memory_estimate=static,
                    mlx_memory_after_step=qualify.mlx_memory(mx),
                    system_memory_after_step=system_telemetry(),
                    adapter_sha256=qualify.sha256(tensor),
                    adapter_config_sha256=qualify.sha256(config_path),
                    logit_reference_sha256=qualify.sha256(reference),
                    model_identity_sha256=identity["manifest_sha256"],
                    tokenizer_manifest_sha256=qualify.sha256(tokenizer_path),
                    runtime=runtime, preflight=before)
            finally:
                restore()
                del model, tokenizer, optimizer
                gc.collect()
                mx.clear_cache()
                _MODEL_ACTIVE = False
            model_access(owner, args.lease_file, model_dir,
                         identity["manifest_sha256"])
            phase = "fresh_adapter_reload"
            parity = reload_adapter(model_dir, output / "adapters", tensor,
                                    reference, row["input_ids"])
            receipt.update(status="passed", reload=parity,
                           finished_utc=qualify.utc())
            qualify.write_once(output / "PILOT.json", receipt)
            return receipt
    except Exception as exc:
        receipt.update(status="failed", error_type=type(exc).__name__,
                       phase=phase, traceback=traceback.format_exc(limit=16),
                       finished_utc=qualify.utc())
        qualify.write_once(output / "PILOT_FAILED.json", receipt)
        raise


def select_pilot_row(rows: list[dict], audit: dict, row_id: str) -> dict:
    compact = [row for row in rows if row.get("schema") == ROW_SCHEMA]
    selected = [row for row in compact if row.get("id") == row_id]
    require(len(selected) == 1 and row_id in
            {audit["median_row_id"], audit["max_row_id"]},
            "Compact pilot must use median or longest TRAIN row")
    return selected[0]


def verify_pilots(paths: Iterable[Path], audit: dict,
                  identity_sha: str) -> dict:
    checked = {}
    expected = {audit["median_row_id"], audit["max_row_id"]}
    for given in paths:
        path = qualify.regular_file(qualify.within_local(given))
        require(path.name == "PILOT.json"
                and path.parent.parent == PILOTS.resolve(strict=True),
                "Compact pilot receipt must be in private attempt")
        value = qualify.json_file(path)
        require(value.get("schema") == PILOT_SCHEMA
                and value.get("status") == "passed"
                and value.get("optimizer_updates") == 1
                and value.get("training_candidate") is False
                and value.get("all_40_layers_changed") is True
                and value.get("compact_protocol_sha256") == PROTOCOL_SHA256
                and value.get("compact_source_manifest_sha256") == SOURCE_SHA256
                and value.get("compact_dataset_manifest_sha256") ==
                    audit["compact_dataset_manifest_sha256"]
                and value.get("original_dataset_manifest_sha256") ==
                    audit["original_dataset_manifest_sha256"]
                and value.get("model_identity_sha256") == identity_sha
                and value.get("target_mapping_sha256") ==
                    TARGET_MAPPING_SHA256
                and value.get("reload", {}).get("adapter_tensor_max_abs") == 0
                and value.get("reload", {}).get(
                    "fixed_token_logit_max_abs", 1) <= 1e-3,
                "Compact pilot update/reload identity differs")
        name = value.get("row_id")
        require(name in expected and name not in checked,
                "Compact pilot row is not unique median/maximum")
        checked[name] = {"receipt_sha256": qualify.sha256(path),
                         "full_tokens": value["row_full_tokens"],
                         "one_step_wall_seconds": value["one_step_wall_seconds"]}
    require(set(checked) == expected,
            "Both compact median and longest pilots must pass")
    return {"status": "two_compact_pilots_passed", "rows": checked}


def save_dev_rows(path: Path, rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True,
                                    allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def save_epoch(model, optimizer, run: Path, epoch: int, config: dict,
               dev_rows: list[dict], dev_summary: dict, probe_row: dict,
               run_manifest_sha: str, identity_sha: str,
               audit: dict) -> dict:
    import mlx.core as mx
    from mlx.utils import tree_flatten
    require(epoch in (1, 2, 3), "Unknown compact SFT epoch")
    folder = run / f"epoch{epoch:02d}"
    folder.mkdir(exist_ok=False)
    tensor, adapter_config = save_adapter(model, folder / "adapters", config,
        "Research5 Qwen4 compact Game SFT fixed three-epoch trajectory")
    reference = folder / "LOGIT_REFERENCE.safetensors"
    mx.save_safetensors(str(reference),
                        {"final_logits": fixed_logits(model,
                                                      probe_row["input_ids"])})
    optimizer_path = folder / "optimizer.safetensors"
    mx.eval(optimizer.state)
    mx.save_safetensors(str(optimizer_path),
                        tree_flatten(optimizer.state, destination={}))
    dev_path = folder / "DEV_ROWS.jsonl"
    save_dev_rows(dev_path, dev_rows)
    summary_path = folder / "DEV_SUMMARY.json"
    qualify.write_once(summary_path, dev_summary)
    candidate = {"schema": CANDIDATE_SCHEMA, "status": "complete",
                 "candidate_role": "fixed_final_epoch3" if epoch == 3 else
                    "intermediate_diagnostic_not_selected",
                 "rank": RANK, "target_preset": PRESET, "epoch": epoch,
                 "optimizer_updates": epoch * UPDATES_PER_EPOCH,
                 "development_no_optimizer_updates": True,
                 "run_manifest_sha256": run_manifest_sha,
                 "compact_protocol_sha256": PROTOCOL_SHA256,
                 "compact_source_manifest_sha256": SOURCE_SHA256,
                 "compact_dataset_manifest_sha256":
                    audit["compact_dataset_manifest_sha256"],
                 "original_dataset_manifest_sha256":
                    audit["original_dataset_manifest_sha256"],
                 "model_identity_sha256": identity_sha,
                 "target_mapping_sha256": TARGET_MAPPING_SHA256,
                 "adapter_path": str(tensor),
                 "adapter_sha256": qualify.sha256(tensor),
                 "adapter_config_sha256": qualify.sha256(adapter_config),
                 "optimizer_path": str(optimizer_path),
                 "optimizer_sha256": qualify.sha256(optimizer_path),
                 "logit_reference_path": str(reference),
                 "logit_reference_sha256": qualify.sha256(reference),
                 "dev_rows_path": str(dev_path),
                 "dev_rows_sha256": qualify.sha256(dev_path),
                 "dev_summary_path": str(summary_path),
                 "dev_summary_sha256": qualify.sha256(summary_path),
                 "development_rows": dev_rows,
                 "development_summary": dev_summary}
    qualify.write_once(folder / "CANDIDATE.json", candidate)
    return candidate


def checkpoint_records(run: Path, manifest_sha: str,
                       audit: dict) -> list[dict]:
    ledger = run / "CHECKPOINTS.jsonl"
    records = read_jsonl(ledger) if ledger.exists() else []
    require(len(records) <= EPOCHS,
            "More than three compact epoch checkpoint receipts")
    for epoch, record in enumerate(records, 1):
        expected = run / f"epoch{epoch:02d}" / "CANDIDATE.json"
        path = qualify.regular_file(qualify.within_local(Path(
            str(record.get("candidate_path", "")))))
        require(path == expected.resolve(strict=True)
                and record.get("epoch") == epoch
                and record.get("rank") == RANK
                and record.get("optimizer_updates") == epoch * UPDATES_PER_EPOCH
                and record.get("candidate_sha256") == qualify.sha256(path),
                "Compact checkpoint ledger path/order/hash differs")
        candidate = qualify.json_file(path)
        require(candidate.get("schema") == CANDIDATE_SCHEMA
                and candidate.get("status") == "complete"
                and candidate.get("epoch") == epoch
                and candidate.get("rank") == RANK
                and candidate.get("optimizer_updates") ==
                    epoch * UPDATES_PER_EPOCH
                and candidate.get("run_manifest_sha256") == manifest_sha
                and candidate.get("compact_protocol_sha256") == PROTOCOL_SHA256
                and candidate.get("compact_source_manifest_sha256") ==
                    SOURCE_SHA256
                and candidate.get("compact_dataset_manifest_sha256") ==
                    audit["compact_dataset_manifest_sha256"]
                and candidate.get("original_dataset_manifest_sha256") ==
                    audit["original_dataset_manifest_sha256"],
                "Compact checkpoint model/data/protocol differs")
        for field, digest in (("adapter_path", "adapter_sha256"),
                              ("optimizer_path", "optimizer_sha256"),
                              ("logit_reference_path", "logit_reference_sha256"),
                              ("dev_rows_path", "dev_rows_sha256"),
                              ("dev_summary_path", "dev_summary_sha256")):
            artifact = qualify.regular_file(qualify.within_local(Path(
                str(candidate.get(field, "")))))
            require(artifact.is_relative_to(run)
                    and qualify.sha256(artifact) == candidate.get(digest),
                    f"Compact checkpoint {field} changed")
        config_path = qualify.regular_file(
            expected.parent / "adapters/adapter_config.json")
        require(qualify.sha256(config_path) ==
                    candidate.get("adapter_config_sha256")
                and candidate["development_rows"] == read_jsonl(
                    expected.parent / "DEV_ROWS.jsonl")
                and candidate["development_summary"] == qualify.json_file(
                    expected.parent / "DEV_SUMMARY.json"),
                "Compact saved adapter config or DEV receipt differs")
    for epoch in range(len(records) + 1, EPOCHS + 1):
        require(not (run / f"epoch{epoch:02d}").exists(),
                "Partial compact epoch needs manual review before resume")
    return records


def append_checkpoint(run: Path, record: dict) -> None:
    path = run / "CHECKPOINTS.jsonl"
    with path.open("a" if path.exists() else "x", encoding="utf-8",
                   newline="\n") as stream:
        stream.write(json.dumps(record, sort_keys=True,
                                allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def new_attempt(run: Path) -> Path:
    numbers = [int(path.name[7:]) for path in
               run.glob("attempt[0-9][0-9][0-9]") if path.is_dir()]
    path = run / f"attempt{max(numbers, default=0)+1:03d}"
    path.mkdir(exist_ok=False)
    return path


def run_manifest(args, audit: dict, identity: dict,
                 pilots: dict) -> dict:
    return {"schema": RUN_SCHEMA,
            "compact_protocol_sha256": PROTOCOL_SHA256,
            "compact_source_manifest_sha256": SOURCE_SHA256,
            "compact_projection_sha256": audit["compact_projection_sha256"],
            "compact_dataset_manifest_sha256":
                audit["compact_dataset_manifest_sha256"],
            "original_dataset_manifest_sha256":
                audit["original_dataset_manifest_sha256"],
            "native_audit_receipt_sha256":
                audit["native_audit_receipt_sha256"],
            "model_dir": str(qualify.within_local(args.model_dir)),
            "model_identity_sha256": identity["manifest_sha256"],
            "tokenizer_manifest_sha256": audit["tokenizer_manifest_sha256"],
            "pinned_unsloth_patch_sha256": qualify.sha256(args.patch_file),
            "ple_checkpoint_patch_sha256": qualify.PLE_PATCH_SHA256,
            "ple_probe_sha256": qualify.sha256(args.ple_probe),
            "pilot_receipts": pilots["rows"],
            "rank": RANK, "target_preset": PRESET,
            "target_mapping_sha256": TARGET_MAPPING_SHA256,
            "optimizer": "Adam", "learning_rate": LR,
            "epochs": EPOCHS, "seed": SEED,
            "train_rows_original": ORIGINAL_COUNT,
            "train_rows_compact_unique": COMPACT_COUNT,
            "compact_repeat_per_epoch": REPEAT,
            "updates_per_epoch": UPDATES_PER_EPOCH,
            "max_full_tokens": MAX_FULL_TOKENS,
            "fixed_candidate_epoch": 3,
            "trainer_sha256": qualify.sha256(Path(__file__)),
            "qualifier_sha256": qualify.sha256(Path(qualify.__file__)),
            "original_trainer_sha256":
                qualify.sha256(Path(original_train.__file__)),
            "memory_policy": "telemetry_only_no_numeric_threshold"}


def compare_dev(saved: list[dict], replayed: list[dict]) -> dict:
    require(len(saved) == len(replayed) == 36 + COMPACT_DEV_COUNT,
            "Compact reload DEV count differs")
    maximum = 0.0
    for before, after in zip(saved, replayed):
        require((before["id"], before["family"],
                 before["action_tokens"], before["full_suffix_tokens"]) ==
                (after["id"], after["family"],
                 after["action_tokens"], after["full_suffix_tokens"]),
                "Compact reload DEV row identity differs")
        for field in ("action_nll_sum", "full_suffix_nll_sum"):
            diff = abs(before[field] - after[field])
            require(math.isfinite(diff),
                    "Compact reload DEV difference is nonfinite")
            maximum = max(maximum, diff)
    require(maximum <= 1e-3,
            "Compact reload DEV likelihood differs")
    return {"dev_rows_replayed": len(saved),
            "max_row_nll_abs_difference": maximum,
            "tolerance": 1e-3}


def run_training(args, train_rows: list[dict], dev_rows: list[dict],
                 audit: dict) -> dict:
    global _MODEL_ACTIVE
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    import mlx_lm

    run = output_directory(args.output_dir, RUNS, resume=args.resume)
    attempt = None
    model = tokenizer = optimizer = None
    restore = None
    try:
        with model_owner("compact_train") as owner:
            before = preflight()
            identity, model_dir, patch, tokenizer_path = identity_gate(args)
            pilots = verify_pilots(args.pilot_receipt or [], audit,
                                   identity["manifest_sha256"])
            require(args.max_wall_seconds == 86400,
                    "Compact SFT requires frozen 86400-second wall cap")
            manifest = run_manifest(args, audit, identity, pilots)
            manifest_path = run / "RUN_MANIFEST.json"
            if args.resume:
                require(qualify.json_file(qualify.regular_file(manifest_path)) ==
                        manifest, "Compact resumed source/data/pilot differs")
            else:
                qualify.write_once(manifest_path, manifest)
            manifest_sha = qualify.sha256(manifest_path)
            attempt = new_attempt(run)
            qualify.write_once(attempt / "ATTEMPT.json", {
                "schema": "research5.qwen4-game-operations-compact-attempt.v1",
                "status": "started", "run_manifest_sha256": manifest_sha,
                "lease_sha256": qualify.sha256(args.lease_file),
                "parent_pid": os.getpid(), "owner_nonce_sha256_prefix":
                    owner["nonce"][:8], "started_utc": qualify.utc(),
                "memory_telemetry_only": before["memory_telemetry_only"]})
            model_access(owner, args.lease_file, model_dir,
                         identity["manifest_sha256"])
            runtime = prepare_runtime(patch)
            model, tokenizer = mlx_lm.load(str(model_dir), lazy=False)
            _MODEL_ACTIVE = True
            for row in train_rows + dev_rows:
                model_access(owner, args.lease_file, model_dir,
                             identity["manifest_sha256"])
                qualify.validate_runtime_tokenizer(tokenizer, row)
                action = tokenizer.decode(row["input_ids"][
                    row["action_start_token"]:row["eos_position"]],
                    skip_special_tokens=False)
                require(action == row["messages"][-1]["content"]
                        and json.loads(action) == row["target_action"],
                        f"Compact action token span differs: {row['id']}")
            layers, targets, config, static = setup_adapter(model, model_dir)
            targets_path = run / "TARGETS.json"
            if args.resume:
                require(qualify.json_file(qualify.regular_file(targets_path)) ==
                        targets, "Resumed compact target inventory differs")
            else:
                qualify.write_once(targets_path, targets)
                qualify.write_once(run / "MEMORY_ESTIMATE.json", static)
                qualify.write_once(run / "DATASET_AUDIT.json", audit)
            require(qualify.json_file(run / "DATASET_AUDIT.json") == audit,
                    "Resumed compact dataset audit differs")
            checkpoints = checkpoint_records(run, manifest_sha, audit)
            completed = len(checkpoints)
            restore = qualify.enable_gradient_checkpointing(layers,
                                                            ple_patch=True)
            optimizer = optim.Adam(learning_rate=LR)
            value_grad = nn.value_and_grad(model, full_head_loss)
            if checkpoints:
                previous = qualify.json_file(Path(checkpoints[-1][
                    "candidate_path"]))
                restored = original_train.restore_epoch(model, optimizer,
                                                         previous, dev_rows[0])
                qualify.write_once(attempt / "RESTORE_VERIFIED.json", restored)
            updates = completed * UPDATES_PER_EPOCH
            started = time.perf_counter()
            with (attempt / "UPDATES.jsonl").open("x", encoding="utf-8",
                                                  newline="\n") as progress:
                for epoch in range(completed + 1, EPOCHS + 1):
                    model.train()
                    for row in mixed_epoch(train_rows, epoch):
                        model_access(owner, args.lease_file, model_dir,
                                     identity["manifest_sha256"])
                        require(time.perf_counter() - started <=
                                args.max_wall_seconds,
                                "Compact SFT attempt exceeded fixed wall limit")
                        loss, grads = value_grad(model, row["input_ids"],
                                                 row["prompt_tokens"])
                        mx.eval(loss, grads)
                        value = float(loss.item())
                        require(math.isfinite(value),
                                f"Nonfinite compact SFT loss at update {updates+1}")
                        model_access(owner, args.lease_file, model_dir,
                                     identity["manifest_sha256"])
                        optimizer.update(model, grads)
                        mx.eval(model.parameters(), optimizer.state)
                        updates += 1
                        record = {"update": updates, "epoch": epoch,
                                  "row_id": row["id"],
                                  "row_source": "compact" if row["schema"] ==
                                      ROW_SCHEMA else "original",
                                  "loss": value,
                                  "mlx_memory": qualify.mlx_memory(mx)}
                        if updates % 32 == 0:
                            record["system_memory_telemetry_only"] = system_telemetry()
                        progress.write(json.dumps(record, sort_keys=True,
                                                  allow_nan=False) + "\n")
                        progress.flush()
                        os.fsync(progress.fileno())
                        mx.clear_cache()
                    require(updates == epoch * UPDATES_PER_EPOCH,
                            "Compact epoch optimizer update count differs")
                    model_access(owner, args.lease_file, model_dir,
                                 identity["manifest_sha256"])
                    previous_updates = updates
                    scored, summary = score_dev(model, dev_rows,
                        lambda: model_access(owner, args.lease_file,
                                             model_dir,
                                             identity["manifest_sha256"]))
                    require(updates == previous_updates,
                            "Compact DEV scoring changed optimizer state")
                    save_epoch(model, optimizer, run, epoch, config, scored,
                               summary, dev_rows[0], manifest_sha,
                               identity["manifest_sha256"], audit)
                    candidate_path = run / f"epoch{epoch:02d}/CANDIDATE.json"
                    checkpoint = {"rank": RANK, "epoch": epoch,
                                  "optimizer_updates": updates,
                                  "candidate_path": str(candidate_path),
                                  "candidate_sha256": qualify.sha256(candidate_path)}
                    append_checkpoint(run, checkpoint)
                    checkpoints.append(checkpoint)
                    qualify.write_once(attempt / f"EPOCH{epoch:02d}_TELEMETRY.json", {
                        "schema": "research5.qwen4-compact-epoch-telemetry.v1",
                        "epoch": epoch, "optimizer_updates": updates,
                        "candidate_sha256": checkpoint["candidate_sha256"],
                        "mlx_memory": qualify.mlx_memory(mx),
                        "system_memory_telemetry_only": system_telemetry()})
            require(updates == EPOCHS * UPDATES_PER_EPOCH
                    and len(checkpoints) == EPOCHS,
                    "Compact three-epoch trajectory incomplete")
            candidate_path = run / "epoch03/CANDIDATE.json"
            final = qualify.json_file(candidate_path)
            result = {"schema": RESULT_SCHEMA, "status": "complete",
                      "fixed_candidate_epoch": 3, "rank": RANK,
                      "target_preset": PRESET,
                      "optimizer_updates": updates,
                      "run_manifest_sha256": manifest_sha,
                      "candidate_path": str(candidate_path),
                      "candidate_sha256": qualify.sha256(candidate_path),
                      "adapter_sha256": final["adapter_sha256"],
                      "model_identity_sha256": identity["manifest_sha256"],
                      "compact_protocol_sha256": PROTOCOL_SHA256,
                      "compact_source_manifest_sha256": SOURCE_SHA256,
                      "compact_dataset_manifest_sha256":
                          audit["compact_dataset_manifest_sha256"],
                      "original_dataset_manifest_sha256":
                          audit["original_dataset_manifest_sha256"],
                      "training_mixture": {"original_once": ORIGINAL_COUNT,
                          "compact_twice": COMPACT_COUNT * REPEAT,
                          "updates_per_epoch": UPDATES_PER_EPOCH},
                      "development_role": "secondary_diagnostic_not_selection",
                      "trajectory_initialized_from_pinned_base": True,
                      "resumed_from_complete_epoch": completed if args.resume
                          else None,
                      "runtime": runtime,
                      "attempt_wall_seconds": time.perf_counter()-started,
                      "finished_utc": qualify.utc()}
            if restore is not None:
                restore()
                restore = None
            model = tokenizer = optimizer = layers = None
            gc.collect()
            mx.clear_cache()
            _MODEL_ACTIVE = False
            qualify.write_once(attempt / "ATTEMPT_RESULT.json", result)
            qualify.write_once(run / "RESULT.json", result)
            return result
    except Exception as exc:
        if attempt is not None and not (attempt / "ATTEMPT_RESULT.json").exists():
            qualify.write_once(attempt / "ATTEMPT_RESULT.json", {
                "schema": RESULT_SCHEMA, "status": "failed",
                "error_type": type(exc).__name__,
                "finished_utc": qualify.utc()})
        raise
    finally:
        if restore is not None:
            restore()
        model = tokenizer = optimizer = None
        gc.collect()
        try:
            mx.clear_cache()
        except Exception:
            pass


def verify_final(args, dev_rows: list[dict], audit: dict) -> dict:
    global _MODEL_ACTIVE
    import mlx.core as mx
    import mlx_lm

    run = qualify.within_local(args.output_dir)
    require(run.is_dir() and run.parent == RUNS.resolve(strict=True)
            and not run.is_symlink(),
            "Compact reload needs one completed private SFT run")
    manifest_path = qualify.regular_file(run / "RUN_MANIFEST.json")
    manifest = qualify.json_file(manifest_path)
    result_path = qualify.regular_file(run / "RESULT.json")
    result = qualify.json_file(result_path)
    require(result.get("schema") == RESULT_SCHEMA
            and result.get("status") == "complete"
            and result.get("fixed_candidate_epoch") == 3
            and result.get("optimizer_updates") == EPOCHS * UPDATES_PER_EPOCH
            and result.get("run_manifest_sha256") == qualify.sha256(manifest_path)
            and result.get("compact_protocol_sha256") == PROTOCOL_SHA256
            and not (run / "WINNER_VERIFIED.json").exists(),
            "Compact fixed epoch-3 result or unique reload differs")
    with model_owner("compact_verify") as owner:
        before = preflight()
        identity, model_dir, patch, tokenizer_path = identity_gate(args)
        pilots = verify_pilots(args.pilot_receipt or [], audit,
                               identity["manifest_sha256"])
        require(manifest == run_manifest(args, audit, identity, pilots),
                "Compact run manifest no longer matches frozen inputs")
        records = checkpoint_records(run, qualify.sha256(manifest_path), audit)
        require(len(records) == EPOCHS,
                "Compact final reload needs three immutable checkpoints")
        candidate_path = run / "epoch03/CANDIDATE.json"
        candidate = qualify.json_file(candidate_path)
        require(candidate.get("candidate_role") == "fixed_final_epoch3"
                and candidate.get("model_identity_sha256") ==
                    identity["manifest_sha256"]
                and result.get("candidate_path") == str(candidate_path)
                and result.get("candidate_sha256") ==
                    qualify.sha256(candidate_path)
                and result.get("adapter_sha256") ==
                    candidate["adapter_sha256"],
                "Compact final candidate is not frozen epoch3")
        model_access(owner, args.lease_file, model_dir,
                     identity["manifest_sha256"])
        runtime = prepare_runtime(patch)
        tensor = qualify.within_local(Path(candidate["adapter_path"]))
        adapter_dir = tensor.parent
        reference = qualify.within_local(Path(
            candidate["logit_reference_path"]))
        parity = reload_adapter(model_dir, adapter_dir, tensor,
                                reference, dev_rows[0]["input_ids"])
        model_access(owner, args.lease_file, model_dir,
                     identity["manifest_sha256"])
        model, tokenizer = mlx_lm.load(str(model_dir),
                                       adapter_path=str(adapter_dir), lazy=False)
        _MODEL_ACTIVE = True
        try:
            for row in dev_rows:
                qualify.validate_runtime_tokenizer(tokenizer, row)
            replayed, summary = score_dev(model, dev_rows,
                lambda: model_access(owner, args.lease_file, model_dir,
                                     identity["manifest_sha256"]))
            comparison = compare_dev(candidate["development_rows"], replayed)
            old = candidate["development_summary"]["by_source"]
            new = summary["by_source"]
            require(all(abs(old[name]["action_token_nll"] -
                            new[name]["action_token_nll"]) <= 1e-3
                        for name in ("original", "compact")),
                    "Compact reload secondary DEV summary differs")
        finally:
            del model, tokenizer
            gc.collect()
            mx.clear_cache()
            _MODEL_ACTIVE = False
        verified = {"schema": RELOAD_SCHEMA, "status": "verified",
                    "fixed_candidate_epoch": 3,
                    "optimizer_updates": 0,
                    "compact_protocol_sha256": PROTOCOL_SHA256,
                    "compact_source_manifest_sha256": SOURCE_SHA256,
                    "compact_dataset_manifest_sha256":
                        audit["compact_dataset_manifest_sha256"],
                    "original_dataset_manifest_sha256":
                        audit["original_dataset_manifest_sha256"],
                    "model_identity_sha256": identity["manifest_sha256"],
                    "tokenizer_manifest_sha256": qualify.sha256(tokenizer_path),
                    "run_manifest_sha256": qualify.sha256(manifest_path),
                    "result_sha256": qualify.sha256(result_path),
                    "candidate_sha256": qualify.sha256(candidate_path),
                    "adapter_sha256": qualify.sha256(tensor),
                    "adapter_tensor_max_abs": parity["adapter_tensor_max_abs"],
                    "fixed_token_logit_max_abs":
                        parity["fixed_token_logit_max_abs"],
                    "development_parity": comparison,
                    "development_role": "secondary_diagnostic_not_selection",
                    "runtime": runtime, "preflight": before,
                    "finished_utc": qualify.utc()}
        qualify.write_once(run / "WINNER_VERIFIED.json", verified)
        return verified


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("audit", "issue-lease", "pilot",
                                         "train", "verify"))
    parser.add_argument("--compact-protocol-sha256", required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--compact-dataset-dir", type=Path)
    parser.add_argument("--original-dataset-dir", type=Path)
    parser.add_argument("--tokenizer-manifest", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--identity-manifest", type=Path)
    parser.add_argument("--patch-file", type=Path)
    parser.add_argument("--ple-probe", type=Path)
    parser.add_argument("--lease-file", type=Path)
    parser.add_argument("--lease-seconds", type=int, default=100000)
    parser.add_argument("--pilot-row-id")
    parser.add_argument("--pilot-receipt", type=Path, action="append")
    parser.add_argument("--max-wall-seconds", type=int, default=86400)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    try:
        load_protocol(args.compact_protocol_sha256)
        if args.mode == "issue-lease":
            require(all((args.model_dir, args.identity_manifest,
                         args.output_dir)),
                    "Compact lease needs model, identity and new output")
            result = issue_lease(args.model_dir, args.identity_manifest,
                                 args.output_dir, args.lease_seconds)
        else:
            require(all((args.compact_dataset_dir, args.original_dataset_dir,
                         args.tokenizer_manifest, args.output_dir)),
                    "Compact mode needs both sealed datasets and output")
            train_rows, dev_rows, audit = load_datasets(
                args.compact_dataset_dir, args.original_dataset_dir,
                args.tokenizer_manifest)
            if args.mode == "audit":
                output = output_directory(args.output_dir, AUDITS)
                qualify.write_once(output / "AUDIT.json", audit)
                result = audit
            else:
                require(all((args.model_dir, args.identity_manifest,
                             args.patch_file, args.ple_probe, args.lease_file)),
                        "Compact model mode needs pinned model, PLE proof and lease")
                if args.mode == "pilot":
                    require(isinstance(args.pilot_row_id, str)
                            and not args.resume and args.max_wall_seconds == 5400,
                            "Compact pilot needs median/maximum row and 5400s cap")
                    result = run_pilot(args, train_rows, audit)
                elif args.mode == "train":
                    result = run_training(args, train_rows, dev_rows, audit)
                else:
                    require(not args.resume,
                            "Compact fixed-candidate reload cannot resume")
                    result = verify_final(args, dev_rows, audit)
        print(json.dumps({"status": result.get("status"),
                          "schema": result.get("schema"),
                          "output_dir": str(args.output_dir)},
                         sort_keys=True))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "failed",
                          "error_type": type(exc).__name__,
                          "error": str(exc)}, sort_keys=True), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
