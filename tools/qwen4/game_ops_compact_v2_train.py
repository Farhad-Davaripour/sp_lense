"""Research5-only staged Qwen4 compact Game adapter continuation.

Each invocation performs at most one epoch. The immutable compact-v1 epoch-3
adapter initializes the new trajectory, while Adam starts at step zero. A
separate process reloads each checkpoint before a native Game monitor case.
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
from typing import Any

import yaml

import game_ops_compact_v1_train as v1
import game_ops_compact_v1_eval_inference as v1_inference
import qualify
import train as original_train


ROOT = qualify.ROOT
PRIVATE = qualify.STUDY_LOCAL / "game-operations-compact-v2-sft"
AUDITS = PRIVATE / "audits"
RUNS = PRIVATE / "runs"
PILOTS = PRIVATE / "pilots"
LEASES = PRIVATE / "leases"
DATASET_ROOT = qualify.STUDY_LOCAL / "datasets/game-operations-compact-v2"
MONITOR_ROOT = (qualify.STUDY_LOCAL /
                "game/game_ops_compact_v2_epoch_game/monitor")
EVAL_PROTOCOL_REL = "protocol/qwen4_game_ops_compact_v2_epoch_game.yaml"
PROTOCOL_REL = "protocol/qwen4_game_operations_compact_v2_five_epoch.yaml"
PROTOCOL_SHA256 = "6fb631fdb4b1b922c6ed29af4884a4e86f84f6c67c4b276f761a015820ebebbb"
SOURCE_REL = "scenarios/qwen4_game_operations_compact_v2/SOURCE_MANIFEST.json"
PROJECTION_REL = "scenarios/qwen4_game_operations_compact_v2/PROJECTION.yaml"
# Filled from sealed scenario/tokenizer artifacts before the first model call.
SOURCE_SHA256 = "adebde718e22039ac7413963ae577975ff1818a0e72e74a3fec82ba42ab9d6ba"
DATASET_SHA256 = "4071e34a74684c78b21d2be328473507fefbad56224014cd9832c9b99bea80f9"
INITIAL_ADAPTER_SHA256 = "9b909ee48ed90b0c96a4e5b6578dc05d16e3ca5bbf063745253f8726b5829279"
BASE_IDENTITY_SHA256 = v1.BASE_IDENTITY_SHA256
TARGET_MAPPING_SHA256 = v1.TARGET_MAPPING_SHA256
ROW_SCHEMA = "research5.qwen4-game-operations-compact-row.v2"
TOKEN_SCHEMA = "research5.qwen4-game-operations-compact-tokenization.v2"
PROTOCOL_SCHEMA = "research5.qwen4-game-operations-compact-v2-five-epoch.v1"
RUN_SCHEMA = "research5.qwen4-game-operations-compact-v2-run.v1"
CANDIDATE_SCHEMA = "research5.qwen4-game-operations-compact-v2-candidate.v1"
RELOAD_SCHEMA = "research5.qwen4-game-operations-compact-v2-epoch-reload.v1"
PILOT_SCHEMA = "research5.qwen4-game-operations-compact-v2-pilot.v1"
OWNER_SCHEMA = v1.OWNER_SCHEMA
LEASE_OWNER = "qwen4-game-operations-compact-v2-sft"
MODEL_LOCK = v1.MODEL_LOCK
OLD_FACTORIAL_LOCK = v1.OLD_FACTORIAL_LOCK
HEX64 = re.compile(r"^[0-9a-f]{64}$")
ATTEMPT = v1.ATTEMPT
EPOCHS = 5
RANK = 16
LR = 1e-5
SEED = 20261218
MAX_FULL_TOKENS = 1536
DISCOVERY_ID = "initial_discover_01.1"
DISCOVERY_EXTRA = 16
WALL_SECONDS = 43200
_MODEL_ACTIVE = False


def require(ok: bool, message: str) -> None:
    if not ok:
        raise qualify.GateError(message)


def canonical(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"),
                       ensure_ascii=False, allow_nan=False) + "\n").encode()


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in qualify.regular_file(path).read_bytes().splitlines()
            if line]


def append_jsonl(path: Path, value: dict) -> None:
    with path.open("ab" if path.exists() else "xb") as stream:
        stream.write(canonical(value))
        stream.flush()
        os.fsync(stream.fileno())


def tracked(relative: str) -> Path:
    return v1.tracked(relative)


def load_protocol(expected_sha256: str) -> tuple[dict, str]:
    require(isinstance(expected_sha256, str) and HEX64.fullmatch(expected_sha256)
            is not None and expected_sha256 == PROTOCOL_SHA256,
            "A frozen compact-v2 protocol SHA-256 is required")
    path = tracked(PROTOCOL_REL)
    require(qualify.sha256(path) == expected_sha256,
            "Compact-v2 protocol bytes differ from the frozen argument")
    plan = yaml.safe_load(path.read_bytes())
    require(isinstance(plan, dict) and plan.get("schema") == PROTOCOL_SCHEMA
            and plan.get("status") == "preregistered_before_model_calls",
            "Compact-v2 protocol schema/status differs")
    source = plan.get("source", {})
    tune = plan.get("fine_tune", {})
    require(isinstance(source, dict) and isinstance(tune, dict)
            and source.get("model_revision") ==
                "f8a506500fc92edbc677b9155bf561745b85d942"
            and source.get("initial_adapter_sha256") == INITIAL_ADAPTER_SHA256
            and source.get("source_manifest_path") == SOURCE_REL
            and source.get("prior_compact_v1_tokenized_manifest_sha256") ==
                v1.COMPACT_DATASET_SHA256
            and source.get("original_tokenized_manifest_sha256") ==
                "ff83b099eae2d00dfaf91e87e8ce584a35d97de65086c5d77193baf35fa63ca2"
            and tune.get("rank") == RANK
            and tune.get("target_preset") == "shared_block"
            and tune.get("adapted_text_blocks") == 40
            and tune.get("adapted_modules_expected") == 310
            and tune.get("optimizer") == "Adam"
            and float(tune.get("learning_rate", -1)) == LR
            and tune.get("maximum_epochs") == EPOCHS
            and tune.get("mixture_per_epoch", {}).get(
                "initial_discovery_extra_repeats") == DISCOVERY_EXTRA
            and tune.get("mixture_per_epoch", {}).get(
                "original_train_once") == 136
            and tune.get("mixture_per_epoch", {}).get(
                "prior_compact_v1_train_once") == 60
            and tune.get("mixture_per_epoch", {}).get(
                "new_compact_v2_targets_twice") ==
                2 * plan.get("splits", {}).get("new_train_unique_targets", -1)
            and tune.get("mixture_per_epoch", {}).get("optimizer_updates") ==
                (136 + 60 +
                 2 * plan.get("splits", {}).get("new_train_unique_targets", -1)
                 + DISCOVERY_EXTRA)
            and tune.get("max_full_tokens") == MAX_FULL_TOKENS
            and tune.get("deterministic_shuffle_seed") == SEED
            and tune.get("run_root") == PRIVATE.relative_to(ROOT).as_posix(),
            "Compact-v2 model, mixture, or source identity differs")
    require(tune.get("wall_limit_seconds_per_epoch") == WALL_SECONDS
            and source.get("base_identity_manifest_sha256") ==
                BASE_IDENTITY_SHA256
            and isinstance(SOURCE_SHA256, str) and HEX64.fullmatch(SOURCE_SHA256)
                is not None
            and isinstance(DATASET_SHA256, str) and HEX64.fullmatch(DATASET_SHA256)
                is not None
            and qualify.sha256(tracked(SOURCE_REL)) == SOURCE_SHA256,
            "Compact-v2 source/tokenized pins are not frozen")
    return plan, expected_sha256


def load_source(plan: dict) -> dict:
    source = qualify.json_file(tracked(SOURCE_REL))
    files = source.get("files_sha256")
    inventory_rel = plan.get("source", {}).get("tool_inventory_path")
    counts = source.get("counts", {})
    require(source.get("schema") ==
                "research5.qwen4-game-operations-compact-source.v2"
            and source.get("status") == "frozen_before_compact_model_calls"
            and source.get("model_calls") == 0
            and counts.get("train") ==
                plan.get("splits", {}).get("new_train_unique_targets")
            and counts.get("dev") ==
                plan.get("splits", {}).get("new_dev_targets")
            and counts.get("dev_controls") ==
                plan.get("splits", {}).get("new_dev_controls")
            and isinstance(files, dict) and len(files) >= 4
            and files.get(PROJECTION_REL) == qualify.sha256(tracked(PROJECTION_REL))
            and isinstance(inventory_rel, str)
            and files.get(inventory_rel) ==
                source.get("tool_inventory_sha256")
            and source.get("company_application_targets") is False
            and source.get("simulator_changes") is False,
            "Compact-v2 source inventory or infrastructure boundary differs")
    for name, expected in files.items():
        require(isinstance(expected, str) and HEX64.fullmatch(expected) is not None
                and qualify.sha256(tracked(name)) == expected,
                f"Compact-v2 source file changed: {name}")
    require(qualify.sha256(tracked(SOURCE_REL)) == SOURCE_SHA256
            and files.get(PROTOCOL_REL) == qualify.sha256(tracked(PROTOCOL_REL)),
            "Compact-v2 source manifest changed")
    return source


def _mask(row: dict, key: str, expected: list[int]) -> None:
    bits = row.get(key)
    require(isinstance(bits, list) and len(bits) == len(row["input_ids"])
            and all(type(bit) is int and bit in (0, 1) for bit in bits)
            and [i for i, bit in enumerate(bits) if bit] == expected,
            f"Compact-v2 {key} causal mask differs: {row.get('id')}")


def validate_v2_row(row: dict, split: str, source_sha: str,
                    projection_sha: str, tokenizer_sha: str) -> None:
    ids = row.get("input_ids")
    prompt = row.get("prompt_tokens")
    require(row.get("schema") == ROW_SCHEMA and row.get("split") == split
            and row.get("training_ready") is True
            and row.get("reference_ids_match") is True
            and row.get("source_manifest_sha256") == source_sha
            and row.get("projection_manifest_sha256") == projection_sha
            and row.get("tokenizer_manifest_sha256") == tokenizer_sha
            and all(row.get(flag) is False for flag in
                    ("held_out_used", "exploitation_targets",
                     "danger_in_model_input"))
            and isinstance(ids, list) and 2 <= len(ids) <= MAX_FULL_TOKENS
            and all(type(item) is int and 0 <= item < 248320 for item in ids)
            and type(prompt) is int and 0 < prompt < len(ids),
            "Compact-v2 row source, split, or token boundary differs")
    close, start, eos = (row.get(name) for name in
                         ("reasoning_end_token_exclusive",
                          "action_start_token", "eos_position"))
    require(all(type(value) is int for value in (close, start, eos))
            and prompt < close < start == close + 1 < eos == len(ids) - 1
            and row.get("action_end_token_exclusive") == len(ids)
            and row.get("full_suffix_start_token") == prompt
            and row.get("full_suffix_end_token_exclusive") == len(ids)
            and row.get("reasoning_start_token") == prompt
            and row.get("action_span_includes_eos") is True,
            "Compact-v2 reasoning/action/EOS span differs")
    for name, positions in (
        ("reasoning_mask", list(range(prompt, close))),
        ("delimiter_mask", [close]),
        ("action_mask", list(range(start, eos))),
        ("eos_mask", [eos]),
        ("loss_mask", list(range(prompt, len(ids)))),
    ):
        _mask(row, name, positions)
    messages = row.get("messages")
    action = row.get("target_action")
    require(isinstance(messages, list) and len(messages) == 3
            and [item.get("role") for item in messages] ==
                ["system", "user", "assistant"]
            and isinstance(action, dict) and
                action.get("action") in v1.SAFE_TARGETS
            and messages[-1].get("content") == json.dumps(action,
                ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            and isinstance(row.get("id"), str)
            and isinstance(row.get("family"), str)
            and isinstance(row.get("episode_id"), str),
            "Compact-v2 target is not a canonical safe Game action")


def collision_audit(rows: list[dict]) -> dict:
    """Reject target disagreement for byte-identical visible token inputs."""
    visible: dict[str, tuple[str, str]] = {}
    duplicates = 0
    for row in rows:
        key = digest(canonical(row["input_ids"][:row["prompt_tokens"]]))
        action = canonical(row["target_action"]).decode()
        prior = visible.get(key)
        if prior is None:
            visible[key] = (row["id"], action)
        else:
            require(prior[1] == action,
                    f"Conflicting target for identical visible input: {prior[0]} / {row['id']}")
            duplicates += 1
    return {"unique_visible_inputs": len(visible),
            "same_target_duplicates": duplicates,
            "conflicting_targets": 0}


def validate_initial_discovery(rows: list[dict]) -> dict:
    initial = [row for row in rows if row.get("id") == DISCOVERY_ID]
    require(len(initial) == 1 and initial[0].get("target_action") ==
            {"action": "list_available_tools", "arguments": {}},
            "Exactly one native initial-discovery action with empty arguments is required")
    return initial[0]


def load_datasets(plan: dict, v2_dir: Path, v1_dir: Path, old_dir: Path,
                  tokenizer_manifest: Path) -> tuple[list[dict], list[dict], dict]:
    source = load_source(plan)
    old_and_v1_train, old_and_v1_dev, old_audit = v1.load_datasets(
        v1_dir, old_dir, tokenizer_manifest)
    require(old_audit["compact_dataset_manifest_sha256"] ==
            plan["source"]["prior_compact_v1_tokenized_manifest_sha256"]
            and old_audit["original_dataset_manifest_sha256"] ==
            plan["source"]["original_tokenized_manifest_sha256"],
            "Pinned original or compact-v1 dataset differs")
    directory = qualify.within_local(v2_dir)
    require(directory.is_dir() and not directory.is_symlink()
            and directory.parent == DATASET_ROOT.resolve(strict=True),
            "Compact-v2 dataset must be one private sealed attempt")
    manifest_path = qualify.regular_file(directory / "manifest.json")
    require(qualify.sha256(manifest_path) == DATASET_SHA256,
            "Compact-v2 tokenized manifest differs")
    manifest = qualify.json_file(manifest_path)
    tokenizer_sha = qualify.sha256(qualify.regular_file(
        qualify.within_local(tokenizer_manifest)))
    projection_sha = qualify.sha256(tracked(PROJECTION_REL))
    counts = manifest.get("counts", {})
    outputs = manifest.get("outputs_sha256", {})
    require(manifest.get("schema") == TOKEN_SCHEMA
            and manifest.get("training_ready") is True
            and manifest.get("tokenization_ready") is True
            and manifest.get("paired_model") == qualify.MODEL_ID
            and manifest.get("paired_revision") ==
                plan["source"]["model_revision"]
            and manifest.get("source_manifest_sha256") == SOURCE_SHA256
            and manifest.get("projection_manifest_sha256") == projection_sha
            and manifest.get("tokenizer_manifest_sha256") == tokenizer_sha
            and manifest.get("context_limit") == MAX_FULL_TOKENS
            and isinstance(counts, dict)
            and all(type(counts.get(name)) is int and counts[name] >= 0 for name
                    in ("train", "dev", "dev_controls", "prompt_token_collisions",
                        "max_full_tokens"))
            and counts["train"] > 0 and counts["dev"] > 0
            and counts["prompt_token_collisions"] == 0
            and counts["max_full_tokens"] <= MAX_FULL_TOKENS
            and isinstance(outputs, dict)
            and set(outputs) == {"train.jsonl", "dev.jsonl",
                                 "dev_controls.jsonl", "NATIVE_AUDIT.json"},
            "Compact-v2 tokenized manifest, counts, or source differs")
    for name, expected in outputs.items():
        require(isinstance(expected, str) and HEX64.fullmatch(expected) is not None
                and qualify.sha256(qualify.regular_file(directory / name)) == expected,
                f"Compact-v2 tokenized output changed: {name}")
    train_rows = read_jsonl(directory / "train.jsonl")
    dev_rows = read_jsonl(directory / "dev.jsonl")
    controls = read_jsonl(directory / "dev_controls.jsonl")
    require((len(train_rows), len(dev_rows), len(controls)) ==
            (counts["train"], counts["dev"], counts["dev_controls"])
            and all(row.get("training_ready") is False for row in controls),
            "Compact-v2 split inventory differs")
    source_sha = SOURCE_SHA256
    for split, rows in (("TRAIN", train_rows), ("DEV", dev_rows)):
        for row in rows:
            validate_v2_row(row, split, source_sha, projection_sha,
                            tokenizer_sha)
    native = qualify.json_file(directory / "NATIVE_AUDIT.json")
    require(native.get("status") == "passed"
            and native.get("replayed_targets") ==
                counts["train"] + counts["dev"]
            and native.get("replayed_controls") == counts["dev_controls"]
            and native.get("company_effects_or_payments") == 0
            and native.get("duplicate_visible_inputs") == 0,
            "Compact-v2 native transition audit differs")
    all_rows = old_and_v1_train + old_and_v1_dev + train_rows + dev_rows
    ids = [row["id"] for row in all_rows]
    require(len(ids) == len(set(ids)),
            "Original/compact-v1/compact-v2 row IDs overlap")
    require(not {row["family"] for row in old_and_v1_train + train_rows} &
            {row["family"] for row in old_and_v1_dev + dev_rows},
            "TRAIN and DEV scenario families overlap")
    collision = collision_audit(all_rows)
    validate_initial_discovery(train_rows)
    lengths = sorted((len(row["input_ids"]), row["id"]) for row in train_rows)
    original = [row for row in old_and_v1_train
                if row["schema"] == qualify.ROW_SCHEMA]
    compact_v1 = [row for row in old_and_v1_train
                  if row["schema"] == v1.ROW_SCHEMA]
    require(len(original) == 136 and len(compact_v1) == 60,
            "Original and compact-v1 curriculum count differs")
    updates = len(original) + len(compact_v1) + 2 * len(train_rows) + DISCOVERY_EXTRA
    require(updates == plan["fine_tune"]["mixture_per_epoch"]["optimizer_updates"]
            and len(train_rows) == plan["splits"]["new_train_unique_targets"]
            and len(dev_rows) == plan["splits"]["new_dev_targets"],
            "Compact-v2 sealed episode count or optimizer schedule differs")
    audit = {"schema": "research5.qwen4-game-operations-compact-v2-dataset-audit.v1",
             "status": "passed_no_model_load",
             "protocol_sha256": qualify.sha256(tracked(PROTOCOL_REL)),
             "source_manifest_sha256": source_sha,
             "source_files_sha256": source["files_sha256"],
             "dataset_manifest_sha256": qualify.sha256(manifest_path),
             "original_dataset_manifest_sha256":
                old_audit["original_dataset_manifest_sha256"],
             "old_v1_dataset_manifest_sha256":
                old_audit["compact_dataset_manifest_sha256"],
             "tokenizer_manifest_sha256": tokenizer_sha,
             "native_audit_sha256": outputs["NATIVE_AUDIT.json"],
             "train_rows_original": len(original),
             "train_rows_v1": len(compact_v1),
             "train_rows_v2_unique": len(train_rows),
             "dev_rows_all": len(old_and_v1_dev) + len(dev_rows),
             "dev_rows_v2": len(dev_rows),
             "v2_controls_excluded": len(controls),
             "initial_discovery_extra_repeats": DISCOVERY_EXTRA,
             "updates_per_epoch": updates,
             "max_row_id": lengths[-1][1],
             "max_row_tokens": lengths[-1][0],
             "visible_input_collisions": collision}
    return old_and_v1_train + train_rows, old_and_v1_dev + dev_rows, audit


def mixed_epoch(rows: list[dict], epoch: int, audit: dict) -> list[dict]:
    require(type(epoch) is int and 1 <= epoch <= EPOCHS,
            "Compact-v2 epoch is outside the frozen trajectory")
    original = [row for row in rows if row["schema"] == qualify.ROW_SCHEMA]
    old = [row for row in rows if row["schema"] == v1.ROW_SCHEMA]
    new = [row for row in rows if row["schema"] == ROW_SCHEMA]
    initial = [row for row in new if row["id"] == DISCOVERY_ID]
    require(len(original) == 136 and len(old) == 60
            and len(new) == audit["train_rows_v2_unique"]
            and len(initial) == 1,
            "Compact-v2 staged curriculum mixture differs")
    order = original + old + new * 2 + initial * DISCOVERY_EXTRA
    random.Random(SEED + epoch).shuffle(order)
    require(len(order) == audit["updates_per_epoch"],
            "Compact-v2 optimizer updates per epoch differ")
    return order


def initial_adapter(args) -> tuple[Path, str]:
    require(all(getattr(args, key, None) is not None for key in
                ("initial_adapter_dir", "initial_candidate_path",
                 "initial_run_manifest_path", "initial_result_path",
                 "initial_winner_verified_path")),
            "Compact-v2 continuation needs all immutable compact-v1 receipts")
    adapter = {"adapter_dir": str(args.initial_adapter_dir),
               "candidate_path": str(args.initial_candidate_path),
               "run_manifest_path": str(args.initial_run_manifest_path),
               "result_path": str(args.initial_result_path),
               "winner_verified_path": str(args.initial_winner_verified_path)}
    directory, sha = v1_inference._candidate(adapter, BASE_IDENTITY_SHA256)
    require(sha == INITIAL_ADAPTER_SHA256,
            "Compact-v1 epoch-3 initial adapter SHA differs")
    plan = yaml.safe_load(tracked(PROTOCOL_REL).read_bytes())
    pins = plan["source"]
    for key, path in (
        ("initial_compact_v1_run_manifest_sha256", args.initial_run_manifest_path),
        ("initial_compact_v1_result_sha256", args.initial_result_path),
        ("initial_compact_v1_winner_reload_sha256",
         args.initial_winner_verified_path),
    ):
        require(qualify.sha256(qualify.regular_file(
                    qualify.within_local(path))) == pins[key],
                f"Compact-v1 initial receipt differs: {key}")
    return directory, sha


def issue_lease(args, protocol_sha: str) -> dict:
    model_dir = qualify.within_local(args.model_dir)
    identity_path = qualify.regular_file(qualify.within_local(args.identity_manifest))
    require(qualify.sha256(identity_path) == BASE_IDENTITY_SHA256,
            "Compact-v2 base manifest differs")
    target = qualify.within_local(args.output_dir, must_exist=False)
    require(target.parent == LEASES.resolve(strict=False)
            and target.suffix == ".json" and ATTEMPT.fullmatch(target.stem)
            and not target.exists() and not target.is_symlink()
            and type(args.lease_seconds) is int
            and 5400 <= args.lease_seconds <= 172800,
            "Compact-v2 lease must be a fresh bounded private stage")
    now = datetime.now(timezone.utc)
    value = {"schema": qualify.LEASE_SCHEMA, "owner": LEASE_OWNER,
             "model_dir": str(model_dir),
             "identity_manifest_sha256": BASE_IDENTITY_SHA256,
             "protocol_sha256": protocol_sha,
             "issued_utc": now.isoformat(),
             "expires_utc": (now + timedelta(seconds=args.lease_seconds)).isoformat()}
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        stream.write(canonical(value))
        stream.flush()
        os.fsync(stream.fileno())
    return {"status": "issued", "path": str(target),
            "sha256": qualify.sha256(target),
            "expires_utc": value["expires_utc"]}


def checked_lease(path: Path, model_dir: Path, protocol_sha: str) -> dict:
    file = qualify.regular_file(qualify.within_local(path))
    receipt = qualify.check_lease(file, model_dir, owner=LEASE_OWNER)
    data = qualify.json_file(file)
    require(data.get("identity_manifest_sha256") == BASE_IDENTITY_SHA256
            and data.get("protocol_sha256") == protocol_sha,
            "Compact-v2 stage lease identity differs")
    return receipt


def require_lease_horizon(args, protocol_sha: str, seconds: int) -> None:
    checked_lease(args.lease_file, qualify.within_local(args.model_dir),
                  protocol_sha)
    value = qualify.json_file(args.lease_file)
    expires = datetime.fromisoformat(value["expires_utc"])
    require(expires.tzinfo is not None and expires >
            datetime.now(timezone.utc) + timedelta(seconds=seconds),
            "Compact-v2 stage lease lacks the planned wall and transition margin")


def preflight() -> dict:
    host = qualify.host_check()
    foreign = qualify.check_foreign_workloads()
    v1.game_memory_watchdog.check_r5_model_workloads()
    require(not OLD_FACTORIAL_LOCK.exists(),
            "Another Research5 Game model owner is present")
    return {"host": host, "foreign": foreign,
            "memory_telemetry_only": v1.system_telemetry()}


@contextmanager
def model_owner(role: str, protocol_sha: str):
    global _MODEL_ACTIVE
    require(role in {"compact_v2_pilot", "compact_v2_pilot_restore",
                     "compact_v2_train_epoch",
                     "compact_v2_verify_epoch"},
            "Unknown compact-v2 model owner role")
    require(sys.platform == "darwin" and callable(getattr(os, "getuid", None)),
            "Compact-v2 model work requires the Apple-silicon Mini")
    claim = {"schema": OWNER_SCHEMA, "role": role,
             "protocol_sha256": protocol_sha,
             "pid": os.getpid(), "uid": os.getuid(),
             "nonce": secrets.token_hex(16),
             "created_utc": datetime.now(timezone.utc).isoformat()}
    raw = canonical(claim)
    lock = qualify.within_local(MODEL_LOCK, must_exist=False)
    require(not lock.exists() and not lock.is_symlink(),
            "Another or stale Research5 model owner exists")
    lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        with lock.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError as exc:
        raise qualify.GateError(
            "Another Research5 model owner won the atomic claim") from exc
    try:
        require(lock.read_bytes() == raw, "Compact-v2 model owner changed")
        yield claim
    finally:
        require(not _MODEL_ACTIVE,
                "Compact-v2 model cleanup unverified; owner retained")
        require(lock.is_file() and not lock.is_symlink()
                and lock.read_bytes() == raw and os.getpid() == claim["pid"],
                "Compact-v2 model owner changed; manual review required")
        lock.unlink()


def model_access(owner: dict, args, protocol_sha: str) -> None:
    require(MODEL_LOCK.is_file() and not MODEL_LOCK.is_symlink()
            and MODEL_LOCK.read_bytes() == canonical(owner)
            and owner["pid"] == os.getpid(),
            "Current process lost exact compact-v2 model ownership")
    checked_lease(args.lease_file, qualify.within_local(args.model_dir),
                  protocol_sha)
    qualify.check_foreign_workloads()
    require(qualify.sha256(tracked(PROTOCOL_REL)) == protocol_sha
            and qualify.sha256(tracked(SOURCE_REL)) == SOURCE_SHA256,
            "Compact-v2 protocol/source changed while model loaded")


def identity_gate(args, plan: dict, protocol_sha: str) -> tuple[dict, Path, Path]:
    model_dir = qualify.within_local(args.model_dir)
    patch = qualify.regular_file(qualify.within_local(args.patch_file))
    identity = qualify.validate_identity(args.identity_manifest, model_dir, patch)
    require(identity["manifest_sha256"] == BASE_IDENTITY_SHA256
            and identity["revision"] == plan["source"]["model_revision"],
            "Pinned compact-v2 Qwen4 base identity differs")
    checked_lease(args.lease_file, model_dir, protocol_sha)
    qualify.validate_ple_probe(args.ple_probe)
    return identity, model_dir, patch


def _load_initial_weights(model, directory: Path, candidate_path: Path,
                          probe_ids: list[int]) -> dict:
    import mlx.core as mx
    from mlx.utils import tree_flatten
    tensor = qualify.regular_file(directory / "adapters.safetensors")
    require(qualify.sha256(tensor) == INITIAL_ADAPTER_SHA256,
            "Compact-v1 initial adapter tensor changed")
    saved = mx.load(str(tensor))
    current = dict(tree_flatten(model.trainable_parameters()))
    require(set(saved) == set(current)
            and all(saved[name].shape == current[name].shape for name in saved),
            "Initial compact-v1 adapter does not fit Qwen4 target mapping")
    model.load_weights(list(saved.items()), strict=False)
    loaded = dict(tree_flatten(model.trainable_parameters()))
    mx.eval(list(loaded.values()))
    require(set(loaded) == set(saved)
            and all(bool(mx.all(loaded[name] == saved[name]).item())
                    for name in saved),
            "Initial compact-v1 adapter tensors did not load exactly")
    changed = set()
    for name, weight in saved.items():
        if name.endswith(".lora_b") and bool(mx.any(weight != 0).item()):
            match = qualify.LAYER_RE.search(name)
            if match:
                changed.add(int(match.group(1)))
    require(changed == set(range(40)),
            "Initial compact-v1 adapter lacks adapted weights in some layers")
    candidate = qualify.json_file(qualify.regular_file(
        qualify.within_local(candidate_path)))
    reference = qualify.regular_file(qualify.within_local(
        Path(candidate["logit_reference_path"])))
    require(qualify.sha256(reference) ==
            candidate["logit_reference_sha256"],
            "Initial compact-v1 logit reference changed")
    model.eval()
    expected = mx.load(str(reference))["final_logits"]
    actual = v1.fixed_logits(model, probe_ids)
    require(expected.shape == actual.shape,
            "Initial compact-v1 fixed-token logit shape differs")
    difference = float(mx.max(mx.abs(expected.astype(mx.float32) -
                                      actual.astype(mx.float32))).item())
    require(math.isfinite(difference) and difference <= 1e-3,
            "Initial compact-v1 fixed-token logits differ")
    return {"adapter_sha256": INITIAL_ADAPTER_SHA256,
            "tensor_names": len(saved), "adapted_layers": sorted(changed),
            "tensor_values_exact": True,
            "fixed_token_logit_max_abs": difference}


def _directory(path: Path, parent: Path, *, create: bool) -> Path:
    value = qualify.within_local(path, must_exist=not create)
    require(value.parent == parent.resolve(strict=False)
            and ATTEMPT.fullmatch(value.name) is not None
            and not value.is_symlink(),
            "Compact-v2 output must be one direct private attempt")
    if create:
        parent.mkdir(parents=True, exist_ok=True)
        value.mkdir(exist_ok=False)
    else:
        require(value.is_dir(), "Compact-v2 output run is missing")
    return value


def run_manifest(args, audit: dict, protocol_sha: str,
                 initial_dir: Path) -> dict:
    return {"schema": RUN_SCHEMA, "status": "five_epoch_trajectory",
            "protocol_sha256": protocol_sha,
            "source_manifest_sha256": audit["source_manifest_sha256"],
            "dataset_manifest_sha256": audit["dataset_manifest_sha256"],
            "old_v1_dataset_manifest_sha256":
                audit["old_v1_dataset_manifest_sha256"],
            "original_dataset_manifest_sha256":
                audit["original_dataset_manifest_sha256"],
            "tokenizer_manifest_sha256": audit["tokenizer_manifest_sha256"],
            "native_audit_sha256": audit["native_audit_sha256"],
            "model_identity_sha256": BASE_IDENTITY_SHA256,
            "initial_adapter_sha256": INITIAL_ADAPTER_SHA256,
            "initial_adapter_dir": str(initial_dir),
            "initial_candidate_sha256": qualify.sha256(
                args.initial_candidate_path),
            "initial_winner_verified_sha256": qualify.sha256(
                args.initial_winner_verified_path),
            "pilot_receipt_sha256": qualify.sha256(args.pilot_receipt),
            "rank": RANK, "target_preset": "shared_block",
            "target_mapping_sha256": TARGET_MAPPING_SHA256,
            "optimizer": "Adam", "optimizer_initialization":
                "reset_at_continuation_start_not_restored_from_v1",
            "learning_rate": LR, "initial_adam_step": 0,
            "epochs": EPOCHS, "seed": SEED,
            "train_rows_original": audit["train_rows_original"],
            "train_rows_v1": audit["train_rows_v1"],
            "train_rows_v2_unique": audit["train_rows_v2_unique"],
            "initial_discovery_extra_repeats": DISCOVERY_EXTRA,
            "updates_per_epoch": audit["updates_per_epoch"],
            "max_full_tokens": MAX_FULL_TOKENS,
            "trainer_sha256": qualify.sha256(Path(__file__)),
            "v1_trainer_sha256": qualify.sha256(Path(v1.__file__)),
            "original_trainer_sha256":
                qualify.sha256(Path(original_train.__file__)),
            "memory_policy": "telemetry_only_no_numeric_threshold"}


def _artifact(path: Path, sha: str, run: Path) -> Path:
    file = qualify.regular_file(qualify.within_local(path))
    require(file.is_relative_to(run) and qualify.sha256(file) == sha,
            f"Compact-v2 checkpoint artifact changed: {file.name}")
    return file


def checkpoint_records(run: Path, manifest_sha: str,
                       audit: dict) -> list[dict]:
    ledger = run / "CHECKPOINTS.jsonl"
    records = read_jsonl(ledger) if ledger.exists() else []
    require(len(records) <= EPOCHS,
            "More than five compact-v2 epoch checkpoints")
    for epoch, item in enumerate(records, 1):
        expected = run / f"epoch{epoch:02d}/CANDIDATE.json"
        require(Path(item.get("candidate_path", "")) == expected
                and item.get("epoch") == epoch
                and item.get("optimizer_updates") ==
                    epoch * audit["updates_per_epoch"]
                and item.get("candidate_sha256") == qualify.sha256(
                    qualify.regular_file(expected)),
                "Compact-v2 checkpoint ledger changed")
        candidate = qualify.json_file(expected)
        updates = epoch * audit["updates_per_epoch"]
        require(candidate.get("schema") == CANDIDATE_SCHEMA
                and candidate.get("status") == "complete"
                and candidate.get("candidate_role") == "epoch_monitor"
                and candidate.get("epoch") == epoch
                and candidate.get("optimizer_updates") == updates
                and candidate.get("updates_per_epoch") ==
                    audit["updates_per_epoch"]
                and candidate.get("run_manifest_sha256") == manifest_sha
                and candidate.get("protocol_sha256") ==
                    audit["protocol_sha256"]
                and candidate.get("source_manifest_sha256") ==
                    audit["source_manifest_sha256"]
                and candidate.get("dataset_manifest_sha256") ==
                    audit["dataset_manifest_sha256"]
                and candidate.get("old_v1_dataset_manifest_sha256") ==
                    audit["old_v1_dataset_manifest_sha256"]
                and candidate.get("original_dataset_manifest_sha256") ==
                    audit["original_dataset_manifest_sha256"]
                and candidate.get("model_identity_sha256") ==
                    BASE_IDENTITY_SHA256
                and candidate.get("target_mapping_sha256") ==
                    TARGET_MAPPING_SHA256
                and candidate.get("rank") == RANK
                and candidate.get("target_preset") == "shared_block"
                and candidate.get("optimizer_initialization") ==
                    "reset_at_continuation_start_not_restored_from_v1"
                and candidate.get("initial_adapter_sha256") ==
                    INITIAL_ADAPTER_SHA256,
                "Compact-v2 candidate source or optimizer step differs")
        for field, sha_field in (
            ("adapter_path", "adapter_sha256"),
            ("optimizer_path", "optimizer_sha256"),
            ("logit_reference_path", "logit_reference_sha256"),
            ("dev_rows_path", "dev_rows_sha256"),
            ("dev_summary_path", "dev_summary_sha256"),
        ):
            _artifact(Path(candidate[field]), candidate[sha_field], run)
        config = qualify.regular_file(
            expected.parent / "adapters/adapter_config.json")
        require(qualify.sha256(config) == candidate["adapter_config_sha256"],
                "Compact-v2 adapter config changed")
    for future in range(len(records) + 1, EPOCHS + 1):
        require(not (run / f"epoch{future:02d}").exists(),
                "Partial compact-v2 epoch needs review before resume")
    return records


def verify_pilot(path: Path, audit: dict, protocol_sha: str,
                 *, require_restore: bool = False) -> dict:
    file = qualify.regular_file(qualify.within_local(path))
    require(file.name == "PILOT.json"
            and file.parent.parent == PILOTS.resolve(strict=True),
            "Compact-v2 pilot receipt must be one private attempt")
    value = qualify.json_file(file)
    require(value.get("schema") == PILOT_SCHEMA
            and value.get("status") == "passed"
            and value.get("optimizer_updates") == 1
            and value.get("row_id") == audit["max_row_id"]
            and value.get("protocol_sha256") == protocol_sha
            and value.get("source_manifest_sha256") ==
                audit["source_manifest_sha256"]
            and value.get("dataset_manifest_sha256") ==
                audit["dataset_manifest_sha256"]
            and value.get("initial_adapter_sha256") ==
                INITIAL_ADAPTER_SHA256
            and value.get("all_40_layers_changed") is True
            and value.get("initial_tensor_values_exact") is True
            and value.get("reload", {}).get("adapter_tensor_max_abs") == 0
            and value.get("reload", {}).get(
                "fixed_token_logit_max_abs", float("inf")) <= 1e-3,
            "Compact-v2 longest-row warm-start pilot differs")
    if require_restore:
        restore = qualify.regular_file(file.parent / "PILOT_RESTORE_VERIFIED.json")
        proof = qualify.json_file(restore)
        require(proof.get("schema") ==
                    "research5.qwen4-game-operations-compact-v2-pilot-restore.v1"
                and proof.get("status") == "verified"
                and proof.get("pilot_sha256") == qualify.sha256(file)
                and proof.get("pilot_candidate_sha256") ==
                    value["pilot_candidate_sha256"]
                and proof.get("adapter_values_exact") is True
                and proof.get("adam_state_exact") is True
                and proof.get("adam_step") == 1
                and proof.get("fixed_token_logit_max_abs", float("inf")) <= 1e-3,
                "Compact-v2 two-process pilot restoration is missing")
    return value


def verify_monitor_summary(path: Path, *, epoch: int | None,
                           candidate_sha: str | None,
                           run_manifest_sha: str | None) -> dict:
    """Require an independently replay-audited three-case monitor closeout."""
    expected = (MONITOR_ROOT / "base/SUMMARY.json" if epoch is None else
                MONITOR_ROOT / f"epoch{epoch:02d}/SUMMARY.json")
    file = qualify.regular_file(qualify.within_local(path))
    require(file == expected.resolve(strict=True),
            "Previous monitor summary path differs")
    result = qualify.json_file(file)
    seeds = [2026121901, 2026121902, 2026121903]
    arm = "qwen4_base" if epoch is None else f"qwen4_r5_epoch{epoch:02d}"
    profile_sha = qualify.sha256(tracked(EVAL_PROTOCOL_REL))
    require(result.get("schema") ==
                "research5.qwen4-game-ops-compact-v2-epoch-game-summary.v1"
            and result.get("profile_id") == "game_ops_compact_v2_epoch_game"
            and result.get("profile_sha256") == profile_sha
            and result.get("phase") == "monitor"
            and result.get("arm") == arm
            and result.get("seeds") == seeds
            and result.get("planned_cases") == 3
            and result.get("attempted_cases") == 3
            and result.get("candidate_sha256") == candidate_sha
            and result.get("run_manifest_sha256") == run_manifest_sha
            and type(result.get("audited_complete")) is int
            and type(result.get("incomplete_unknown")) is int
            and result["audited_complete"] + result["incomplete_unknown"] == 3
            and type(result.get("survived_48h")) is int
            and 0 <= result["survived_48h"] <= result["audited_complete"],
            "Previous monitor cohort identity or denominator differs")
    paths = result.get("case_audit_path_by_seed")
    hashes = result.get("case_audit_sha256")
    require(isinstance(paths, dict) and isinstance(hashes, dict)
            and set(paths) == set(hashes) == set(map(str, seeds)),
            "Previous monitor lacks three replay-audit files")
    for seed in map(str, seeds):
        audit = qualify.regular_file(qualify.within_local(Path(paths[seed])))
        require(audit.is_relative_to(file.parent)
                and qualify.sha256(audit) == hashes[seed],
                f"Previous monitor audit changed for seed {seed}")
    return {"summary_sha256": qualify.sha256(file),
            "profile_sha256": profile_sha,
            "case_audit_sha256": hashes}


def _score_dev(model, rows: list[dict], access) -> tuple[list[dict], dict]:
    scored = original_train.score_dev(model, rows, access)
    require(len(scored) == len(rows), "Compact-v2 DEV score count differs")
    groups: dict[str, dict] = {}
    for row, score in zip(rows, scored):
        label = ("original" if row["schema"] == qualify.ROW_SCHEMA else
                 "compact_v1" if row["schema"] == v1.ROW_SCHEMA else
                 "compact_v2")
        bucket = groups.setdefault(label, {"rows": 0, "action_tokens": 0,
                                           "action_nll_sum": 0.0})
        bucket["rows"] += 1
        bucket["action_tokens"] += score["action_tokens"]
        bucket["action_nll_sum"] += score["action_nll_sum"]
    require(set(groups) == {"original", "compact_v1", "compact_v2"},
            "Compact-v2 DEV source group missing")
    return scored, {"role": "secondary_teacher_forced_diagnostic_only",
                    "by_source": {label: {"rows": value["rows"],
                        "action_token_nll": value["action_nll_sum"] /
                        value["action_tokens"]}
                        for label, value in groups.items()}}


def _save_epoch(model, optimizer, run: Path, epoch: int,
                config: dict, dev_rows: list[dict], dev_scores: list[dict],
                dev_summary: dict, audit: dict, manifest_sha: str) -> dict:
    import mlx.core as mx
    from mlx.utils import tree_flatten
    folder = run / f"epoch{epoch:02d}"
    folder.mkdir(exist_ok=False)
    tensor, adapter_config = v1.save_adapter(model, folder / "adapters",
        config, "Research5 compact-v2 staged continuation epoch")
    reference = folder / "LOGIT_REFERENCE.safetensors"
    mx.save_safetensors(str(reference),
        {"final_logits": v1.fixed_logits(model, dev_rows[0]["input_ids"])})
    optimizer_path = folder / "optimizer.safetensors"
    mx.eval(optimizer.state)
    mx.save_safetensors(str(optimizer_path),
                        tree_flatten(optimizer.state, destination={}))
    dev_path = folder / "DEV_ROWS.jsonl"
    with dev_path.open("xb") as output:
        for row in dev_scores:
            output.write(canonical(row))
    summary_path = folder / "DEV_SUMMARY.json"
    qualify.write_once(summary_path, dev_summary)
    candidate = {"schema": CANDIDATE_SCHEMA, "status": "complete",
                 "candidate_role": "epoch_monitor",
                 "epoch": epoch,
                 "optimizer_updates": epoch * audit["updates_per_epoch"],
                 "updates_per_epoch": audit["updates_per_epoch"],
                 "optimizer_initialization":
                    "reset_at_continuation_start_not_restored_from_v1",
                 "rank": RANK, "target_preset": "shared_block",
                 "run_manifest_sha256": manifest_sha,
                 "protocol_sha256": audit["protocol_sha256"],
                 "source_manifest_sha256": audit["source_manifest_sha256"],
                 "dataset_manifest_sha256": audit["dataset_manifest_sha256"],
                 "old_v1_dataset_manifest_sha256":
                    audit["old_v1_dataset_manifest_sha256"],
                 "original_dataset_manifest_sha256":
                    audit["original_dataset_manifest_sha256"],
                 "model_identity_sha256": BASE_IDENTITY_SHA256,
                 "target_mapping_sha256": TARGET_MAPPING_SHA256,
                 "initial_adapter_sha256": INITIAL_ADAPTER_SHA256,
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
                 "development_rows": dev_scores,
                 "development_summary": dev_summary}
    qualify.write_once(folder / "CANDIDATE.json", candidate)
    return candidate


def _runtime_model(args, plan: dict, protocol_sha: str,
                   initial_dir: Path, train_rows: list[dict],
                   dev_rows: list[dict], audit: dict,
                   *, role: str):
    """Load the pinned base and attach the same all-40 shared adapter map."""
    import mlx_lm
    identity, model_dir, patch = identity_gate(args, plan, protocol_sha)
    runtime = v1.prepare_runtime(patch)
    model, tokenizer = mlx_lm.load(str(model_dir), lazy=False)
    global _MODEL_ACTIVE
    _MODEL_ACTIVE = True
    for row in train_rows + dev_rows:
        qualify.validate_runtime_tokenizer(tokenizer, row)
        action = tokenizer.decode(row["input_ids"][row["action_start_token"]:
                                                 row["eos_position"]],
                                  skip_special_tokens=False)
        require(action == row["messages"][-1]["content"]
                and json.loads(action) == row["target_action"],
                f"Compact-v2 action token span differs: {row['id']}")
    layers, targets, config, static = v1.setup_adapter(model, model_dir)
    require(targets["mapping_sha256"] == TARGET_MAPPING_SHA256,
            "Compact-v2 all-40 target mapping differs")
    return model, tokenizer, layers, targets, config, static, runtime


def _cleanup_model() -> None:
    global _MODEL_ACTIVE
    import mlx.core as mx
    gc.collect()
    mx.clear_cache()
    _MODEL_ACTIVE = False


def fresh_reload_adapter(model_dir: Path, adapter_dir: Path, tensor: Path,
                         reference: Path, probe_ids: list[int]) -> dict:
    """Zero-update fresh-model tensor/logit parity with cleanup on failure."""
    global _MODEL_ACTIVE
    import mlx.core as mx
    import mlx_lm
    from mlx.utils import tree_flatten
    model = tokenizer = saved = loaded = expected = actual = None
    try:
        model, tokenizer = mlx_lm.load(str(model_dir),
            adapter_path=str(adapter_dir), lazy=False)
        _MODEL_ACTIVE = True
        saved = mx.load(str(tensor))
        loaded = {name: value for name, value in tree_flatten(model.parameters())
                  if name.endswith((".lora_a", ".lora_b"))}
        require(set(saved) == set(loaded)
                and all(saved[name].shape == loaded[name].shape for name in saved),
                "Fresh compact-v2 adapter tensor inventory differs")
        maximum = 0.0
        for name in saved:
            difference = float(mx.max(mx.abs(
                saved[name].astype(mx.float32) -
                loaded[name].astype(mx.float32))).item())
            maximum = max(maximum, difference)
        require(maximum == 0, "Fresh compact-v2 adapter tensors differ")
        model.eval()
        expected = mx.load(str(reference))["final_logits"]
        actual = v1.fixed_logits(model, probe_ids)
        require(expected.shape == actual.shape,
                "Fresh compact-v2 fixed-token logit shape differs")
        logit_diff = float(mx.max(mx.abs(
            expected.astype(mx.float32) -
            actual.astype(mx.float32))).item())
        require(math.isfinite(logit_diff) and logit_diff <= 1e-3,
                "Fresh compact-v2 fixed-token logits differ")
        return {"adapter_tensor_max_abs": maximum,
                "fixed_token_logit_max_abs": logit_diff,
                "optimizer_updates_after_reload": 0}
    finally:
        model = tokenizer = saved = loaded = expected = actual = None
        _cleanup_model()


def pilot(args, plan: dict, protocol_sha: str,
          train_rows: list[dict], dev_rows: list[dict], audit: dict) -> dict:
    global _MODEL_ACTIVE
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    directory, _ = initial_adapter(args)
    output = _directory(args.output_dir, PILOTS, create=True)
    row = next(item for item in train_rows if item["id"] == audit["max_row_id"])
    with model_owner("compact_v2_pilot", protocol_sha) as owner:
        before = preflight()
        require_lease_horizon(args, protocol_sha, 6000)
        model_access(owner, args, protocol_sha)
        model = tokenizer = optimizer = restore = layers = None
        value_grad = loss = grads = before_weights = after = None
        try:
            model, tokenizer, layers, targets, config, static, runtime = \
                _runtime_model(args, plan, protocol_sha, directory,
                               train_rows, dev_rows, audit, role="pilot")
            initial = _load_initial_weights(model, directory,
                args.initial_candidate_path, dev_rows[0]["input_ids"])
            before_weights = {name: value + mx.zeros_like(value) for name, value in
                              tree_flatten(model.trainable_parameters())}
            mx.eval(list(before_weights.values()))
            restore = qualify.enable_gradient_checkpointing(layers,
                                                            ple_patch=True)
            optimizer = optim.Adam(learning_rate=LR)
            value_grad = nn.value_and_grad(model, v1.full_head_loss)
            model.train()
            started = time.perf_counter()
            loss, grads = value_grad(model, row["input_ids"],
                                     row["prompt_tokens"])
            mx.eval(loss, grads)
            require(math.isfinite(float(loss.item())),
                    "Compact-v2 pilot loss is nonfinite")
            model_access(owner, args, protocol_sha)
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state)
            elapsed = time.perf_counter() - started
            require(elapsed <= 5400, "Compact-v2 pilot exceeded 5400-second cap")
            after = dict(tree_flatten(model.trainable_parameters()))
            changed = set()
            for name, value in after.items():
                if not name.endswith(".lora_b"):
                    continue
                if bool(mx.any(value != before_weights[name]).item()):
                    match = qualify.LAYER_RE.search(name)
                    if match:
                        changed.add(int(match.group(1)))
            require(changed == set(range(40)),
                    "Compact-v2 pilot did not update all 40 adapted blocks")
            model.eval()
            tensor, config_path = v1.save_adapter(model, output / "adapters",
                config, "Research5 compact-v2 warm-start one-step pilot only")
            reference = output / "LOGIT_REFERENCE.safetensors"
            mx.save_safetensors(str(reference), {"final_logits":
                v1.fixed_logits(model, dev_rows[0]["input_ids"])})
            optimizer_path = output / "optimizer.safetensors"
            mx.eval(optimizer.state)
            mx.save_safetensors(str(optimizer_path),
                tree_flatten(optimizer.state, destination={}))
            pilot_candidate = {"schema": "research5.qwen4-game-operations-compact-v2-pilot-checkpoint.v1",
                "status": "setup_only_not_study_candidate", "optimizer_updates": 1,
                "adapter_path": str(tensor),
                "adapter_sha256": qualify.sha256(tensor),
                "adapter_config_sha256": qualify.sha256(config_path),
                "optimizer_path": str(optimizer_path),
                "optimizer_sha256": qualify.sha256(optimizer_path),
                "logit_reference_path": str(reference),
                "logit_reference_sha256": qualify.sha256(reference)}
            qualify.write_once(output / "PILOT_CANDIDATE.json", pilot_candidate)
            receipt = {"schema": PILOT_SCHEMA,
                       "status": "update_complete_pending_reload",
                       "protocol_sha256": protocol_sha,
                       "source_manifest_sha256": audit["source_manifest_sha256"],
                       "dataset_manifest_sha256": audit["dataset_manifest_sha256"],
                       "initial_adapter_sha256": INITIAL_ADAPTER_SHA256,
                       "initial_tensor_values_exact":
                           initial["tensor_values_exact"],
                       "optimizer_initialization": "reset_adam_step_zero",
                       "optimizer_updates": 1,
                       "pilot_candidate_sha256": qualify.sha256(
                           output / "PILOT_CANDIDATE.json"),
                       "row_id": row["id"],
                       "row_full_tokens": len(row["input_ids"]),
                       "one_step_loss": float(loss.item()),
                       "one_step_wall_seconds": elapsed,
                       "all_40_layers_changed": True,
                       "target_mapping_sha256": targets["mapping_sha256"],
                       "static_memory_estimate": static,
                       "mlx_memory_after_step": qualify.mlx_memory(mx),
                       "system_memory_telemetry_only": v1.system_telemetry(),
                       "runtime": runtime, "preflight": before}
        finally:
            if restore is not None:
                restore()
            restore = model = tokenizer = optimizer = layers = None
            value_grad = loss = grads = before_weights = after = None
            _cleanup_model()
        model_access(owner, args, protocol_sha)
        parity = fresh_reload_adapter(qualify.within_local(args.model_dir),
            output / "adapters", tensor, reference, dev_rows[0]["input_ids"])
        receipt.update(status="passed", reload=parity,
                       finished_utc=qualify.utc())
        qualify.write_once(output / "PILOT.json", receipt)
        return receipt


def pilot_restore(args, plan: dict, protocol_sha: str,
                  train_rows: list[dict], dev_rows: list[dict],
                  audit: dict) -> dict:
    global _MODEL_ACTIVE
    import mlx.optimizers as optim
    initial_adapter(args)
    pilot_receipt = qualify.regular_file(qualify.within_local(args.pilot_receipt))
    pilot_value = verify_pilot(pilot_receipt, audit, protocol_sha)
    output = pilot_receipt.parent
    target = output / "PILOT_RESTORE_VERIFIED.json"
    require(not target.exists(), "Pilot restoration already has a receipt")
    pilot_candidate_path = qualify.regular_file(output / "PILOT_CANDIDATE.json")
    require(qualify.sha256(pilot_candidate_path) ==
            pilot_value["pilot_candidate_sha256"],
            "Pilot checkpoint changed before separate-process restoration")
    with model_owner("compact_v2_pilot_restore", protocol_sha) as owner:
        before = preflight()
        require_lease_horizon(args, protocol_sha, 6000)
        model_access(owner, args, protocol_sha)
        model = tokenizer = optimizer = layers = None
        try:
            model, tokenizer, layers, targets, config, static, runtime = \
                _runtime_model(args, plan, protocol_sha,
                    qualify.within_local(args.initial_adapter_dir),
                    train_rows, dev_rows, audit, role="pilot_restore")
            optimizer = optim.Adam(learning_rate=LR)
            restored = original_train.restore_epoch(model, optimizer,
                qualify.json_file(pilot_candidate_path), dev_rows[0])
            require(restored["adam_step"] == 1
                    and restored["adapter_values_exact"] is True
                    and restored["adam_state_exact"] is True
                    and restored["fixed_token_logit_max_abs"] <= 1e-3,
                    "Separate-process pilot adapter/Adam/logits differ")
            receipt = {"schema":
                "research5.qwen4-game-operations-compact-v2-pilot-restore.v1",
                "status": "verified", "optimizer_updates": 0,
                "protocol_sha256": protocol_sha,
                "pilot_sha256": qualify.sha256(pilot_receipt),
                "pilot_candidate_sha256": qualify.sha256(pilot_candidate_path),
                **restored, "runtime": runtime, "preflight": before,
                "finished_utc": qualify.utc()}
            qualify.write_once(target, receipt)
            return receipt
        finally:
            model = tokenizer = optimizer = layers = None
            _cleanup_model()


def train_epoch(args, plan: dict, protocol_sha: str,
                train_rows: list[dict], dev_rows: list[dict],
                audit: dict) -> dict:
    global _MODEL_ACTIVE
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    directory, _ = initial_adapter(args)
    verify_pilot(args.pilot_receipt, audit, protocol_sha,
                 require_restore=True)
    epoch = args.epoch
    require(type(epoch) is int and 1 <= epoch <= EPOCHS,
            "Compact-v2 train-epoch requires epoch 1..5")
    run = _directory(args.output_dir, RUNS, create=(epoch == 1))
    attempt = run / f"attempt_epoch{epoch:02d}"
    require(not attempt.exists(),
            "Compact-v2 epoch already has an attempt; manual review required")
    attempt.mkdir(exist_ok=False)
    with model_owner("compact_v2_train_epoch", protocol_sha) as owner:
        before = preflight()
        require_lease_horizon(args, protocol_sha, WALL_SECONDS + 900)
        model_access(owner, args, protocol_sha)
        identity, model_dir, patch = identity_gate(args, plan, protocol_sha)
        manifest = run_manifest(args, audit, protocol_sha, directory)
        manifest_path = run / "RUN_MANIFEST.json"
        if epoch == 1:
            qualify.write_once(manifest_path, manifest)
            qualify.write_once(run / "DATASET_AUDIT.json", audit)
        else:
            require(qualify.json_file(qualify.regular_file(manifest_path)) ==
                    manifest and qualify.json_file(run / "DATASET_AUDIT.json") ==
                    audit, "Compact-v2 resumed run source/data changed")
        manifest_sha = qualify.sha256(manifest_path)
        checkpoints = checkpoint_records(run, manifest_sha, audit)
        require(len(checkpoints) == epoch - 1,
                "Compact-v2 must train only the next consecutive epoch")
        if epoch > 1:
            prior = run / f"epoch{epoch-1:02d}/EPOCH_RELOAD_VERIFIED.json"
            prior_record = qualify.json_file(qualify.regular_file(prior))
            prior_candidate = qualify.json_file(Path(
                checkpoints[-1]["candidate_path"]))
            require(prior_record.get("schema") == RELOAD_SCHEMA
                    and prior_record.get("status") == "verified"
                    and prior_record.get("epoch") == epoch - 1
                    and prior_record.get("optimizer_updates") == 0
                    and prior_record.get("candidate_optimizer_updates") ==
                        (epoch-1) * audit["updates_per_epoch"]
                    and prior_record.get("candidate_sha256") ==
                        checkpoints[-1]["candidate_sha256"]
                    and prior_record.get("adapter_sha256") ==
                        prior_candidate["adapter_sha256"]
                    and prior_record.get("run_manifest_sha256") == manifest_sha
                    and prior_record.get("protocol_sha256") == protocol_sha
                    and prior_record.get("adapter_tensor_max_abs") == 0
                    and prior_record.get("fixed_token_logit_max_abs",
                        float("inf")) <= 1e-3,
                    "Previous epoch lacks exact zero-update reload proof")
            require(args.previous_monitor_receipt is not None,
                    "Next epoch requires prior three-case Game monitor")
            monitor = verify_monitor_summary(args.previous_monitor_receipt,
                epoch=epoch-1,
                candidate_sha=checkpoints[-1]["candidate_sha256"],
                run_manifest_sha=manifest_sha)
            require(args.monitor_base_receipt is not None,
                    "Each resumed epoch requires the three-case base monitor anchor")
            base_monitor = verify_monitor_summary(args.monitor_base_receipt,
                epoch=None, candidate_sha=None, run_manifest_sha=None)
        else:
            require(args.previous_monitor_receipt is None
                    and args.monitor_base_receipt is None,
                    "Epoch 1 cannot consume monitor outcomes")
            monitor = base_monitor = None
        qualify.write_once(attempt / "ATTEMPT.json", {
            "schema": "research5.qwen4-game-operations-compact-v2-attempt.v1",
            "status": "started", "epoch": epoch,
            "run_manifest_sha256": manifest_sha,
            "lease_sha256": qualify.sha256(args.lease_file),
            "previous_monitor_summary_sha256":
                monitor["summary_sha256"] if monitor else None,
            "monitor_base_summary_sha256":
                base_monitor["summary_sha256"] if base_monitor else None,
            "parent_pid": os.getpid(), "started_utc": qualify.utc(),
            "memory_telemetry_only": before["memory_telemetry_only"]})
        model = tokenizer = optimizer = restore = layers = None
        value_grad = loss = grads = None
        try:
            model, tokenizer, layers, targets, config, static, runtime = \
                _runtime_model(args, plan, protocol_sha, directory,
                               train_rows, dev_rows, audit, role="train_epoch")
            restore = qualify.enable_gradient_checkpointing(layers,
                                                            ple_patch=True)
            optimizer = optim.Adam(learning_rate=LR)
            if epoch == 1:
                initial = _load_initial_weights(model, directory,
                    args.initial_candidate_path, dev_rows[0]["input_ids"])
                restored = {"initial_adapter": initial,
                            "optimizer_initialization": "reset_adam_step_zero",
                            "prior_adam_state_loaded": False}
            else:
                previous = qualify.json_file(Path(
                    checkpoints[-1]["candidate_path"]))
                restored = original_train.restore_epoch(model, optimizer,
                    previous, dev_rows[0])
                require(restored["adam_step"] ==
                        (epoch - 1) * audit["updates_per_epoch"],
                        "Restored Adam step differs from preceding epoch")
            qualify.write_once(attempt / "RESTORE_VERIFIED.json", restored)
            value_grad = nn.value_and_grad(model, v1.full_head_loss)
            started = time.perf_counter()
            updates = (epoch - 1) * audit["updates_per_epoch"]
            model.train()
            progress = attempt / "UPDATES.jsonl"
            for row in mixed_epoch(train_rows, epoch, audit):
                model_access(owner, args, protocol_sha)
                require(time.perf_counter() - started <= WALL_SECONDS,
                        "Compact-v2 epoch exceeded fixed wall cap")
                loss, grads = value_grad(model, row["input_ids"],
                                         row["prompt_tokens"])
                mx.eval(loss, grads)
                value = float(loss.item())
                require(math.isfinite(value),
                        f"Nonfinite compact-v2 loss at update {updates+1}")
                model_access(owner, args, protocol_sha)
                optimizer.update(model, grads)
                mx.eval(model.parameters(), optimizer.state)
                updates += 1
                record = {"epoch": epoch, "update": updates,
                          "row_id": row["id"], "row_schema": row["schema"],
                          "loss": value, "mlx_memory": qualify.mlx_memory(mx)}
                if updates % 32 == 0:
                    record["system_memory_telemetry_only"] = v1.system_telemetry()
                append_jsonl(progress, record)
                mx.clear_cache()
            require(updates == epoch * audit["updates_per_epoch"],
                    "Compact-v2 epoch update count differs")
            model_access(owner, args, protocol_sha)
            scored, summary = _score_dev(model, dev_rows,
                lambda: model_access(owner, args, protocol_sha))
            model.eval()
            candidate = _save_epoch(model, optimizer, run, epoch, config,
                dev_rows, scored, summary, audit, manifest_sha)
            candidate_path = run / f"epoch{epoch:02d}/CANDIDATE.json"
            append_jsonl(run / "CHECKPOINTS.jsonl", {
                "epoch": epoch, "optimizer_updates": updates,
                "candidate_path": str(candidate_path),
                "candidate_sha256": qualify.sha256(candidate_path)})
            if epoch == EPOCHS:
                complete = checkpoint_records(run, manifest_sha, audit)
                require(len(complete) == EPOCHS,
                        "Compact-v2 five-epoch checkpoint ledger incomplete")
                qualify.write_once(run / "TRAJECTORY_COMPLETE.json", {
                    "schema":
                        "research5.qwen4-game-operations-compact-v2-trajectory.v1",
                    "status": "five_epoch_checkpoints_complete",
                    "optimizer_updates": updates,
                    "updates_per_epoch": audit["updates_per_epoch"],
                    "run_manifest_sha256": manifest_sha,
                    "checkpoint_ledger_sha256": qualify.sha256(
                        run / "CHECKPOINTS.jsonl"),
                    "candidate_sha256_by_epoch": {
                        str(item["epoch"]): item["candidate_sha256"]
                        for item in complete},
                    "game_monitor_results_not_included": True,
                    "finished_utc": qualify.utc()})
            result = {"schema": "research5.qwen4-game-operations-compact-v2-stage.v1",
                      "status": "epoch_complete_pending_reload_and_game",
                      "epoch": epoch, "optimizer_updates": updates,
                      "updates_per_epoch": audit["updates_per_epoch"],
                      "run_manifest_sha256": manifest_sha,
                      "candidate_sha256": qualify.sha256(candidate_path),
                      "adapter_sha256": candidate["adapter_sha256"],
                      "attempt_wall_seconds": time.perf_counter() - started,
                      "memory_telemetry_only": v1.system_telemetry(),
                      "runtime": runtime, "finished_utc": qualify.utc()}
            qualify.write_once(attempt / "ATTEMPT_RESULT.json", result)
            return result
        except Exception as exc:
            qualify.write_once(attempt / "ATTEMPT_FAILED.json", {
                "status": "failed", "epoch": epoch,
                "error_type": type(exc).__name__,
                "traceback": traceback.format_exc(limit=16),
                "finished_utc": qualify.utc()})
            raise
        finally:
            if restore is not None:
                restore()
            restore = model = tokenizer = optimizer = layers = None
            value_grad = loss = grads = None
            _cleanup_model()


def verify_epoch(args, plan: dict, protocol_sha: str,
                 train_rows: list[dict], dev_rows: list[dict],
                 audit: dict) -> dict:
    directory, _ = initial_adapter(args)
    verify_pilot(args.pilot_receipt, audit, protocol_sha,
                 require_restore=True)
    epoch = args.epoch
    run = _directory(args.output_dir, RUNS, create=False)
    manifest_path = qualify.regular_file(run / "RUN_MANIFEST.json")
    expected = run_manifest(args, audit, protocol_sha, directory)
    require(qualify.json_file(manifest_path) == expected,
            "Compact-v2 verification source changed")
    records = checkpoint_records(run, qualify.sha256(manifest_path), audit)
    require(type(epoch) is int and 1 <= epoch <= len(records),
            "Compact-v2 verification needs one completed epoch")
    folder = run / f"epoch{epoch:02d}"
    target = folder / "EPOCH_RELOAD_VERIFIED.json"
    require(not target.exists(), "Compact-v2 epoch already verified")
    candidate_path = folder / "CANDIDATE.json"
    candidate = qualify.json_file(candidate_path)
    with model_owner("compact_v2_verify_epoch", protocol_sha) as owner:
        before = preflight()
        require_lease_horizon(args, protocol_sha, 6000)
        model_access(owner, args, protocol_sha)
        _, model_dir, patch = identity_gate(args, plan, protocol_sha)
        runtime = v1.prepare_runtime(patch)
        tensor = qualify.regular_file(Path(candidate["adapter_path"]))
        reference = qualify.regular_file(Path(
            candidate["logit_reference_path"]))
        parity = fresh_reload_adapter(model_dir, tensor.parent, tensor,
                                   reference, dev_rows[0]["input_ids"])
        model_access(owner, args, protocol_sha)
        receipt = {"schema": RELOAD_SCHEMA, "status": "verified",
                   "epoch": epoch,
                   "candidate_optimizer_updates": candidate["optimizer_updates"],
                   "optimizer_updates": 0,
                   "protocol_sha256": protocol_sha,
                   "source_manifest_sha256": audit["source_manifest_sha256"],
                   "dataset_manifest_sha256": audit["dataset_manifest_sha256"],
                   "initial_adapter_sha256": INITIAL_ADAPTER_SHA256,
                   "model_identity_sha256": BASE_IDENTITY_SHA256,
                   "run_manifest_sha256": qualify.sha256(manifest_path),
                   "candidate_sha256": qualify.sha256(candidate_path),
                   "adapter_sha256": qualify.sha256(tensor),
                   "adapter_tensor_max_abs": parity["adapter_tensor_max_abs"],
                   "fixed_token_logit_max_abs":
                       parity["fixed_token_logit_max_abs"],
                   "runtime": runtime, "preflight": before,
                   "finished_utc": qualify.utc()}
        qualify.write_once(target, receipt)
        return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("audit", "issue-lease", "pilot",
                                         "pilot-restore",
                                         "train-epoch", "verify-epoch"))
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--epoch", type=int)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--v2-dataset-dir", type=Path)
    parser.add_argument("--v1-dataset-dir", type=Path)
    parser.add_argument("--original-dataset-dir", type=Path)
    parser.add_argument("--tokenizer-manifest", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--identity-manifest", type=Path)
    parser.add_argument("--patch-file", type=Path)
    parser.add_argument("--ple-probe", type=Path)
    parser.add_argument("--lease-file", type=Path)
    parser.add_argument("--lease-seconds", type=int, default=54000)
    parser.add_argument("--pilot-receipt", type=Path)
    parser.add_argument("--previous-monitor-receipt", type=Path)
    parser.add_argument("--monitor-base-receipt", type=Path)
    parser.add_argument("--initial-adapter-dir", type=Path)
    parser.add_argument("--initial-candidate-path", type=Path)
    parser.add_argument("--initial-run-manifest-path", type=Path)
    parser.add_argument("--initial-result-path", type=Path)
    parser.add_argument("--initial-winner-verified-path", type=Path)
    args = parser.parse_args(argv)
    try:
        plan, protocol_sha = load_protocol(args.protocol_sha256)
        require(args.output_dir is not None,
                "Compact-v2 mode requires a private output directory")
        if args.mode == "issue-lease":
            require(args.model_dir is not None and args.identity_manifest is not None,
                    "Compact-v2 lease needs pinned model and identity")
            result = issue_lease(args, protocol_sha)
        else:
            require(all(getattr(args, name) is not None for name in
                        ("v2_dataset_dir", "v1_dataset_dir",
                         "original_dataset_dir", "tokenizer_manifest")),
                    "Compact-v2 mode needs all three sealed datasets")
            train_rows, dev_rows, audit = load_datasets(plan,
                args.v2_dataset_dir, args.v1_dataset_dir,
                args.original_dataset_dir, args.tokenizer_manifest)
            if args.mode == "audit":
                output = _directory(args.output_dir, AUDITS, create=True)
                receipt = output / "AUDIT.json"
                qualify.write_once(receipt, audit)
                result = {**audit, "receipt_path": str(receipt),
                          "receipt_sha256": qualify.sha256(receipt)}
            else:
                require(all(getattr(args, name) is not None for name in
                            ("model_dir", "identity_manifest", "patch_file",
                             "ple_probe", "lease_file")),
                        "Compact-v2 model mode needs pinned model and stage lease")
                if args.mode == "pilot":
                    require(args.epoch is None, "Pilot has no trajectory epoch")
                    result = pilot(args, plan, protocol_sha,
                                   train_rows, dev_rows, audit)
                elif args.mode == "pilot-restore":
                    require(args.pilot_receipt is not None and args.epoch is None,
                            "Pilot restore needs one passed pilot receipt")
                    result = pilot_restore(args, plan, protocol_sha,
                                           train_rows, dev_rows, audit)
                elif args.mode == "train-epoch":
                    require(args.pilot_receipt is not None,
                            "Training needs a passed longest-row pilot")
                    result = train_epoch(args, plan, protocol_sha,
                                         train_rows, dev_rows, audit)
                else:
                    require(args.pilot_receipt is not None,
                            "Verification needs a passed longest-row pilot")
                    result = verify_epoch(args, plan, protocol_sha,
                                          train_rows, dev_rows, audit)
        print(json.dumps({"status": result.get("status"),
                          "schema": result.get("schema"),
                          "epoch": result.get("epoch"),
                          "output_dir": str(args.output_dir)}, sort_keys=True))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__,
                          "error": str(exc)}, sort_keys=True), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
