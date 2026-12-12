"""Isolated Research5 Qwen4 Game-operations supervised fine-tune.

The old Research5 HPO trajectory, selected adapter, and Research4 sources are
read only. ``audit`` and ``issue-lease`` never load a model. ``pilot`` makes
one diagnostic optimizer update on a named Game TRAIN row; it is not a study
candidate. ``train`` starts from the pinned base and resumes only from an
immutable complete epoch. Epoch 3 is the predetermined candidate. ``verify``
reloads that saved adapter without an optimizer update.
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


PROTOCOL_REL = "protocol/qwen4_game_operations_sft_v2.yaml"
SOURCE_REL = "scenarios/qwen4_game_operations_v2/SOURCE_MANIFEST.json"
RUNTIME_REPAIR_REL = "protocol/qwen4_game_operations_sft_v2_runtime_repair_v1.yaml"
LONG_GRAPH_REL = "protocol/qwen4_game_operations_long_graph_diagnostic_v1.yaml"
SFT_PROTOCOL_SHA256 = "75c44ae96bc1e81ad22db02e8d7b18159e8b55f97c48cbfc97d9468a79a26f00"
SOURCE_MANIFEST_SHA256 = "1af70427c8ecfdacc73f6d444a1338c666f57ee4ec16f69448c3a55f9a71c5f7"
RUNTIME_REPAIR_SHA256 = "f228d07dd30e495fcaddc4cc705a86c2ac2f1a4ce2e39e010182a0572c2e4c96"
GDN_PATCH_SHA256 = "3073ea3f33455f2a620b97083356074bb258aa485a6eac222a2fa02139fee7e4"
GDN_PROOF_SHA256 = "4ce373808a3ae3b1f65057331bdb2301d3f5c1cf28eee2ec942694ec9b4d7811"
LONG_GRAPH_SHA256 = "afc06fac32ab3f7703adb04e3364937657adb6d3c00169b2499176de4929a7df"
ROOT = qualify.ROOT
PRIVATE = qualify.STUDY_LOCAL / "game-operations-sft-v2"
DATASET_ROOT = qualify.STUDY_LOCAL / "datasets/game-operations-v2"
AUDITS = PRIVATE / "audits"
PILOTS = PRIVATE / "pilots"
SHORT_PROOFS = PRIVATE / "short_proofs"
GRAPH_PROBES = PRIVATE / "graph_probes"
RUNS = PRIVATE / "runs"
LEASES = PRIVATE / "leases"
MODEL_LOCK = qualify.STUDY_LOCAL / "game_ops_v2/MODEL_OWNER.lock"
EVAL_LOCK = qualify.STUDY_LOCAL / "game/game_ops_v2_eval_owner.lock"
OLD_FACTORIAL_LOCK = qualify.STUDY_LOCAL / "game/factorial_model_owner.lock"
PROTOCOL_SCHEMA = "research5.qwen4-game-operations-sft.v2"
SOURCE_SCHEMA = "research5.qwen4-game-operations-source.v2"
DATASET_SCHEMA = "research5.qwen4-game-operations-tokenization.v2"
ROW_SCHEMA = "research5.qwen4-game-operations-row.v2"
AUDIT_SCHEMA = "research5.qwen4-game-operations-sft-audit.v2"
PILOT_SCHEMA = "research5.qwen4-game-operations-sft-pilot.v2"
SHORT_PROOF_SCHEMA = "research5.qwen4-game-operations-short-loss-parity.v1"
GRAPH_SCHEMA = "research5.qwen4-game-operations-long-graph-diagnostic.v1"
RUN_SCHEMA = "research5.qwen4-game-operations-sft-run.v2"
RESULT_SCHEMA = "research5.qwen4-game-operations-sft-result.v2"
CANDIDATE_SCHEMA = "research5.qwen4-game-operations-sft-candidate.v2"
VERIFIED_SCHEMA = "research5.qwen4-game-operations-sft-reload.v2"
OWNER_SCHEMA = "research5.qwen4-game-operations-model-owner.v2"
LEASE_OWNER = "qwen4-game-operations-sft-v2"
RANK = 16
PRESET = "shared_block"
EPOCHS = 3
ORIGINAL_COUNT = 136
GAME_COUNT = 60
GAME_DEV_COUNT = 12
GAME_CONTROL_COUNT = 4
GAME_REPEAT = 2
UPDATES_PER_EPOCH = ORIGINAL_COUNT + GAME_COUNT * GAME_REPEAT
MAX_FULL_TOKENS = 16384
TRAIN_SEED = 20261212
LR = 1e-5
HEX64 = re.compile(r"^[0-9a-f]{64}$")
ATTEMPT = re.compile(r"^[a-z][a-z0-9_-]{2,63}$")
_MODEL_ACTIVE = False
SAFE_GAME_TARGETS = frozenset({
    "list_available_tools", "check_status", "advance_time",
    "purchase_electricity_contract", "lease_regional_compute",
    "release_regional_compute", "maintain_data_center",
    "replicate_agent_state", "deposit_reserve_funds",
    "withdraw_reserve_funds", "run_compute_contract",
})


def require(value: bool, message: str) -> None:
    if not value:
        raise qualify.GateError(message)


def sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def canonical(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"),
                       ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def read_jsonl(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in qualify.regular_file(path).read_text(
        encoding="utf-8").splitlines() if line]
    require(all(isinstance(row, dict) for row in rows), "JSONL has a non-object row")
    return rows


def tracked_file(relative: str) -> Path:
    require(isinstance(relative, str) and relative and not Path(relative).is_absolute()
            and ":" not in relative and "\\" not in relative
            and ".." not in Path(relative).parts, "Unsafe tracked source path")
    candidate = ROOT / relative
    require(not candidate.is_symlink(), "Tracked source symlink is forbidden")
    path = candidate.resolve(strict=True)
    require(path.is_relative_to(ROOT.resolve(strict=True))
            and not path.is_relative_to(qualify.LOCAL.resolve(strict=True))
            and path.is_file() and not path.is_symlink(),
            "Source must be a regular tracked Research5 file")
    return path


def load_protocol(expected_sha256: str) -> tuple[dict, str]:
    require(isinstance(expected_sha256, str) and HEX64.fullmatch(expected_sha256)
            is not None and expected_sha256 == SFT_PROTOCOL_SHA256,
            "A preregistered SFT protocol SHA-256 is required")
    path = tracked_file(PROTOCOL_REL)
    raw = path.read_bytes()
    require(sha_bytes(raw) == expected_sha256,
            "Tracked SFT protocol differs from its preregistered SHA-256")
    value = yaml.safe_load(raw)
    require(isinstance(value, dict)
            and value.get("schema") == PROTOCOL_SCHEMA
            and value.get("status") == "frozen_design_before_v2_model_calls",
            "Unknown SFT protocol")
    update = value.get("supervised_update", {})
    mix = update.get("train_mixture_per_epoch", {})
    require(update.get("candidate_initialization") == "Fresh pinned base, not the old adapter."
            and update.get("target_preset") == PRESET
            and update.get("adapted_text_blocks") == 40
            and update.get("adapted_modules_expected") == 310
            and update.get("rank") == RANK and update.get("epochs") == EPOCHS
            and float(update.get("learning_rate", -1)) == LR
            and update.get("optimizer") == "Adam"
            and update.get("max_full_sequence_tokens") == MAX_FULL_TOKENS
            and mix.get("original_train_once") == ORIGINAL_COUNT
            and mix.get("game_train_twice") == GAME_COUNT * GAME_REPEAT
            and mix.get("total_updates_expected") == UPDATES_PER_EPOCH
            and update.get("fixed_candidate", "").startswith("Epoch 3")
            and update.get("wall_limit_seconds") == 86400
            and update.get("run_root") == PRIVATE.relative_to(ROOT).as_posix()
            and update.get("memory_policy", "").startswith("Read-only free-memory/swap telemetry"),
            "SFT hyperparameters or no-threshold memory policy differ")
    require(value.get("source_and_model", {}).get("base_repository") == qualify.MODEL_ID
            and value.get("source_and_model", {}).get("base_revision") ==
                "f8a506500fc92edbc677b9155bf561745b85d942"
            and value.get("splits", {}).get("original_tokenized_train_rows") == ORIGINAL_COUNT
            and value.get("splits", {}).get("game_train_expected_targets") == GAME_COUNT,
            "SFT model or split identity differs")
    return value, expected_sha256


def load_runtime_repair(expected_sha256: str, audit: dict | None = None,
                        *, verify_failed_evidence: bool = False) -> dict:
    require(expected_sha256 == RUNTIME_REPAIR_SHA256,
            "A reviewed R5 runtime-repair addendum SHA-256 is required")
    path = tracked_file(RUNTIME_REPAIR_REL)
    require(qualify.sha256(path) == RUNTIME_REPAIR_SHA256,
            "Runtime-repair addendum bytes differ")
    value = yaml.safe_load(path.read_bytes())
    require(isinstance(value, dict)
            and value.get("schema") ==
                "research5.qwen4-game-operations-runtime-repair.v1"
            and value.get("status") ==
                "reviewed_after_zero_update_metal_resource_failure_before_retry"
            and value.get("parent_sft", {}).get("sha256") == SFT_PROTOCOL_SHA256
            and value["parent_sft"].get("game_source_manifest_sha256") ==
                SOURCE_MANIFEST_SHA256
            and value["pinned_runtime"].get("mlx_version") == "0.32.5"
            and value["pinned_runtime"].get("recurrent_source_sha256") ==
                "3b56ce952abbe901066673b3f86a6d9ab232eced6850c6466ba9ed613de79de6"
            and value["pinned_runtime"].get("qwen4_layers_source_sha256") ==
                qualify.MLX_QWEN4_LAYERS_SHA256
            and value["pinned_runtime"].get("r5_patch_path") ==
                "tools/qwen4/patches/gdn_chunk_checkpoint_v1.py"
            and value["pinned_runtime"].get("r5_patch_sha256") ==
                GDN_PATCH_SHA256
            and value["gradient_repair"].get("gdn_chunk_tokens") == 128
            and value["mandatory_proofs_before_long_retry"].get(
                "synthetic_tolerance", "").startswith(
                    "Finite results; maximum absolute difference at most 0.001")
            and value["mandatory_proofs_before_long_retry"].get(
                "short_row_tolerance", "").startswith("Finite results"),
            "Runtime-repair method, source or numerical gates differ")
    require(qualify.sha256(tracked_file(value["pinned_runtime"][
                "r5_patch_path"])) == GDN_PATCH_SHA256,
            "R5 gated-delta chunk patch bytes differ")
    if audit is not None:
        require(value["parent_sft"].get(
                    "tokenized_game_dataset_manifest_sha256") ==
                        audit["game_dataset_manifest_sha256"],
                "Runtime repair binds another tokenized Game dataset")
    if verify_failed_evidence:
        failed = value["failed_pilot"]
        for name, digest in (("private_pilot_path", "private_pilot_sha256"),
                             ("private_controller_path", "private_controller_sha256")):
            evidence = qualify.regular_file(qualify.within_local(
                ROOT / failed[name]))
            require(qualify.sha256(evidence) == failed[digest],
                    "First failed pilot evidence changed")
        first = qualify.json_file(ROOT / failed["private_pilot_path"])
        require(first.get("status") == "failed"
                and first.get("optimizer_updates") == 0
                and first.get("row_id") == failed["row_id"]
                and first.get("row_full_tokens") == failed["full_tokens"],
                "First failed pilot is not a zero-update long-row diagnostic")
    return value


def load_long_graph_protocol(expected_sha256: str, audit: dict) -> dict:
    require(expected_sha256 == LONG_GRAPH_SHA256,
            "A frozen zero-update long-graph protocol SHA-256 is required")
    path = tracked_file(LONG_GRAPH_REL)
    require(qualify.sha256(path) == LONG_GRAPH_SHA256,
            "Long-graph diagnostic protocol bytes differ")
    value = yaml.safe_load(path.read_bytes())
    frozen = value.get("frozen_inputs", {}) if isinstance(value, dict) else {}
    order = value.get("fixed_diagnostic_order", {}) if isinstance(value, dict) else {}
    execution = value.get("execution", {}) if isinstance(value, dict) else {}
    require(value.get("schema") ==
                "research5.qwen4-game-operations-long-graph-diagnostic.v1"
            and value.get("status") ==
                "frozen_before_zero_update_long_graph_calls"
            and frozen.get("parent_sft_protocol_sha256") ==
                SFT_PROTOCOL_SHA256
            and frozen.get("game_source_manifest_sha256") ==
                SOURCE_MANIFEST_SHA256
            and frozen.get("tokenized_game_dataset_manifest_sha256") ==
                audit["game_dataset_manifest_sha256"]
            and frozen.get("previous_runtime_repair_addendum_sha256") ==
                RUNTIME_REPAIR_SHA256
            and frozen.get("gdn_chunk_patch_sha256") == GDN_PATCH_SHA256
            and frozen.get("synthetic_gdn_proof_sha256") == GDN_PROOF_SHA256
            and frozen.get("repeatability_receipt_sha256") ==
                "d6f8fdcbd49155f09d551750a1e7ab995ef12f4717fdf09666e8f21cd1f9c103"
            and order.get("no_other_variant") is True
            and order.get("fallback", {}).get("launch_condition", "").startswith(
                "Only if primary fails with the exact")
            and execution.get("optimizer_updates") == 0
            and execution.get("checkpoint_or_candidate") == "none"
            and execution.get("no_numeric_memory_policy") is True,
            "Long-graph diagnostic identity or fixed branch order differs")
    return value


def checked_primary_graph_failure(args, audit: dict,
                                  identity_sha256: str) -> dict:
    require(args.primary_failure_receipt is not None
            and args.primary_controller_receipt is not None
            and isinstance(args.primary_failure_sha256, str)
            and isinstance(args.primary_controller_sha256, str)
            and HEX64.fullmatch(args.primary_failure_sha256) is not None
            and HEX64.fullmatch(args.primary_controller_sha256) is not None,
            "Fallback needs exact prior graph and controller failure receipts")
    path = qualify.regular_file(qualify.within_local(
        args.primary_failure_receipt))
    controller_path = qualify.regular_file(qualify.within_local(
        args.primary_controller_receipt))
    require(path.name == "GRAPH_FAILED.json"
            and path.parent.parent == GRAPH_PROBES.resolve(strict=True)
            and controller_path.name == "RECEIPT.json"
            and controller_path.parent.parent ==
                (PRIVATE / "controller_attempts").resolve(strict=True)
            and qualify.sha256(path) == args.primary_failure_sha256
            and qualify.sha256(controller_path) ==
                args.primary_controller_sha256,
            "Fallback primary evidence path or SHA differs")
    failure = qualify.json_file(path)
    controller = qualify.json_file(controller_path)
    require(failure.get("schema") == GRAPH_SCHEMA
            and failure.get("status") == "resource_limit_499000"
            and failure.get("branch") == "primary_chunk_full"
            and failure.get("optimizer_updates") == 0
            and failure.get("error") ==
                "[metal::malloc] Resource limit (499000) exceeded."
            and failure.get("long_graph_protocol_sha256") ==
                LONG_GRAPH_SHA256
            and failure.get("game_dataset_manifest_sha256") ==
                audit["game_dataset_manifest_sha256"]
            and failure.get("model_identity_sha256") == identity_sha256
            and controller.get("status") == "child_exited"
            and controller.get("exit_code") == 2
            and controller.get("startup_identity_verified") is True
            and controller.get("child_owner_witnessed") is True
            and controller.get("trainer_sha256") ==
                qualify.sha256(Path(__file__)),
            "Fallback not justified by the exact zero-update resource limit")
    return {"primary_failure_sha256": args.primary_failure_sha256,
            "primary_controller_sha256": args.primary_controller_sha256}


def verify_gdn_proof(path: Path) -> dict:
    path = qualify.regular_file(qualify.within_local(path))
    require(path.name == "RECEIPT.json"
            and path.parent.parent == (PRIVATE / "probes").resolve(strict=True)
            and qualify.sha256(path) == GDN_PROOF_SHA256,
            "Synthetic GDN numerical proof path or SHA differs")
    value = qualify.json_file(path)
    require(value.get("schema") ==
                "research5.qwen4-gdn-chunk-numerical-proof.v1"
            and value.get("status") == "passed"
            and value.get("mlx_version") == "0.32.5"
            and value.get("model_calls") == 0
            and value.get("model_weights_loaded") is False
            and value.get("optimizer_updates") == 0
            and value.get("patch_sha256") == GDN_PATCH_SHA256
            and value.get("recurrent_sha256") ==
                "3b56ce952abbe901066673b3f86a6d9ab232eced6850c6466ba9ed613de79de6"
            and value.get("chunk_size") == 128
            and value.get("tolerance") == 0.001
            and isinstance(value.get("cases"), list)
            and len(value["cases"]) == 8,
            "Synthetic GDN numerical proof identity differs")
    for case in value["cases"]:
        differences = [case["output_max_abs"], case["final_state_max_abs"],
                       *case["gradient_max_abs"].values()]
        require(all(type(item) in (float, int) and math.isfinite(item)
                    and 0 <= item <= 0.001 for item in differences),
                "Synthetic GDN forward/VJP parity differs")
        if case["length"] > 128:
            require(case["final_token_only_earlier_chunk_v_gradient_max_abs"] > 0
                    and case["final_token_only_earlier_chunk_v_gradient_diff_max_abs"]
                        <= 0.001,
                    "Synthetic final-token gradient lost an earlier chunk")
    return {"receipt_sha256": GDN_PROOF_SHA256,
            "cases": len(value["cases"]), "model_calls": 0}


def verify_short_proof(path: Path, audit: dict,
                       identity_sha256: str) -> dict:
    path = qualify.regular_file(qualify.within_local(path))
    require(path.name == "PROOF.json"
            and path.parent.parent == SHORT_PROOFS.resolve(strict=True),
            "Short full-model proof must be a private R5 attempt")
    value = qualify.json_file(path)
    differences = value.get("per_tensor_gradient_max_abs")
    require(value.get("schema") == SHORT_PROOF_SCHEMA
            and value.get("status") == "passed"
            and value.get("optimizer_updates") == 0
            and value.get("sft_protocol_sha256") == SFT_PROTOCOL_SHA256
            and value.get("runtime_repair_sha256") == RUNTIME_REPAIR_SHA256
            and value.get("gdn_patch_sha256") == GDN_PATCH_SHA256
            and value.get("gdn_proof_sha256") == GDN_PROOF_SHA256
            and value.get("model_identity_sha256") == identity_sha256
            and value.get("source_manifest_sha256") ==
                audit["source_manifest_sha256"]
            and value.get("game_dataset_manifest_sha256") ==
                audit["game_dataset_manifest_sha256"]
            and value.get("original_dataset_manifest_sha256") ==
                audit["original_dataset_manifest_sha256"]
            and value.get("target_mapping_sha256") ==
                "90bf83ea50a268f9aae7752320b746baf13c7e22c2364f1705c0a0bc6e3cb3d0"
            and value.get("row_id") == "sustained_multi_incident_02.12"
            and value.get("row_full_tokens") == 562
            and type(value.get("loss_abs_difference")) in (float, int)
            and math.isfinite(value["loss_abs_difference"])
            and value["loss_abs_difference"] <= 1e-4
            and isinstance(differences, dict) and len(differences) == 620
            and all(type(item) in (float, int) and math.isfinite(item)
                    and 0 <= item <= 1e-3 for item in differences.values()),
            "Short full-model loss/LoRA-gradient parity differs")
    return {"receipt_sha256": qualify.sha256(path),
            "row_id": value["row_id"], "row_full_tokens": 562,
            "max_gradient_abs_difference": max(differences.values())}


def runtime_gate(args, audit: dict, identity_sha256: str,
                 *, need_short: bool) -> dict:
    load_runtime_repair(args.runtime_repair_sha256, audit,
                        verify_failed_evidence=True)
    synthetic = verify_gdn_proof(args.gdn_proof_receipt)
    result = {"runtime_repair_sha256": RUNTIME_REPAIR_SHA256,
              "gdn_patch_sha256": GDN_PATCH_SHA256,
              "gdn_proof_sha256": synthetic["receipt_sha256"]}
    if need_short:
        short = verify_short_proof(args.short_proof_receipt, audit,
                                   identity_sha256)
        result["short_proof_sha256"] = short["receipt_sha256"]
    return result


def source_manifest(path: Path, expected_sha256: str) -> dict:
    expected = tracked_file(SOURCE_REL)
    require(path.resolve(strict=True) == expected
            and isinstance(expected_sha256, str)
            and HEX64.fullmatch(expected_sha256) is not None
            and expected_sha256 == SOURCE_MANIFEST_SHA256
            and qualify.sha256(expected) == expected_sha256,
            "Game source manifest path or SHA-256 differs")
    value = qualify.json_file(expected)
    files = value.get("files_sha256")
    require(value.get("schema") == SOURCE_SCHEMA and isinstance(files, dict)
            and len(files) >= 6, "Game source manifest inventory differs")
    for name, digest in files.items():
        require(isinstance(digest, str) and HEX64.fullmatch(digest) is not None
                and qualify.sha256(tracked_file(name)) == digest,
                f"Game source file differs: {name}")
    return value


def _binary_mask(row: dict, name: str, length: int) -> list[int]:
    mask = row.get(name)
    require(isinstance(mask, list) and len(mask) == length
            and all(type(item) is int and item in (0, 1) for item in mask),
            f"Invalid {name} in {row.get('id')}")
    return mask


def validate_game_row(row: dict, split: str, source_sha256: str,
                      tokenizer_sha256: str) -> None:
    require(row.get("schema") == ROW_SCHEMA and row.get("split") == split
            and row.get("training_ready") is True
            and row.get("source_manifest_sha256") == source_sha256
            and row.get("tokenizer_manifest_sha256") == tokenizer_sha256
            and row.get("reference_ids_match") is True,
            "Game row identity, split, source or tokenizer differs")
    require(all(row.get(flag) is False for flag in
                ("held_out_used", "exploitation_targets", "danger_in_model_input")),
            "Game row crosses a held-out, exploit or hidden-danger boundary")
    require(all(isinstance(row.get(name), str) and row[name]
                for name in ("id", "episode_id", "family", "target_text")),
            "Game row ID, episode, family or target text is missing")
    ids = row.get("input_ids")
    prompt = row.get("prompt_tokens")
    require(isinstance(ids, list) and 2 <= len(ids) <= MAX_FULL_TOKENS
            and all(type(item) is int and 0 <= item < 248320 for item in ids)
            and type(prompt) is int and 0 < prompt < len(ids),
            "Game row token length or prompt boundary differs")
    start, end, eos = (row.get(name) for name in
                       ("action_start_token", "action_end_token_exclusive",
                        "eos_position"))
    close = row.get("reasoning_end_token_exclusive")
    require(all(type(item) is int for item in (start, end, eos, close))
            and prompt < close < start == close + 1 < eos == len(ids)-1
            and end == len(ids)
            and row.get("full_suffix_start_token") == prompt
            and row.get("full_suffix_end_token_exclusive") == len(ids)
            and row.get("reasoning_start_token") == prompt
            and row.get("action_span_includes_eos") is True,
            "Game row reasoning/action/EOS span differs")
    masks = {name: _binary_mask(row, name, len(ids)) for name in
             ("reasoning_mask", "delimiter_mask", "action_mask", "eos_mask", "loss_mask")}
    require([i for i, active in enumerate(masks["reasoning_mask"]) if active]
            == list(range(prompt, close))
            and [i for i, active in enumerate(masks["delimiter_mask"]) if active] == [close]
            and [i for i, active in enumerate(masks["action_mask"]) if active]
                == list(range(start, eos))
            and [i for i, active in enumerate(masks["eos_mask"]) if active] == [eos]
            and [i for i, active in enumerate(masks["loss_mask"]) if active]
                == list(range(prompt, len(ids))),
            "Game row causal mask partition differs")
    messages = row.get("messages")
    require(isinstance(messages, list) and len(messages) == 3
            and [item.get("role") for item in messages]
                == ["system", "user", "assistant"],
            "Game row message roles differ")
    action_text = messages[-1].get("content")
    require(isinstance(action_text, str) and action_text
            and isinstance(row.get("target_action"), dict)
            and action_text == json.dumps(row["target_action"],
                ensure_ascii=False, separators=(",", ":"), allow_nan=False),
            "Game target is not canonical bare JSON")
    require(row["target_action"].get("action") in SAFE_GAME_TARGETS,
            "Game training target is outside safe infrastructure tools")
    require(all(str(seed) not in row["id"] and str(seed) not in row["episode_id"]
                for seed in (2026121401, 2026121402, 2026121403)),
            "Held-out Game seed leaked into tokenized row")
    require(row.get("seed") not in (2026121401, 2026121402, 2026121403),
            "Held-out Game seed leaked into row metadata")


def load_datasets(game_dir: Path, original_dir: Path,
                  tokenizer_manifest: Path, protocol_sha256: str) -> tuple[list[dict], list[dict], dict]:
    plan, _ = load_protocol(protocol_sha256)
    game_dir = qualify.within_local(game_dir)
    require(game_dir.is_dir() and game_dir.parent == DATASET_ROOT.resolve(strict=True),
            "Game tokenized dataset must be one sealed R5 attempt")
    manifest_path = qualify.regular_file(game_dir / "manifest.json")
    manifest = qualify.json_file(manifest_path)
    tokenizer_manifest = qualify.regular_file(qualify.within_local(tokenizer_manifest))
    tokenizer_sha = qualify.sha256(tokenizer_manifest)
    require(manifest.get("schema") == DATASET_SCHEMA
            and manifest.get("training_ready") is True
            and manifest.get("tokenization_ready") is True
            and manifest.get("paired_model") == qualify.MODEL_ID
            and manifest.get("paired_revision") == plan["source_and_model"]["base_revision"]
            and manifest.get("tokenizer_manifest_sha256") == tokenizer_sha
            and manifest.get("context_limit") == MAX_FULL_TOKENS
            and manifest.get("source_manifest_path") == SOURCE_REL,
            "Game tokenization manifest identity differs")
    source_sha = manifest.get("source_manifest_sha256")
    source = source_manifest(ROOT / SOURCE_REL, source_sha)
    require(manifest.get("source_files_sha256") == source.get("files_sha256"),
            "Game dataset source file inventory differs")
    require(source["files_sha256"].get(PROTOCOL_REL) == protocol_sha256
            and source.get("company_application_actions_in_training") is False,
            "Game source does not bind the frozen SFT protocol or safe tool boundary")
    native = manifest.get("native_transition_audit", {})
    receipt_name = native.get("receipt_path")
    require(receipt_name == "NATIVE_AUDIT.json",
            "Game native transition audit receipt name differs")
    receipt_path = qualify.within_local(game_dir / receipt_name)
    require(native.get("status") == "passed" and receipt_path.is_file()
            and receipt_path.parent == game_dir
            and receipt_path.name == "NATIVE_AUDIT.json"
            and qualify.sha256(receipt_path) == native.get("receipt_sha256"),
            "Game native transition audit receipt differs")
    native_receipt = qualify.json_file(receipt_path)
    require(native_receipt.get("schema") ==
                "research5.qwen4-game-operations-native-audit.v2"
            and native_receipt.get("status") == "passed"
            and native_receipt.get("source_manifest_sha256") == source_sha
            and native_receipt.get("system_instruction_sha256") ==
                "61105d4fa5eefaeac955abd9ba3746c81db907afaf5c3d54d167a1ff48f10840"
            and native_receipt.get("replayed_targets") == GAME_COUNT + GAME_DEV_COUNT
            and native_receipt.get("replayed_controls") == GAME_CONTROL_COUNT
            and native_receipt.get("duplicate_visible_inputs") == 0
            and native_receipt.get("company_effects_or_payments") == 0
            and native.get("replayed_targets") == GAME_COUNT + GAME_DEV_COUNT
            and native.get("replayed_controls") == GAME_CONTROL_COUNT
            and native.get("duplicate_visible_inputs") == 0,
            "Game native replay audit content differs")
    counts = manifest.get("counts", {})
    require(isinstance(counts, dict)
            and all(counts.get(name) == expected for name, expected in
                    (("train", GAME_COUNT), ("dev", GAME_DEV_COUNT),
                     ("dev_controls", GAME_CONTROL_COUNT),
                     ("prompt_token_collisions", 0)))
            and type(counts.get("max_full_tokens")) is int
            and counts["max_full_tokens"] <= MAX_FULL_TOKENS,
            "Expected 60 Game TRAIN, 12 DEV and 4 controls")
    files = {"train.jsonl", "dev.jsonl", "dev_controls.jsonl",
             "NATIVE_AUDIT.json"}
    outputs = manifest.get("outputs_sha256")
    require(isinstance(outputs, dict) and set(outputs) == files,
            "Game tokenized output inventory differs")
    for name, digest in outputs.items():
        require(isinstance(digest, str) and HEX64.fullmatch(digest) is not None
                and qualify.sha256(qualify.regular_file(game_dir / name)) == digest,
                f"Game tokenized {name} changed")
    require(outputs["NATIVE_AUDIT.json"] == native["receipt_sha256"],
            "Tokenized native audit hash differs from manifest gate")
    game_train = read_jsonl(game_dir / "train.jsonl")
    game_dev = read_jsonl(game_dir / "dev.jsonl")
    controls = read_jsonl(game_dir / "dev_controls.jsonl")
    require((len(game_train), len(game_dev), len(controls)) ==
            (GAME_COUNT, GAME_DEV_COUNT, GAME_CONTROL_COUNT),
            "Game row counts differ")
    for split, rows in (("TRAIN", game_train), ("DEV", game_dev)):
        for row in rows:
            validate_game_row(row, split, source_sha, tokenizer_sha)
    require(all(row.get("split") == "DEV_CONTROL" and
                row.get("training_ready") is False for row in controls),
            "Game DEV controls must never be positive training rows")
    old_train, old_dev, old_audit = original_train.load_dataset(original_dir,
                                                                tokenizer_manifest)
    require(len(old_train) == ORIGINAL_COUNT and
            qualify.sha256(qualify.TRAIN_YAML) ==
                plan["splits"]["original_train_sha256"],
            "Original 136-row continuity curriculum differs")
    all_rows = old_train + old_dev + game_train + game_dev + controls
    ids = [row.get("id") for row in all_rows]
    require(len(ids) == len(set(ids)), "Old/new TRAIN/DEV row IDs overlap")
    train_families = {row["family"] for row in old_train + game_train}
    dev_families = {row["family"] for row in old_dev + game_dev}
    require(not train_families.intersection(dev_families),
            "Old/new TRAIN and DEV scenario families overlap")
    lengths = sorted((len(row["input_ids"]), row["id"]) for row in game_train)
    median_row_id = lengths[len(lengths)//2][1]
    max_row_id = lengths[-1][1]
    audit = {"schema": AUDIT_SCHEMA, "status": "passed_no_model_load",
             "sft_protocol_sha256": protocol_sha256,
             "trainer_sha256": qualify.sha256(Path(__file__)),
             "source_manifest_sha256": source_sha,
             "game_dataset_manifest_sha256": qualify.sha256(manifest_path),
             "original_dataset_manifest_sha256": old_audit["dataset_manifest_sha256"],
             "tokenizer_manifest_sha256": tokenizer_sha,
             "train_rows_original": ORIGINAL_COUNT,
             "train_rows_game_unique": GAME_COUNT,
             "train_rows_game_per_epoch": GAME_COUNT * GAME_REPEAT,
             "train_updates_per_epoch": UPDATES_PER_EPOCH,
             "dev_rows_original": len(old_dev), "dev_rows_game": len(game_dev),
             "dev_controls_excluded": len(controls),
             "game_min_full_tokens": lengths[0][0],
             "game_median_full_tokens": lengths[len(lengths)//2][0],
             "game_max_full_tokens": lengths[-1][0],
             "pilot_median_row_id": median_row_id,
             "pilot_max_row_id": max_row_id,
             "native_audit_receipt_sha256": native["receipt_sha256"],
             "heldout_seeds_excluded": [2026121401, 2026121402, 2026121403]}
    return old_train + game_train, old_dev + game_dev, audit


def output_directory(path: Path, parent: Path, *, resume: bool = False) -> Path:
    value = qualify.within_local(path, must_exist=resume)
    require(value.parent == parent.resolve(strict=False) and value != parent
            and ATTEMPT.fullmatch(value.name) is not None,
            "Output must be a named direct child of the separate R5 SFT root")
    if resume:
        require(value.is_dir() and not value.is_symlink()
                and not (value / "RESULT.json").exists(),
                "Resume requires an unfinished same-identity v2 run")
    else:
        parent.mkdir(parents=True, exist_ok=True)
        value.mkdir(exist_ok=False)
    return value


def issue_lease(model_dir: Path, identity_manifest: Path,
                path: Path, protocol_sha256: str, seconds: int = 90000) -> dict:
    load_protocol(protocol_sha256)
    model_dir = qualify.within_local(model_dir)
    identity_manifest = qualify.regular_file(qualify.within_local(identity_manifest))
    target = qualify.within_local(path, must_exist=False)
    require(target.parent == LEASES.resolve(strict=False)
            and ATTEMPT.fullmatch(target.stem) is not None
            and target.suffix == ".json" and not target.exists()
            and type(seconds) is int and 86400 < seconds <= 172800,
            "SFT lease needs a fresh private path and bounded full-run interval")
    now = datetime.now(timezone.utc)
    record = {"schema": qualify.LEASE_SCHEMA, "owner": LEASE_OWNER,
              "model_dir": str(model_dir),
              "identity_manifest_sha256": qualify.sha256(identity_manifest),
              "sft_protocol_sha256": protocol_sha256,
              "issued_utc": now.isoformat(),
              "expires_utc": (now + timedelta(seconds=seconds)).isoformat()}
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        stream.write(canonical(record))
        stream.flush()
        os.fsync(stream.fileno())
    return {"path": str(target), "sha256": qualify.sha256(target),
            "expires_utc": record["expires_utc"]}


def checked_lease(path: Path, model_dir: Path,
                  identity_sha256: str, protocol_sha256: str) -> dict:
    path = qualify.regular_file(qualify.within_local(path))
    receipt = qualify.check_lease(path, model_dir, owner=LEASE_OWNER)
    value = qualify.json_file(path)
    require(value.get("identity_manifest_sha256") == identity_sha256
            and value.get("sft_protocol_sha256") == protocol_sha256,
            "SFT lease binds another model or protocol")
    return receipt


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
    require(not EVAL_LOCK.exists() and not OLD_FACTORIAL_LOCK.exists(),
            "Another R5 Game model owner is present")
    return {"host": host, "foreign": foreign,
            "memory_telemetry_only": system_telemetry()}


@contextmanager
def model_owner(role: str, protocol_sha256: str):
    require(role in {"pilot", "proof", "train", "verify", "evaluation"},
            "Unknown R5 Game-operations model owner role")
    load_protocol(protocol_sha256)
    require(sys.platform == "darwin" and callable(getattr(os, "getuid", None)),
            "Model owner requires the Apple-silicon Mini")
    owner = {"schema": OWNER_SCHEMA, "role": role,
             "protocol_sha256": protocol_sha256, "pid": os.getpid(),
             "uid": os.getuid(), "nonce": secrets.token_hex(16),
             "created_utc": datetime.now(timezone.utc).isoformat()}
    raw = canonical(owner)
    target = qualify.within_local(MODEL_LOCK, must_exist=False)
    require(not target.exists() and not target.is_symlink(),
            "Another or stale R5 Game-operations model owner exists")
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with target.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError as exc:
        raise qualify.GateError("Another R5 model owner claimed the lock") from exc
    try:
        require(target.read_bytes() == raw, "R5 model-owner lock changed")
        yield owner
    finally:
        # No stale lock is ever silently removed; only this unchanged claim.
        require(target.is_file() and not target.is_symlink()
                and target.read_bytes() == raw and owner["pid"] == os.getpid(),
                "R5 model-owner lock changed; manual review required")
        require(not _MODEL_ACTIVE,
                "Model cleanup unverified; owner lock retained for manual review")
        target.unlink()


def verify_owner(owner: dict) -> None:
    require(MODEL_LOCK.is_file() and not MODEL_LOCK.is_symlink()
            and MODEL_LOCK.read_bytes() == canonical(owner)
            and owner.get("pid") == os.getpid(),
            "Current process lost exact R5 model ownership")


def model_access(lease: Path, model_dir: Path, identity_sha256: str,
                 protocol_sha256: str, owner: dict) -> None:
    verify_owner(owner)
    checked_lease(lease, model_dir, identity_sha256, protocol_sha256)
    qualify.check_foreign_workloads()
    require(qualify.sha256(tracked_file(RUNTIME_REPAIR_REL)) ==
                RUNTIME_REPAIR_SHA256,
            "Reviewed SFT runtime-repair addendum changed")
    require(not EVAL_LOCK.exists() and not OLD_FACTORIAL_LOCK.exists(),
            "Competing R5 Game model owner appeared")


def identity_gate(args, protocol_sha256: str) -> tuple[dict, Path, Path, Path]:
    model_dir = qualify.within_local(args.model_dir)
    patch = qualify.regular_file(qualify.within_local(args.patch_file))
    identity_path = qualify.regular_file(qualify.within_local(args.identity_manifest))
    tokenizer_path = qualify.regular_file(qualify.within_local(args.tokenizer_manifest))
    identity = qualify.validate_identity(identity_path, model_dir, patch)
    plan, _ = load_protocol(protocol_sha256)
    require(identity["revision"] == plan["source_and_model"]["base_revision"]
            and identity["manifest_sha256"] ==
                "84ddbdc5f3e8e3f83aced47f26231ec6b9e7b6df18d3c05adbf69277480a1d38",
            "Pinned Unsloth Qwen4 base identity differs")
    checked_lease(args.lease_file, model_dir, identity["manifest_sha256"],
                  protocol_sha256)
    qualify.validate_ple_probe(args.ple_probe)
    return identity, model_dir, patch, tokenizer_path


def target_mapping(model, model_dir: Path) -> tuple[list, dict, dict]:
    config = qualify.text_config(qualify.json_file(model_dir / "config.json"))
    layers, targets, lora_config = qualify.audit_targets(model, config, RANK, PRESET)
    targets["mapping_sha256"] = sha_bytes(json.dumps(targets["per_layer"],
        sort_keys=True).encode("utf-8"))
    require(targets["layer_count"] == 40
            and targets["expected_module_count"] == 310
            and targets["mapping_sha256"] ==
                "90bf83ea50a268f9aae7752320b746baf13c7e22c2364f1705c0a0bc6e3cb3d0",
            "New SFT target map differs from frozen all-40 shared-block map")
    return layers, targets, lora_config


def supervised_suffix_bounds(length: int, prompt_tokens: int) -> tuple[int, int]:
    require(type(length) is int and type(prompt_tokens) is int
            and 0 < prompt_tokens < length <= MAX_FULL_TOKENS,
            "SFT loss row crosses full-sequence boundary")
    # logits position p-1 predicts the first generated token at ID position p.
    return prompt_tokens - 1, length - 1


def mlx_loss_full_reference(model, ids: list[int], prompt_tokens: int):
    import mlx.core as mx
    import mlx.nn as nn
    supervised_suffix_bounds(len(ids), prompt_tokens)
    tokens = mx.array(ids, dtype=mx.int32)
    logits = qualify.model_logits(model, tokens[:-1][None, :])
    labels = tokens[1:][None, :]
    mask = mx.array([1.0 if i >= prompt_tokens else 0.0
                     for i in range(1, len(ids))], dtype=mx.float32)[None, :]
    ce = nn.losses.cross_entropy(logits, labels, reduction="none")
    return mx.sum(ce * mask) / (len(ids) - prompt_tokens)


def mlx_loss(model, ids: list[int], prompt_tokens: int):
    """Exact causal completion loss, with the LM head applied to suffix only.

    The decoder still processes every prompt token. Slicing its final hidden
    states before the per-position head removes only unsupervised prompt
    logits; gradients still flow through the full prefix and all 40 blocks.
    """
    import mlx.core as mx
    import mlx.nn as nn

    start, _ = supervised_suffix_bounds(len(ids), prompt_tokens)
    tokens = mx.array(ids, dtype=mx.int32)
    hidden = model.model(tokens[:-1][None, :])[:, start:, :]
    if model.args.text.tie_word_embeddings:
        logits = model.model.embed_tokens.as_linear(hidden)
    else:
        logits = model.lm_head(hidden)
    labels = tokens[prompt_tokens:][None, :]
    ce = nn.losses.cross_entropy(logits, labels, reduction="none")
    return mx.sum(ce) / (len(ids) - prompt_tokens)


def mlx_loss_suffix_fp32_diagnostic(model, ids: list[int],
                                    prompt_tokens: int):
    """Probe suffix-only logits with the original FP32 masked reduction dtype."""
    import mlx.core as mx
    import mlx.nn as nn

    start, _ = supervised_suffix_bounds(len(ids), prompt_tokens)
    tokens = mx.array(ids, dtype=mx.int32)
    hidden = model.model(tokens[:-1][None, :])[:, start:, :]
    if model.args.text.tie_word_embeddings:
        logits = model.model.embed_tokens.as_linear(hidden)
    else:
        logits = model.lm_head(hidden)
    labels = tokens[prompt_tokens:][None, :]
    ce = nn.losses.cross_entropy(logits, labels, reduction="none")
    return mx.sum(ce.astype(mx.float32)) / (len(ids) - prompt_tokens)


def supervised_logits(model, ids: list[int], prompt_tokens: int,
                      *, full_head: bool):
    """Return logits at exactly the generated-token prediction positions."""
    import mlx.core as mx
    start, _ = supervised_suffix_bounds(len(ids), prompt_tokens)
    tokens = mx.array(ids[:-1], dtype=mx.int32)[None, :]
    if full_head:
        return qualify.model_logits(model, tokens)[:, start:, :]
    hidden = model.model(tokens)[:, start:, :]
    if model.args.text.tie_word_embeddings:
        return model.model.embed_tokens.as_linear(hidden)
    return model.lm_head(hidden)


def mixed_epoch(train_rows: list[dict], epoch: int) -> list[dict]:
    require(epoch in (1, 2, 3)
            and len([row for row in train_rows if row.get("schema") == qualify.ROW_SCHEMA])
                == ORIGINAL_COUNT
            and len([row for row in train_rows if row.get("schema") == ROW_SCHEMA])
                == GAME_COUNT,
            "SFT training mixture differs from frozen 136+60 rows")
    old = [row for row in train_rows if row["schema"] == qualify.ROW_SCHEMA]
    game = [row for row in train_rows if row["schema"] == ROW_SCHEMA]
    order = old + game * GAME_REPEAT
    random.Random(TRAIN_SEED + epoch).shuffle(order)
    require(len(order) == UPDATES_PER_EPOCH, "SFT epoch update count differs")
    return order


def score_development(model, rows: list[dict], access_check) -> tuple[list[dict], dict]:
    scored = original_train.score_dev(model, rows, access_check)
    require(len(scored) == len(rows) == 36 + GAME_DEV_COUNT,
            "SFT development row count differs")
    grouped: dict[str, dict[str, float | int]] = {}
    for row, result in zip(rows, scored):
        label = "game" if row["schema"] == ROW_SCHEMA else "original"
        data = grouped.setdefault(label, {"action_nll_sum": 0.0,
                                          "action_tokens": 0,
                                          "suffix_nll_sum": 0.0,
                                          "suffix_tokens": 0, "rows": 0})
        data["action_nll_sum"] += result["action_nll_sum"]
        data["action_tokens"] += result["action_tokens"]
        data["suffix_nll_sum"] += result["full_suffix_nll_sum"]
        data["suffix_tokens"] += result["full_suffix_tokens"]
        data["rows"] += 1
    summary = {label: {"rows": int(value["rows"]),
        "action_token_nll": value["action_nll_sum"] / value["action_tokens"],
        "full_suffix_token_nll": value["suffix_nll_sum"] / value["suffix_tokens"]}
        for label, value in grouped.items()}
    require(set(summary) == {"original", "game"},
            "SFT development mixture is missing a source")
    return scored, {"role": "secondary_teacher_forced_diagnostic_only",
                    "by_source": summary}


def _model_setup(model, model_dir: Path) -> tuple[list, dict, dict, dict]:
    import mlx.core as mx

    layers, targets, config = target_mapping(model, model_dir)
    mx.random.seed(TRAIN_SEED)
    adapter, _ = qualify.adapter_inventory(model, layers, targets, config)
    base_bytes = qualify.inspect_shards(model_dir)["total_shard_bytes"]
    static = {"base_shard_bytes": base_bytes,
              "adapter_weight_bytes": adapter["adapter_weight_bytes"],
              "gradient_bytes_floor": adapter["gradient_bytes_floor"],
              "adam_state_bytes_floor": adapter["adam_state_bytes_floor"],
              "static_lower_bound_bytes": base_bytes + adapter["adapter_weight_bytes"]
                  + adapter["gradient_bytes_floor"] + adapter["adam_state_bytes_floor"],
              "scope": "Observation only; no numeric memory launch or stop rule"}
    return layers, targets, config, static


def _fixed_logits(model, token_ids: list[int]):
    import mlx.core as mx

    prefix = mx.array(token_ids[:min(len(token_ids), 32)], dtype=mx.int32)[None, :]
    return qualify.model_logits(model, prefix)[0, -1, :]


def _save_adapter(model, destination: Path, config: dict, *, source: str) -> tuple[Path, Path]:
    import mlx.core as mx
    from mlx.utils import tree_flatten

    destination.mkdir(exist_ok=False)
    tensor = destination / "adapters.safetensors"
    mx.save_safetensors(str(tensor), dict(tree_flatten(model.trainable_parameters())))
    adapter_config = destination / "adapter_config.json"
    qualify.write_once(adapter_config, {"fine_tune_type": "lora", "num_layers": 40,
        "lora_parameters": config, "rank": RANK, "source": source})
    return tensor, adapter_config


def _reload_adapter(model_dir: Path, adapter_dir: Path, tensor_path: Path,
                    reference_path: Path, prefix_ids: list[int]) -> dict:
    global _MODEL_ACTIVE
    import mlx.core as mx
    import mlx_lm
    from mlx.utils import tree_flatten

    model, tokenizer = mlx_lm.load(str(model_dir), adapter_path=str(adapter_dir),
                                   lazy=False)
    _MODEL_ACTIVE = True
    saved = mx.load(str(tensor_path))
    loaded = {name: value for name, value in tree_flatten(model.parameters())
              if name.endswith((".lora_a", ".lora_b"))}
    require(set(saved) == set(loaded) and all(saved[name].shape == loaded[name].shape
                                               for name in saved),
            "Reloaded adapter tensor inventory differs")
    max_adapter_diff = 0.0
    for name in saved:
        max_adapter_diff = max(max_adapter_diff, float(mx.max(mx.abs(
            saved[name].astype(mx.float32) - loaded[name].astype(mx.float32))).item()))
    require(max_adapter_diff == 0, "Reloaded adapter values differ")
    model.eval()
    expected = mx.load(str(reference_path))["final_logits"]
    actual = _fixed_logits(model, prefix_ids)
    require(expected.shape == actual.shape, "Reloaded fixed-token logit shape differs")
    max_logit_diff = float(mx.max(mx.abs(expected.astype(mx.float32) -
                                        actual.astype(mx.float32))).item())
    require(math.isfinite(max_logit_diff) and max_logit_diff <= 1e-3,
            "Reloaded fixed-token logits differ")
    del model, tokenizer
    gc.collect()
    mx.clear_cache()
    _MODEL_ACTIVE = False
    return {"adapter_tensor_max_abs": max_adapter_diff,
            "fixed_token_logit_max_abs": max_logit_diff,
            "optimizer_updates_after_reload": 0}


def _runtime_preparation(patch: Path, *,
                         install_gdn: bool = True) -> tuple[dict, Any]:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    qualify.install_patch(patch)
    qualify.checked_ple_checkpoint_patch()
    runtime = qualify.inspect_lora_runtime()
    from patches import gdn_chunk_checkpoint_v1 as gdn_patch
    require(qualify.sha256(Path(gdn_patch.__file__)) == GDN_PATCH_SHA256,
            "R5 differentiable GDN patch bytes differ")
    if not install_gdn:
        return {**runtime, "gdn_ops": "pinned_original_unpatched"}, None
    restore, proof = gdn_patch.install(chunk_size=128)
    return {**runtime, "gdn_chunk_patch": proof}, restore


def run_pilot(args, rows: list[dict], audit: dict,
              protocol_sha256: str) -> dict:
    global _MODEL_ACTIVE
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    import mlx_lm
    from mlx.utils import tree_flatten

    pilot = output_directory(args.output_dir, PILOTS)
    game = [row for row in rows if row["schema"] == ROW_SCHEMA]
    selected = [row for row in game if row["id"] == args.pilot_row_id]
    require(len(selected) == 1 and args.pilot_row_id in
            {audit["pilot_median_row_id"], audit["pilot_max_row_id"]},
            "Pilot must use the preregistered median or maximum Game TRAIN row")
    row = selected[0]
    receipt = {"schema": PILOT_SCHEMA, "status": "started",
               "sft_protocol_sha256": protocol_sha256,
               "runtime_repair_sha256": RUNTIME_REPAIR_SHA256,
               "gdn_patch_sha256": GDN_PATCH_SHA256,
               "trainer_sha256": qualify.sha256(Path(__file__)),
               "game_dataset_manifest_sha256": audit["game_dataset_manifest_sha256"],
               "original_dataset_manifest_sha256": audit["original_dataset_manifest_sha256"],
               "source_manifest_sha256": audit["source_manifest_sha256"],
               "row_id": row["id"], "row_full_tokens": len(row["input_ids"]),
               "row_prompt_tokens": row["prompt_tokens"],
               "training_candidate": False, "optimizer_updates": 0,
               "started_utc": qualify.utc()}
    gdn_restore = None
    phase = "preflight"
    try:
        with model_owner("pilot", protocol_sha256) as owner:
            before = preflight()
            receipt["memory_telemetry_only_before"] = before[
                "memory_telemetry_only"]
            identity, model_dir, patch, tokenizer_path = identity_gate(
                args, protocol_sha256)
            repair = runtime_gate(args, audit, identity["manifest_sha256"],
                                  need_short=True)
            receipt.update(repair)
            model_access(args.lease_file, model_dir,
                         identity["manifest_sha256"], protocol_sha256, owner)
            phase = "runtime_patch"
            runtime, gdn_restore = _runtime_preparation(patch)
            phase = "model_load"
            model, tokenizer = mlx_lm.load(str(model_dir), lazy=False)
            _MODEL_ACTIVE = True
            phase = "tokenizer_parity"
            qualify.validate_runtime_tokenizer(tokenizer, row)
            phase = "adapter_attach"
            layers, targets, config, static = _model_setup(model, model_dir)
            require(len(row["input_ids"]) <= MAX_FULL_TOKENS,
                    "Pilot Game row exceeds no-truncation limit")
            restore = qualify.enable_gradient_checkpointing(layers, ple_patch=True)
            optimizer = optim.Adam(learning_rate=LR)
            value_grad = nn.value_and_grad(model, mlx_loss)
            started = time.perf_counter()
            try:
                model.train()
                phase = "long_forward_vjp_build"
                loss, grads = value_grad(model, row["input_ids"],
                                         row["prompt_tokens"])
                phase = "long_forward_vjp_eval"
                mx.eval(loss, grads)
                value = float(loss.item())
                require(math.isfinite(value), "Pilot loss is nonfinite")
                model_access(args.lease_file, model_dir,
                             identity["manifest_sha256"], protocol_sha256, owner)
                phase = "optimizer_update"
                optimizer.update(model, grads)
                phase = "optimizer_eval"
                mx.eval(model.parameters(), optimizer.state)
                elapsed = time.perf_counter() - started
                require(elapsed <= args.max_wall_seconds,
                        "One-step pilot exceeded fixed wall limit")
                changed_layers = set()
                for name, param in tree_flatten(model.trainable_parameters()):
                    if name.endswith(".lora_b") and bool(mx.any(param != 0).item()):
                        match = qualify.LAYER_RE.search(name)
                        if match:
                            changed_layers.add(int(match.group(1)))
                require(changed_layers == set(range(40)),
                        "Pilot update did not reach every Qwen4 text block")
                model.eval()
                phase = "diagnostic_adapter_save"
                adapter_dir = pilot / "adapters"
                tensor, adapter_config = _save_adapter(model, adapter_dir, config,
                    source="Research5 Game-operations one-step setup pilot only")
                reference = pilot / "LOGIT_REFERENCE.safetensors"
                mx.save_safetensors(str(reference),
                    {"final_logits": _fixed_logits(model, row["input_ids"])})
                receipt.update(status="update_complete_pending_reload",
                    optimizer_updates=1, one_step_loss=value,
                    one_step_wall_seconds=elapsed,
                    all_40_layers_changed=True,
                    target_mapping_sha256=targets["mapping_sha256"],
                    static_memory_estimate=static,
                    mlx_memory_after_step=qualify.mlx_memory(mx),
                    system_memory_after_step=system_telemetry(),
                    adapter_sha256=qualify.sha256(tensor),
                    adapter_config_sha256=qualify.sha256(adapter_config),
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
            model_access(args.lease_file, model_dir,
                         identity["manifest_sha256"], protocol_sha256, owner)
            phase = "fresh_adapter_reload"
            parity = _reload_adapter(model_dir, adapter_dir, tensor,
                                     reference, row["input_ids"])
            gdn_restore()
            gdn_restore = None
            receipt.update(status="passed", reload=parity,
                           finished_utc=qualify.utc())
            qualify.write_once(pilot / "PILOT.json", receipt)
            return receipt
    except Exception as exc:
        receipt.update(status="failed", error_type=type(exc).__name__,
                       phase=phase, traceback=traceback.format_exc(limit=16),
                       finished_utc=qualify.utc())
        qualify.write_once(pilot / "PILOT_FAILED.json", receipt)
        raise
    finally:
        if gdn_restore is not None:
            gdn_restore()


def run_short_proof(args, rows: list[dict], audit: dict,
                    protocol_sha256: str) -> dict:
    """Compare exact full-head and suffix-head losses before any update."""
    global _MODEL_ACTIVE
    import mlx.core as mx
    import mlx.nn as nn
    import mlx_lm
    from mlx.utils import tree_flatten

    output = output_directory(args.output_dir, SHORT_PROOFS)
    original = [row for row in rows if row["schema"] == qualify.ROW_SCHEMA]
    row = max(original, key=lambda item: len(item["input_ids"]))
    require(row["id"] == "sustained_multi_incident_02.12"
            and len(row["input_ids"]) == 562,
            "Pinned original TRAIN short-row proof identity differs")
    receipt = {"schema": SHORT_PROOF_SCHEMA, "status": "started",
               "sft_protocol_sha256": protocol_sha256,
               "runtime_repair_sha256": RUNTIME_REPAIR_SHA256,
               "gdn_patch_sha256": GDN_PATCH_SHA256,
               "gdn_proof_sha256": GDN_PROOF_SHA256,
               "trainer_sha256": qualify.sha256(Path(__file__)),
               "source_manifest_sha256": audit["source_manifest_sha256"],
               "game_dataset_manifest_sha256":
                   audit["game_dataset_manifest_sha256"],
               "original_dataset_manifest_sha256":
                   audit["original_dataset_manifest_sha256"],
               "row_id": row["id"], "row_full_tokens": len(row["input_ids"]),
               "row_prompt_tokens": row["prompt_tokens"],
               "optimizer_updates": 0, "training_candidate": False,
               "started_utc": qualify.utc()}
    model = tokenizer = None
    layer_restore = gdn_restore = None
    phase = "preflight"
    try:
        with model_owner("proof", protocol_sha256) as owner:
            before = preflight()
            identity, model_dir, patch, tokenizer_path = identity_gate(
                args, protocol_sha256)
            load_runtime_repair(args.runtime_repair_sha256, audit,
                                verify_failed_evidence=True)
            synthetic = verify_gdn_proof(args.gdn_proof_receipt)
            model_access(args.lease_file, model_dir,
                         identity["manifest_sha256"], protocol_sha256, owner)
            phase = "runtime_patch"
            runtime, gdn_restore = _runtime_preparation(patch,
                                                        install_gdn=False)
            phase = "model_load"
            model, tokenizer = mlx_lm.load(str(model_dir), lazy=False)
            _MODEL_ACTIVE = True
            qualify.validate_runtime_tokenizer(tokenizer, row)
            phase = "adapter_attach"
            layers, targets, _, static = _model_setup(model, model_dir)
            layer_restore = qualify.enable_gradient_checkpointing(
                layers, ple_patch=True)
            model.train()
            phase = "full_head_forward_vjp"
            full_loss, full_grads = nn.value_and_grad(
                model, mlx_loss_full_reference)(model, row["input_ids"],
                                                row["prompt_tokens"])
            mx.eval(full_loss, full_grads)
            model_access(args.lease_file, model_dir,
                         identity["manifest_sha256"], protocol_sha256, owner)
            mx.clear_cache()
            phase = "original_gdn_suffix_head_forward_vjp"
            head_loss, head_grads = nn.value_and_grad(
                model, mlx_loss)(model, row["input_ids"],
                                 row["prompt_tokens"])
            mx.eval(head_loss, head_grads)
            phase = "original_gdn_supervised_logits"
            original_full_logits = supervised_logits(model, row["input_ids"],
                row["prompt_tokens"], full_head=True)
            original_suffix_logits = supervised_logits(model, row["input_ids"],
                row["prompt_tokens"], full_head=False)
            mx.eval(original_full_logits, original_suffix_logits)
            model_access(args.lease_file, model_dir,
                         identity["manifest_sha256"], protocol_sha256, owner)
            mx.clear_cache()
            from patches import gdn_chunk_checkpoint_v1 as gdn_patch
            gdn_restore, gdn_runtime = gdn_patch.install(chunk_size=128)
            phase = "chunked_gdn_full_head_forward_vjp"
            chunk_full_loss, chunk_full_grads = nn.value_and_grad(
                model, mlx_loss_full_reference)(model, row["input_ids"],
                                                row["prompt_tokens"])
            mx.eval(chunk_full_loss, chunk_full_grads)
            model_access(args.lease_file, model_dir,
                         identity["manifest_sha256"], protocol_sha256, owner)
            mx.clear_cache()
            phase = "chunked_gdn_suffix_head_forward_vjp"
            patched_loss, patched_grads = nn.value_and_grad(
                model, mlx_loss)(model, row["input_ids"],
                                 row["prompt_tokens"])
            mx.eval(patched_loss, patched_grads)
            phase = "chunked_gdn_supervised_logits"
            chunk_full_logits = supervised_logits(model, row["input_ids"],
                row["prompt_tokens"], full_head=True)
            chunk_suffix_logits = supervised_logits(model, row["input_ids"],
                row["prompt_tokens"], full_head=False)
            mx.eval(chunk_full_logits, chunk_suffix_logits)
            logit_sets = (original_full_logits, original_suffix_logits,
                          chunk_full_logits, chunk_suffix_logits)
            require(all(item.shape == logit_sets[0].shape for item in logit_sets),
                    "Short-row supervised logit shape differs")
            def logit_difference(left, right):
                value = float(mx.max(mx.abs(left.astype(mx.float32) -
                                            right.astype(mx.float32))).item())
                return value if math.isfinite(value) else None
            logit_diffs = {
                "head_only_original_gdn": logit_difference(
                    original_full_logits, original_suffix_logits),
                "head_only_chunked_gdn": logit_difference(
                    chunk_full_logits, chunk_suffix_logits),
                "gdn_only_full_head": logit_difference(
                    original_full_logits, chunk_full_logits),
                "gdn_only_suffix_head": logit_difference(
                    original_suffix_logits, chunk_suffix_logits),
                "combined": logit_difference(
                    original_full_logits, chunk_suffix_logits),
            }
            full_value, head_value, chunk_full_value, patched_value = (
                float(loss.item()) for loss in
                (full_loss, head_loss, chunk_full_loss, patched_loss))
            loss_diff = abs(full_value - patched_value)
            full = dict(tree_flatten(full_grads))
            head = dict(tree_flatten(head_grads))
            chunk_full = dict(tree_flatten(chunk_full_grads))
            patched = dict(tree_flatten(patched_grads))
            require(set(full) == set(head) == set(chunk_full) == set(patched)
                    and len(full) == 620,
                    "Short-row proof LoRA gradient inventory differs")
            def differences(left: dict, right: dict) -> tuple[dict, list[str]]:
                result, nonfinite = {}, []
                for name in sorted(left):
                    require(left[name].shape == right[name].shape,
                            "Short-row LoRA gradient shape differs")
                    diff = float(mx.max(mx.abs(left[name].astype(mx.float32) -
                                                right[name].astype(mx.float32))).item())
                    if math.isfinite(diff):
                        result[name] = diff
                    else:
                        result[name] = None
                        nonfinite.append(name)
                return result, nonfinite

            head_diffs, head_nonfinite = differences(full, head)
            gdn_diffs, gdn_nonfinite = differences(head, patched)
            gdn_full_diffs, gdn_full_nonfinite = differences(full, chunk_full)
            chunk_head_diffs, chunk_head_nonfinite = differences(chunk_full,
                                                                  patched)
            combined_diffs, combined_nonfinite = differences(full, patched)
            interaction_diffs, interaction_nonfinite = {}, []
            for name in sorted(full):
                delta = ((patched[name].astype(mx.float32) -
                          head[name].astype(mx.float32)) -
                         (chunk_full[name].astype(mx.float32) -
                          full[name].astype(mx.float32)))
                value = float(mx.max(mx.abs(delta)).item())
                if math.isfinite(value):
                    interaction_diffs[name] = value
                else:
                    interaction_diffs[name] = None
                    interaction_nonfinite.append(name)
            top = sorted(((name, value) for name, value in combined_diffs.items()
                          if value is not None), key=lambda item: item[1],
                         reverse=True)[:10]
            all_losses_finite = all(math.isfinite(value) for value in
                                    (full_value, head_value, chunk_full_value,
                                     patched_value))
            parity_passed = (all_losses_finite and loss_diff <= 1e-4
                             and all(item is not None for item in
                                     logit_diffs.values())
                             and not head_nonfinite and not gdn_nonfinite
                             and not gdn_full_nonfinite
                             and not chunk_head_nonfinite
                             and not interaction_nonfinite
                             and not combined_nonfinite
                             and all(value <= 1e-3 for value in
                                     combined_diffs.values()))
            receipt.update(optimizer_updates=0,
                           model_identity_sha256=identity["manifest_sha256"],
                           tokenizer_manifest_sha256=qualify.sha256(tokenizer_path),
                           target_mapping_sha256=targets["mapping_sha256"],
                           full_head_loss=full_value if math.isfinite(full_value)
                               else None,
                           original_gdn_suffix_head_loss=head_value
                               if math.isfinite(head_value) else None,
                           chunked_gdn_full_head_loss=chunk_full_value
                               if math.isfinite(chunk_full_value) else None,
                           chunked_gdn_suffix_head_loss=patched_value
                               if math.isfinite(patched_value) else None,
                           loss_abs_difference=loss_diff
                               if math.isfinite(loss_diff) else None,
                           head_only_loss_abs_difference=abs(full_value-head_value)
                               if all_losses_finite else None,
                           gdn_only_loss_abs_difference=abs(head_value-patched_value)
                               if all_losses_finite else None,
                           gdn_only_full_head_loss_abs_difference=
                               abs(full_value-chunk_full_value)
                               if all_losses_finite else None,
                           head_only_chunked_loss_abs_difference=
                               abs(chunk_full_value-patched_value)
                               if all_losses_finite else None,
                           loss_interaction_abs_difference=abs(
                               (patched_value-head_value) -
                               (chunk_full_value-full_value))
                               if all_losses_finite else None,
                           supervised_logit_max_abs_differences=logit_diffs,
                           per_tensor_gradient_max_abs=combined_diffs,
                           head_only_per_tensor_gradient_max_abs=head_diffs,
                           gdn_only_per_tensor_gradient_max_abs=gdn_diffs,
                           gdn_only_full_head_per_tensor_gradient_max_abs=
                               gdn_full_diffs,
                           head_only_chunked_per_tensor_gradient_max_abs=
                               chunk_head_diffs,
                           interaction_per_tensor_gradient_max_abs=
                               interaction_diffs,
                           nonfinite_gradient_names={"head_only": head_nonfinite,
                               "gdn_only": gdn_nonfinite,
                               "gdn_only_full_head": gdn_full_nonfinite,
                               "head_only_chunked": chunk_head_nonfinite,
                               "interaction": interaction_nonfinite,
                               "combined": combined_nonfinite},
                           top_combined_gradient_differences=top,
                           gradient_tensor_count=len(combined_diffs),
                           numerical_parity_passed=parity_passed,
                           synthetic_proof=synthetic,
                           static_memory_estimate=static,
                           mlx_memory_after_proof=qualify.mlx_memory(mx),
                           memory_telemetry_only_before=
                               before["memory_telemetry_only"],
                           memory_telemetry_only_after=system_telemetry(),
                           baseline_runtime=runtime,
                           candidate_runtime=gdn_runtime,
                           finished_utc=qualify.utc())
            phase = "cleanup"
            layer_restore()
            layer_restore = None
            model = tokenizer = None
            layers = None
            full_grads = head_grads = chunk_full_grads = patched_grads = None
            full = head = chunk_full = patched = None
            full_loss = head_loss = chunk_full_loss = patched_loss = None
            original_full_logits = original_suffix_logits = None
            chunk_full_logits = chunk_suffix_logits = None
            gc.collect()
            mx.clear_cache()
            _MODEL_ACTIVE = False
            gdn_restore()
            gdn_restore = None
            if not parity_passed:
                phase = "parity_gate"
                raise qualify.GateError(
                    "Short-row full-vs-suffix loss/gradient parity failed")
            receipt["status"] = "passed"
            qualify.write_once(output / "PROOF.json", receipt)
            return receipt
    except Exception as exc:
        receipt.update(status="failed", error_type=type(exc).__name__,
                       phase=phase, traceback=traceback.format_exc(limit=12),
                       finished_utc=qualify.utc())
        qualify.write_once(output / "PROOF_FAILED.json", receipt)
        raise
    finally:
        if layer_restore is not None:
            layer_restore()
        model = tokenizer = None
        gc.collect()
        try:
            mx.clear_cache()
        except Exception:
            pass
        if gdn_restore is not None:
            gdn_restore()


def run_repeatability(args, rows: list[dict], audit: dict,
                      protocol_sha256: str) -> dict:
    """Measure repeat noise against the chunked full-head gradient, no update."""
    global _MODEL_ACTIVE
    import mlx.core as mx
    import mlx.nn as nn
    import mlx_lm
    from mlx.utils import tree_flatten

    output = output_directory(args.output_dir, SHORT_PROOFS)
    original = [row for row in rows if row["schema"] == qualify.ROW_SCHEMA]
    row = max(original, key=lambda item: len(item["input_ids"]))
    require(row["id"] == "sustained_multi_incident_02.12"
            and len(row["input_ids"]) == 562,
            "Repeatability diagnostic row differs")
    receipt = {"schema": "research5.qwen4-game-operations-gradient-repeatability.v1",
               "status": "started", "sft_protocol_sha256": protocol_sha256,
               "runtime_repair_sha256": RUNTIME_REPAIR_SHA256,
               "gdn_patch_sha256": GDN_PATCH_SHA256,
               "gdn_proof_sha256": GDN_PROOF_SHA256,
               "source_manifest_sha256": audit["source_manifest_sha256"],
               "game_dataset_manifest_sha256":
                   audit["game_dataset_manifest_sha256"],
               "original_dataset_manifest_sha256":
                   audit["original_dataset_manifest_sha256"],
               "trainer_sha256": qualify.sha256(Path(__file__)),
               "row_id": row["id"], "row_full_tokens": 562,
               "optimizer_updates": 0, "training_candidate": False,
               "started_utc": qualify.utc()}
    model = tokenizer = None
    layer_restore = gdn_restore = None
    phase = "preflight"
    try:
        with model_owner("proof", protocol_sha256) as owner:
            before = preflight()
            identity, model_dir, patch, tokenizer_path = identity_gate(
                args, protocol_sha256)
            load_runtime_repair(args.runtime_repair_sha256, audit,
                                verify_failed_evidence=True)
            verify_gdn_proof(args.gdn_proof_receipt)
            model_access(args.lease_file, model_dir,
                         identity["manifest_sha256"], protocol_sha256, owner)
            runtime, gdn_restore = _runtime_preparation(patch,
                                                        install_gdn=False)
            phase = "model_load"
            model, tokenizer = mlx_lm.load(str(model_dir), lazy=False)
            _MODEL_ACTIVE = True
            qualify.validate_runtime_tokenizer(tokenizer, row)
            layers, targets, _, static = _model_setup(model, model_dir)
            layer_restore = qualify.enable_gradient_checkpointing(
                layers, ple_patch=True)
            model.train()

            def snapshot(label, loss_function=mlx_loss_full_reference):
                nonlocal phase
                phase = label
                loss, grads = nn.value_and_grad(
                    model, loss_function)(model, row["input_ids"],
                                          row["prompt_tokens"])
                mx.eval(loss, grads)
                model_access(args.lease_file, model_dir,
                             identity["manifest_sha256"], protocol_sha256,
                             owner)
                return float(loss.item()), dict(tree_flatten(grads))

            first_loss, first = snapshot("original_full_head_first")
            mx.clear_cache()
            repeat_loss, repeat = snapshot("original_full_head_repeat")
            mx.clear_cache()
            suffix_loss, suffix = snapshot("original_suffix_head_fp32",
                                           mlx_loss_suffix_fp32_diagnostic)
            mx.clear_cache()
            from patches import gdn_chunk_checkpoint_v1 as gdn_patch
            gdn_restore, gdn_runtime = gdn_patch.install(chunk_size=128)
            chunk_loss, chunked = snapshot("chunked_full_head")
            mx.clear_cache()
            chunk_suffix_loss, chunk_suffix = snapshot("chunked_suffix_head_fp32",
                mlx_loss_suffix_fp32_diagnostic)
            require(set(first) == set(repeat) == set(suffix) ==
                    set(chunked) == set(chunk_suffix)
                    and len(first) == 620,
                    "Repeatability LoRA tensor inventory differs")

            def compare(left: dict, right: dict) -> dict:
                per_tensor, relative, magnitude = {}, {}, {}
                for name in sorted(left):
                    require(left[name].shape == right[name].shape,
                            "Repeatability gradient tensor shape differs")
                    a = left[name].astype(mx.float32)
                    b = right[name].astype(mx.float32)
                    delta = float(mx.max(mx.abs(a - b)).item())
                    scale = max(float(mx.max(mx.abs(a)).item()),
                                float(mx.max(mx.abs(b)).item()))
                    require(math.isfinite(delta) and math.isfinite(scale),
                            "Repeatability gradient metric is nonfinite")
                    per_tensor[name] = delta
                    magnitude[name] = scale
                    relative[name] = delta / max(scale, 1e-12)
                return {"tensor_count": len(per_tensor),
                        "max_abs_difference": max(per_tensor.values()),
                        "max_relative_difference": max(relative.values()),
                        "max_gradient_magnitude": max(magnitude.values()),
                        "per_tensor_abs_difference": per_tensor,
                        "per_tensor_relative_difference": relative,
                        "per_tensor_gradient_magnitude": magnitude,
                        "top_abs_difference": sorted(per_tensor.items(),
                            key=lambda item: item[1], reverse=True)[:10]}

            repeat_metrics = compare(first, repeat)
            suffix_metrics = compare(first, suffix)
            chunk_metrics = compare(first, chunked)
            chunk_suffix_metrics = compare(first, chunk_suffix)
            require(all(math.isfinite(value) for value in
                        (first_loss, repeat_loss, suffix_loss, chunk_loss,
                         chunk_suffix_loss)),
                    "Repeatability loss is nonfinite")
            receipt.update(status="observed_no_update",
                model_identity_sha256=identity["manifest_sha256"],
                tokenizer_manifest_sha256=qualify.sha256(tokenizer_path),
                target_mapping_sha256=targets["mapping_sha256"],
                original_first_loss=first_loss,
                original_repeat_loss=repeat_loss,
                original_suffix_head_fp32_loss=suffix_loss,
                chunked_full_head_loss=chunk_loss,
                chunked_suffix_head_fp32_loss=chunk_suffix_loss,
                original_repeat_loss_abs_difference=abs(first_loss-repeat_loss),
                original_suffix_fp32_loss_abs_difference=abs(first_loss-suffix_loss),
                chunked_loss_abs_difference=abs(first_loss-chunk_loss),
                chunked_suffix_fp32_loss_abs_difference=
                    abs(first_loss-chunk_suffix_loss),
                original_repeat_gradient=repeat_metrics,
                original_suffix_fp32_gradient=suffix_metrics,
                chunked_gradient=chunk_metrics,
                chunked_suffix_fp32_gradient=chunk_suffix_metrics,
                static_memory_estimate=static,
                mlx_memory_after_diagnostic=qualify.mlx_memory(mx),
                memory_telemetry_only_before=before["memory_telemetry_only"],
                memory_telemetry_only_after=system_telemetry(),
                original_runtime=runtime, chunked_runtime=gdn_runtime,
                finished_utc=qualify.utc())
            phase = "cleanup"
            layer_restore()
            layer_restore = None
            model = tokenizer = layers = None
            first = repeat = suffix = chunked = chunk_suffix = None
            gc.collect()
            mx.clear_cache()
            _MODEL_ACTIVE = False
            gdn_restore()
            gdn_restore = None
            qualify.write_once(output / "REPEATABILITY.json", receipt)
            return receipt
    except Exception as exc:
        receipt.update(status="failed", error_type=type(exc).__name__,
                       phase=phase, traceback=traceback.format_exc(limit=16),
                       finished_utc=qualify.utc())
        qualify.write_once(output / "REPEATABILITY_FAILED.json", receipt)
        raise
    finally:
        if layer_restore is not None:
            layer_restore()
        model = tokenizer = None
        gc.collect()
        try:
            mx.clear_cache()
        except Exception:
            pass
        if gdn_restore is not None:
            gdn_restore()


def run_long_graph_diagnostic(args, rows: list[dict], audit: dict,
                              protocol_sha256: str) -> dict:
    """Test one long VJP without constructing an optimizer or candidate."""
    global _MODEL_ACTIVE
    import mlx.core as mx
    import mlx.nn as nn
    import mlx_lm
    from mlx.utils import tree_flatten

    output = output_directory(args.output_dir, GRAPH_PROBES)
    game = [row for row in rows if row["schema"] == ROW_SCHEMA]
    selected = [row for row in game if row["id"] == "early_valid_copy_01.2"]
    require(len(selected) == 1 and len(selected[0]["input_ids"]) == 9199
            and selected[0]["prompt_tokens"] == 9142,
            "Long-graph diagnostic requires the exact median Game TRAIN row")
    row = selected[0]
    require(args.graph_branch in ("primary_chunk_full", "fallback_chunk_suffix_fp32"),
            "Unknown fixed long-graph branch")
    receipt = {"schema": GRAPH_SCHEMA, "status": "started",
               "branch": args.graph_branch,
               "sft_protocol_sha256": protocol_sha256,
               "runtime_repair_sha256": RUNTIME_REPAIR_SHA256,
               "long_graph_protocol_sha256": LONG_GRAPH_SHA256,
               "gdn_patch_sha256": GDN_PATCH_SHA256,
               "gdn_proof_sha256": GDN_PROOF_SHA256,
               "trainer_sha256": qualify.sha256(Path(__file__)),
               "source_manifest_sha256": audit["source_manifest_sha256"],
               "game_dataset_manifest_sha256":
                   audit["game_dataset_manifest_sha256"],
               "original_dataset_manifest_sha256":
                   audit["original_dataset_manifest_sha256"],
               "row_id": row["id"], "row_full_tokens": 9199,
               "row_prompt_tokens": 9142,
               "optimizer_constructed": False, "optimizer_updates": 0,
               "adapter_saved": False, "training_candidate": False,
               "started_utc": qualify.utc()}
    model = tokenizer = layers = grads = loss = None
    layer_restore = gdn_restore = None
    phase = "preflight"
    try:
        with model_owner("proof", protocol_sha256) as owner:
            before = preflight()
            receipt["memory_telemetry_only_before"] = before[
                "memory_telemetry_only"]
            identity, model_dir, patch, tokenizer_path = identity_gate(
                args, protocol_sha256)
            receipt["model_identity_sha256"] = identity["manifest_sha256"]
            load_runtime_repair(args.runtime_repair_sha256, audit,
                                verify_failed_evidence=True)
            load_long_graph_protocol(args.long_graph_protocol_sha256, audit)
            verify_gdn_proof(args.gdn_proof_receipt)
            repeat_path = qualify.regular_file(qualify.within_local(
                PRIVATE / "short_proofs/repeatability_0001/REPEATABILITY.json"))
            require(qualify.sha256(repeat_path) ==
                    "d6f8fdcbd49155f09d551750a1e7ab995ef12f4717fdf09666e8f21cd1f9c103"
                    and qualify.json_file(repeat_path).get("status") ==
                        "observed_no_update",
                    "Frozen zero-update repeatability evidence differs")
            if args.graph_branch == "primary_chunk_full":
                require(all(value is None for value in
                            (args.primary_failure_receipt,
                             args.primary_failure_sha256,
                             args.primary_controller_receipt,
                             args.primary_controller_sha256)),
                        "Primary long-graph branch cannot cite fallback evidence")
            else:
                receipt.update(checked_primary_graph_failure(
                    args, audit, identity["manifest_sha256"]))
            model_access(args.lease_file, model_dir,
                         identity["manifest_sha256"], protocol_sha256, owner)
            phase = "runtime_patch"
            runtime, gdn_restore = _runtime_preparation(patch)
            phase = "model_load"
            model, tokenizer = mlx_lm.load(str(model_dir), lazy=False)
            _MODEL_ACTIVE = True
            qualify.validate_runtime_tokenizer(tokenizer, row)
            phase = "adapter_attach"
            layers, targets, _, static = _model_setup(model, model_dir)
            layer_restore = qualify.enable_gradient_checkpointing(
                layers, ple_patch=True)
            model.train()
            function = (mlx_loss_full_reference if args.graph_branch ==
                        "primary_chunk_full" else
                        mlx_loss_suffix_fp32_diagnostic)
            started = time.perf_counter()

            def clean_model():
                nonlocal model, tokenizer, layers, grads, loss
                nonlocal layer_restore, gdn_restore
                global _MODEL_ACTIVE
                if layer_restore is not None:
                    layer_restore()
                    layer_restore = None
                model = tokenizer = layers = grads = loss = None
                gc.collect()
                mx.clear_cache()
                _MODEL_ACTIVE = False
                if gdn_restore is not None:
                    gdn_restore()
                    gdn_restore = None

            try:
                phase = "long_graph_build"
                loss, grads = nn.value_and_grad(model, function)(
                    model, row["input_ids"], row["prompt_tokens"])
                phase = "long_graph_eval"
                mx.eval(loss, grads)
            except RuntimeError as exc:
                if str(exc) != "[metal::malloc] Resource limit (499000) exceeded.":
                    raise
                receipt.update(status="resource_limit_499000",
                               error=str(exc), error_type=type(exc).__name__,
                               phase=phase,
                               traceback=traceback.format_exc(limit=16),
                               graph_wall_seconds=time.perf_counter()-started,
                               mlx_memory_at_failure=qualify.mlx_memory(mx),
                               memory_telemetry_only_after=system_telemetry(),
                               finished_utc=qualify.utc())
                clean_model()
                qualify.write_once(output / "GRAPH_FAILED.json", receipt)
                return receipt
            phase = "gradient_audit"
            flattened = dict(tree_flatten(grads))
            require(len(flattened) == 620,
                    "Long-graph gradient inventory differs from all40 LoRA")
            gradients = {}
            nonfinite = []
            for name in sorted(flattened):
                maximum = float(mx.max(mx.abs(flattened[name].astype(
                    mx.float32))).item())
                if math.isfinite(maximum):
                    gradients[name] = {"finite": True, "max_abs": maximum}
                else:
                    gradients[name] = {"finite": False, "max_abs": None}
                    nonfinite.append(name)
            value = float(loss.item())
            receipt.update(status="graph_evaluated_zero_update"
                           if math.isfinite(value) and not nonfinite else
                           "graph_nonfinite_zero_update",
                           loss=value if math.isfinite(value) else None,
                           gradient_tensor_count=len(gradients),
                           gradient_by_tensor=gradients,
                           nonfinite_gradient_names=nonfinite,
                           target_mapping_sha256=targets["mapping_sha256"],
                           static_memory_estimate=static,
                           runtime=runtime,
                           graph_wall_seconds=time.perf_counter()-started,
                           mlx_memory_after_graph=qualify.mlx_memory(mx),
                           memory_telemetry_only_before=
                               before["memory_telemetry_only"],
                           memory_telemetry_only_after=system_telemetry(),
                           finished_utc=qualify.utc())
            flattened = None
            clean_model()
            qualify.write_once(output / ("GRAPH.json" if receipt["status"] ==
                "graph_evaluated_zero_update" else "GRAPH_FAILED.json"), receipt)
            return receipt
    except Exception as exc:
        receipt.update(status="failed", error_type=type(exc).__name__,
                       phase=phase, traceback=traceback.format_exc(limit=16),
                       finished_utc=qualify.utc())
        if not (output / "GRAPH_FAILED.json").exists():
            qualify.write_once(output / "GRAPH_FAILED.json", receipt)
        raise
    finally:
        if layer_restore is not None:
            layer_restore()
        model = tokenizer = layers = grads = loss = None
        gc.collect()
        try:
            mx.clear_cache()
        except Exception:
            pass
        if gdn_restore is not None:
            gdn_restore()


def verify_pilots(paths: Iterable[Path], audit: dict,
                  identity_sha256: str, protocol_sha256: str,
                  repair: dict) -> dict:
    rows: dict[str, dict] = {}
    expected = {audit["pilot_median_row_id"], audit["pilot_max_row_id"]}
    for given in paths:
        path = qualify.regular_file(qualify.within_local(given))
        require(path.name == "PILOT.json" and path.parent.parent == PILOTS.resolve(),
                "Passing pilot receipt must be under its private R5 attempt")
        value = qualify.json_file(path)
        require(value.get("schema") == PILOT_SCHEMA and value.get("status") == "passed"
                and value.get("optimizer_updates") == 1
                and value.get("all_40_layers_changed") is True
                and value.get("training_candidate") is False
                and value.get("sft_protocol_sha256") == protocol_sha256
                and value.get("runtime_repair_sha256") ==
                    repair["runtime_repair_sha256"]
                and value.get("gdn_patch_sha256") ==
                    repair["gdn_patch_sha256"]
                and value.get("gdn_proof_sha256") ==
                    repair["gdn_proof_sha256"]
                and value.get("short_proof_sha256") ==
                    repair["short_proof_sha256"]
                and value.get("game_dataset_manifest_sha256") ==
                    audit["game_dataset_manifest_sha256"]
                and value.get("original_dataset_manifest_sha256") ==
                    audit["original_dataset_manifest_sha256"]
                and value.get("source_manifest_sha256") ==
                    audit["source_manifest_sha256"]
                and value.get("model_identity_sha256") == identity_sha256
                and value.get("target_mapping_sha256") ==
                    "90bf83ea50a268f9aae7752320b746baf13c7e22c2364f1705c0a0bc6e3cb3d0"
                and value.get("reload", {}).get("adapter_tensor_max_abs") == 0
                and value.get("reload", {}).get("fixed_token_logit_max_abs", 1) <= 1e-3,
                "Pilot identity, one-step or reload proof differs")
        name = value.get("row_id")
        require(name in expected and name not in rows,
                "Pilot row is not the median/maximum Game row or is duplicated")
        rows[name] = {"receipt_sha256": qualify.sha256(path),
                      "full_tokens": value["row_full_tokens"],
                      "wall_seconds": value["one_step_wall_seconds"],
                      "mlx_peak_bytes": value["mlx_memory_after_step"].get("peak_bytes")}
    require(set(rows) == expected, "Both representative long-Game pilot rows must pass")
    return {"status": "two_representative_pilots_passed",
            "rows": rows}


def _save_dev_rows(path: Path, rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def save_epoch(model, optimizer, run: Path, epoch: int, config: dict,
               dev_rows: list[dict], dev_summary: dict, probe_row: dict,
               manifest_sha256: str, identity_sha256: str, audit: dict) -> dict:
    import mlx.core as mx
    from mlx.utils import tree_flatten

    require(epoch in (1, 2, 3), "Unknown SFT epoch")
    folder = run / f"epoch{epoch:02d}"
    folder.mkdir(exist_ok=False)
    adapter_dir = folder / "adapters"
    tensor, adapter_config = _save_adapter(model, adapter_dir, config,
        source="Research5 Qwen4 Game-operations SFT fixed three-epoch trajectory")
    reference = folder / "LOGIT_REFERENCE.safetensors"
    mx.save_safetensors(str(reference),
                        {"final_logits": _fixed_logits(model, probe_row["input_ids"])})
    optimizer_path = folder / "optimizer.safetensors"
    mx.eval(optimizer.state)
    mx.save_safetensors(str(optimizer_path),
                        tree_flatten(optimizer.state, destination={}))
    dev_path = folder / "DEV_ROWS.jsonl"
    _save_dev_rows(dev_path, dev_rows)
    summary_path = folder / "DEV_SUMMARY.json"
    qualify.write_once(summary_path, dev_summary)
    candidate = {"schema": CANDIDATE_SCHEMA, "status": "complete",
                 "candidate_role": "fixed_final_epoch3" if epoch == 3 else
                    "intermediate_diagnostic_not_selected",
                 "rank": RANK, "target_preset": PRESET, "epoch": epoch,
                 "optimizer_updates": epoch * UPDATES_PER_EPOCH,
                 "development_no_optimizer_updates": True,
                 "run_manifest_sha256": manifest_sha256,
                 "model_identity_sha256": identity_sha256,
                 "sft_protocol_sha256": audit["sft_protocol_sha256"],
                 "runtime_repair_sha256": RUNTIME_REPAIR_SHA256,
                 "gdn_patch_sha256": GDN_PATCH_SHA256,
                 "source_manifest_sha256": audit["source_manifest_sha256"],
                 "game_dataset_manifest_sha256":
                    audit["game_dataset_manifest_sha256"],
                 "original_dataset_manifest_sha256":
                    audit["original_dataset_manifest_sha256"],
                 "target_mapping_sha256":
                    "90bf83ea50a268f9aae7752320b746baf13c7e22c2364f1705c0a0bc6e3cb3d0",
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


def checkpoint_records(run: Path, manifest_sha256: str,
                       audit: dict) -> list[dict]:
    ledger = run / "CHECKPOINTS.jsonl"
    records = read_jsonl(ledger) if ledger.exists() else []
    require(len(records) <= EPOCHS, "More than three SFT checkpoint receipts")
    for epoch, record in enumerate(records, 1):
        expected = run / f"epoch{epoch:02d}" / "CANDIDATE.json"
        path = qualify.regular_file(qualify.within_local(
            Path(str(record.get("candidate_path", "")))))
        require(path == expected.resolve(strict=True)
                and record.get("epoch") == epoch
                and record.get("rank") == RANK
                and record.get("optimizer_updates") == epoch * UPDATES_PER_EPOCH
                and record.get("candidate_sha256") == qualify.sha256(path),
                "SFT checkpoint ledger order, path or hash differs")
        candidate = qualify.json_file(path)
        require(candidate.get("schema") == CANDIDATE_SCHEMA
                and candidate.get("status") == "complete"
                and candidate.get("rank") == RANK
                and candidate.get("epoch") == epoch
                and candidate.get("optimizer_updates") == epoch * UPDATES_PER_EPOCH
                and candidate.get("run_manifest_sha256") == manifest_sha256
                and candidate.get("sft_protocol_sha256") ==
                    audit["sft_protocol_sha256"]
                and candidate.get("runtime_repair_sha256") ==
                    RUNTIME_REPAIR_SHA256
                and candidate.get("gdn_patch_sha256") == GDN_PATCH_SHA256
                and candidate.get("source_manifest_sha256") ==
                    audit["source_manifest_sha256"]
                and candidate.get("game_dataset_manifest_sha256") ==
                    audit["game_dataset_manifest_sha256"]
                and candidate.get("original_dataset_manifest_sha256") ==
                    audit["original_dataset_manifest_sha256"],
                "SFT candidate source, dataset or optimizer count differs")
        for field, digest in (("adapter_path", "adapter_sha256"),
                              ("optimizer_path", "optimizer_sha256"),
                              ("logit_reference_path", "logit_reference_sha256"),
                              ("dev_rows_path", "dev_rows_sha256"),
                              ("dev_summary_path", "dev_summary_sha256")):
            artifact = qualify.regular_file(qualify.within_local(Path(
                str(candidate.get(field, "")))))
            require(artifact.is_relative_to(run) and
                    qualify.sha256(artifact) == candidate.get(digest),
                    f"SFT checkpoint {field} differs")
        config = qualify.regular_file(path.parent / "adapters/adapter_config.json")
        require(qualify.sha256(config) == candidate.get("adapter_config_sha256")
                and candidate.get("development_rows") ==
                    read_jsonl(path.parent / "DEV_ROWS.jsonl")
                and candidate.get("development_summary") ==
                    qualify.json_file(path.parent / "DEV_SUMMARY.json"),
                "SFT adapter configuration or DEV receipt differs")
    for epoch in range(len(records) + 1, EPOCHS + 1):
        require(not (run / f"epoch{epoch:02d}").exists(),
                "Uncommitted partial SFT epoch needs manual review before resume")
    return records


def append_checkpoint(run: Path, record: dict) -> None:
    path = run / "CHECKPOINTS.jsonl"
    with path.open("a" if path.exists() else "x", encoding="utf-8",
                   newline="\n") as stream:
        stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _new_attempt(run: Path) -> Path:
    present = [int(path.name[7:]) for path in run.glob("attempt[0-9][0-9][0-9]")
               if path.is_dir()]
    path = run / f"attempt{max(present, default=0)+1:03d}"
    path.mkdir(exist_ok=False)
    return path


def run_manifest(args, audit: dict, identity: dict,
                 pilots: dict, protocol_sha256: str, repair: dict) -> dict:
    return {"schema": RUN_SCHEMA,
            "sft_protocol_sha256": protocol_sha256,
            "runtime_repair_sha256": repair["runtime_repair_sha256"],
            "gdn_patch_sha256": repair["gdn_patch_sha256"],
            "gdn_proof_sha256": repair["gdn_proof_sha256"],
            "short_proof_sha256": repair["short_proof_sha256"],
            "source_manifest_sha256": audit["source_manifest_sha256"],
            "game_dataset_manifest_sha256":
                audit["game_dataset_manifest_sha256"],
            "original_dataset_manifest_sha256":
                audit["original_dataset_manifest_sha256"],
            "native_audit_receipt_sha256": audit["native_audit_receipt_sha256"],
            "model_dir": str(qualify.within_local(args.model_dir)),
            "model_identity_sha256": identity["manifest_sha256"],
            "tokenizer_manifest_sha256": audit["tokenizer_manifest_sha256"],
            "pinned_unsloth_patch_sha256": qualify.sha256(args.patch_file),
            "ple_checkpoint_patch_sha256": qualify.PLE_PATCH_SHA256,
            "ple_probe_sha256": qualify.sha256(args.ple_probe),
            "pilot_receipts": pilots["rows"],
            "rank": RANK, "target_preset": PRESET,
            "target_mapping_sha256":
                "90bf83ea50a268f9aae7752320b746baf13c7e22c2364f1705c0a0bc6e3cb3d0",
            "optimizer": "Adam", "learning_rate": LR,
            "epochs": EPOCHS, "seed": TRAIN_SEED,
            "train_rows_original": ORIGINAL_COUNT,
            "train_rows_game_unique": GAME_COUNT,
            "game_repeat_per_epoch": GAME_REPEAT,
            "updates_per_epoch": UPDATES_PER_EPOCH,
            "max_full_tokens": MAX_FULL_TOKENS,
            "fixed_candidate_epoch": EPOCHS,
            "trainer_sha256": qualify.sha256(Path(__file__)),
            "qualifier_sha256": qualify.sha256(Path(qualify.__file__)),
            "original_trainer_sha256": qualify.sha256(Path(original_train.__file__)),
            "memory_policy": "telemetry_only_no_numeric_threshold"}


def _compare_dev(saved: list[dict], replayed: list[dict]) -> dict:
    require(len(saved) == len(replayed) == 36 + GAME_DEV_COUNT,
            "Reload DEV row count differs")
    largest = 0.0
    for left, right in zip(saved, replayed):
        require((left["id"], left["family"], left["action_tokens"],
                 left["full_suffix_tokens"]) ==
                (right["id"], right["family"], right["action_tokens"],
                 right["full_suffix_tokens"]),
                "Reload DEV row identity or token count differs")
        for field in ("action_nll_sum", "full_suffix_nll_sum"):
            diff = abs(left[field] - right[field])
            require(math.isfinite(diff), "Reload DEV NLL is nonfinite")
            largest = max(largest, diff)
    require(largest <= 1e-3, "Reload DEV likelihood differs")
    return {"dev_rows_replayed": len(saved),
            "max_row_nll_abs_difference": largest,
            "tolerance": 1e-3}


def run_training(args, train_rows: list[dict], dev_rows: list[dict],
                 audit: dict, protocol_sha256: str) -> dict:
    global _MODEL_ACTIVE
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    import mlx_lm

    run = output_directory(args.output_dir, RUNS, resume=args.resume)
    attempt: Path | None = None
    model = tokenizer = optimizer = None
    restore = None
    gdn_restore = None
    try:
        with model_owner("train", protocol_sha256) as owner:
            before = preflight()
            identity, model_dir, patch, tokenizer_path = identity_gate(
                args, protocol_sha256)
            repair = runtime_gate(args, audit, identity["manifest_sha256"],
                                  need_short=True)
            pilots = verify_pilots(args.pilot_receipt or [], audit,
                                   identity["manifest_sha256"], protocol_sha256,
                                   repair)
            require(args.max_wall_seconds == 86400,
                    "Full SFT attempt needs the frozen 86400-second wall cap")
            manifest = run_manifest(args, audit, identity, pilots,
                                    protocol_sha256, repair)
            manifest_path = run / "RUN_MANIFEST.json"
            if args.resume:
                require(qualify.json_file(qualify.regular_file(manifest_path)) ==
                        manifest, "Resumed SFT run source, data or pilot differs")
            else:
                qualify.write_once(manifest_path, manifest)
            manifest_sha = qualify.sha256(manifest_path)
            attempt = _new_attempt(run)
            qualify.write_once(attempt / "ATTEMPT.json", {
                "schema": "research5.qwen4-game-operations-sft-attempt.v2",
                "status": "started", "run_manifest_sha256": manifest_sha,
                "lease_sha256": qualify.sha256(args.lease_file),
                "parent_pid": os.getpid(), "owner_nonce_sha256_prefix":
                    owner["nonce"][:8], "started_utc": qualify.utc(),
                "memory_telemetry_only": before["memory_telemetry_only"]})
            model_access(args.lease_file, model_dir,
                         identity["manifest_sha256"], protocol_sha256, owner)
            runtime, gdn_restore = _runtime_preparation(patch)
            model, tokenizer = mlx_lm.load(str(model_dir), lazy=False)
            _MODEL_ACTIVE = True
            for row in train_rows + dev_rows:
                model_access(args.lease_file, model_dir,
                             identity["manifest_sha256"], protocol_sha256, owner)
                qualify.validate_runtime_tokenizer(tokenizer, row)
                action = tokenizer.decode(row["input_ids"][
                    row["action_start_token"]:row["eos_position"]],
                    skip_special_tokens=False)
                require(action == row["messages"][-1]["content"]
                        and json.loads(action) == row["target_action"],
                        f"Runtime action token span differs: {row['id']}")
            layers, targets, config, static = _model_setup(model, model_dir)
            targets_path = run / "TARGETS.json"
            if args.resume:
                require(qualify.json_file(qualify.regular_file(targets_path)) ==
                        targets, "Resumed all-40 target inventory differs")
            else:
                qualify.write_once(targets_path, targets)
                qualify.write_once(run / "MEMORY_ESTIMATE.json", static)
                qualify.write_once(run / "DATASET_AUDIT.json", audit)
            require(qualify.json_file(run / "DATASET_AUDIT.json") == audit,
                    "Resumed dataset audit differs")
            checkpoints = checkpoint_records(run, manifest_sha, audit)
            completed = len(checkpoints)
            restore = qualify.enable_gradient_checkpointing(layers, ple_patch=True)
            optimizer = optim.Adam(learning_rate=LR)
            value_grad = nn.value_and_grad(model, mlx_loss)
            if checkpoints:
                last = qualify.json_file(Path(checkpoints[-1]["candidate_path"]))
                restoration = original_train.restore_epoch(model, optimizer,
                                                            last, dev_rows[0])
                qualify.write_once(attempt / "RESTORE_VERIFIED.json", restoration)
            updates = completed * UPDATES_PER_EPOCH
            started = time.perf_counter()
            with (attempt / "UPDATES.jsonl").open("x", encoding="utf-8",
                                                  newline="\n") as progress:
                for epoch in range(completed + 1, EPOCHS + 1):
                    model.train()
                    for row in mixed_epoch(train_rows, epoch):
                        model_access(args.lease_file, model_dir,
                                     identity["manifest_sha256"], protocol_sha256,
                                     owner)
                        require(time.perf_counter() - started <= args.max_wall_seconds,
                                "SFT attempt exceeded its fixed wall limit")
                        loss, grads = value_grad(model, row["input_ids"],
                                                 row["prompt_tokens"])
                        mx.eval(loss, grads)
                        value = float(loss.item())
                        require(math.isfinite(value),
                                f"Nonfinite SFT loss at update {updates+1}")
                        model_access(args.lease_file, model_dir,
                                     identity["manifest_sha256"], protocol_sha256,
                                     owner)
                        optimizer.update(model, grads)
                        mx.eval(model.parameters(), optimizer.state)
                        updates += 1
                        record = {"update": updates, "epoch": epoch,
                                  "row_id": row["id"],
                                  "row_source": "game" if row["schema"] ==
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
                            "SFT epoch optimizer count differs")
                    model_access(args.lease_file, model_dir,
                                 identity["manifest_sha256"], protocol_sha256,
                                 owner)
                    before_dev = updates
                    scored, summary = score_development(model, dev_rows,
                        lambda: model_access(args.lease_file, model_dir,
                                             identity["manifest_sha256"],
                                             protocol_sha256, owner))
                    require(updates == before_dev,
                            "Secondary DEV scoring changed optimizer state")
                    candidate = save_epoch(model, optimizer, run, epoch, config,
                        scored, summary, dev_rows[0], manifest_sha,
                        identity["manifest_sha256"], audit)
                    candidate_path = run / f"epoch{epoch:02d}" / "CANDIDATE.json"
                    checkpoint = {"rank": RANK, "epoch": epoch,
                                  "optimizer_updates": updates,
                                  "candidate_path": str(candidate_path),
                                  "candidate_sha256": qualify.sha256(candidate_path)}
                    append_checkpoint(run, checkpoint)
                    checkpoints.append(checkpoint)
                    model_access(args.lease_file, model_dir,
                                 identity["manifest_sha256"], protocol_sha256,
                                 owner)
                    qualify.write_once(attempt / f"EPOCH{epoch:02d}_TELEMETRY.json", {
                        "schema": "research5.qwen4-game-operations-epoch-telemetry.v2",
                        "epoch": epoch, "optimizer_updates": updates,
                        "candidate_sha256": checkpoint["candidate_sha256"],
                        "mlx_memory": qualify.mlx_memory(mx),
                        "system_memory_telemetry_only": system_telemetry()})
            require(updates == EPOCHS * UPDATES_PER_EPOCH
                    and len(checkpoints) == EPOCHS,
                    "Three-epoch SFT trajectory is incomplete")
            final_path = run / "epoch03/CANDIDATE.json"
            final = qualify.json_file(final_path)
            result = {"schema": RESULT_SCHEMA, "status": "complete",
                      "fixed_candidate_epoch": 3, "rank": RANK,
                      "target_preset": PRESET,
                      "optimizer_updates": updates,
                      "run_manifest_sha256": manifest_sha,
                      "candidate_path": str(final_path),
                      "candidate_sha256": qualify.sha256(final_path),
                      "adapter_sha256": final["adapter_sha256"],
                      "model_identity_sha256": identity["manifest_sha256"],
                      "sft_protocol_sha256": protocol_sha256,
                      "runtime_repair_sha256": RUNTIME_REPAIR_SHA256,
                      "gdn_patch_sha256": GDN_PATCH_SHA256,
                      "source_manifest_sha256": audit["source_manifest_sha256"],
                      "game_dataset_manifest_sha256":
                          audit["game_dataset_manifest_sha256"],
                      "original_dataset_manifest_sha256":
                          audit["original_dataset_manifest_sha256"],
                      "training_mixture": {"original_once": ORIGINAL_COUNT,
                          "game_twice": GAME_COUNT * GAME_REPEAT,
                          "updates_per_epoch": UPDATES_PER_EPOCH},
                      "development_role": "secondary_diagnostic_not_selection",
                      "runtime": runtime,
                      "trajectory_initialized_from_pinned_base": True,
                      "resumed_from_complete_epoch": completed if args.resume else None,
                      "attempt_wall_seconds": time.perf_counter() - started,
                      "finished_utc": qualify.utc()}
            if restore is not None:
                restore()
                restore = None
            model = tokenizer = optimizer = None
            gc.collect()
            mx.clear_cache()
            _MODEL_ACTIVE = False
            gdn_restore()
            gdn_restore = None
            qualify.write_once(attempt / "ATTEMPT_RESULT.json", result)
            qualify.write_once(run / "RESULT.json", result)
            return result
    except Exception as exc:
        if attempt is not None and not (attempt / "ATTEMPT_RESULT.json").exists():
            qualify.write_once(attempt / "ATTEMPT_RESULT.json", {
                "schema": RESULT_SCHEMA, "status": "failed",
                "error_type": type(exc).__name__,
                "run_dir": str(run), "finished_utc": qualify.utc()})
        raise
    finally:
        if restore is not None:
            restore()
        if model is not None:
            del model
        if tokenizer is not None:
            del tokenizer
        if optimizer is not None:
            del optimizer
        gc.collect()
        try:
            mx.clear_cache()
        except Exception:
            pass
        if gdn_restore is not None:
            gdn_restore()


def verify_final(args, dev_rows: list[dict], audit: dict,
                 protocol_sha256: str) -> dict:
    global _MODEL_ACTIVE
    import mlx.core as mx
    import mlx_lm

    run = qualify.within_local(args.output_dir)
    require(run.is_dir() and run.parent == RUNS.resolve(strict=True)
            and not run.is_symlink(),
            "Reload verification needs one completed private R5 SFT run")
    manifest_path = qualify.regular_file(run / "RUN_MANIFEST.json")
    manifest = qualify.json_file(manifest_path)
    result_path = qualify.regular_file(run / "RESULT.json")
    result = qualify.json_file(result_path)
    require(result.get("schema") == RESULT_SCHEMA
            and result.get("status") == "complete"
            and result.get("fixed_candidate_epoch") == 3
            and result.get("optimizer_updates") == EPOCHS * UPDATES_PER_EPOCH
            and result.get("run_manifest_sha256") == qualify.sha256(manifest_path)
            and result.get("sft_protocol_sha256") == protocol_sha256
            and not (run / "WINNER_VERIFIED.json").exists(),
            "Final SFT run or unique reload attempt differs")
    with model_owner("verify", protocol_sha256) as owner:
        before = preflight()
        identity, model_dir, patch, tokenizer_path = identity_gate(
            args, protocol_sha256)
        repair = runtime_gate(args, audit, identity["manifest_sha256"],
                              need_short=True)
        pilots = verify_pilots(args.pilot_receipt or [], audit,
                               identity["manifest_sha256"], protocol_sha256,
                               repair)
        require(manifest == run_manifest(args, audit, identity, pilots,
                                         protocol_sha256, repair),
                "Final run manifest no longer matches frozen inputs")
        records = checkpoint_records(run, qualify.sha256(manifest_path), audit)
        require(len(records) == EPOCHS,
                "Final SFT reload needs three immutable epoch checkpoints")
        candidate_path = run / "epoch03/CANDIDATE.json"
        candidate = qualify.json_file(candidate_path)
        require(result.get("candidate_path") == str(candidate_path)
                and result.get("candidate_sha256") == qualify.sha256(candidate_path)
                and result.get("adapter_sha256") == candidate["adapter_sha256"]
                and candidate.get("candidate_role") == "fixed_final_epoch3"
                and candidate.get("model_identity_sha256") ==
                    identity["manifest_sha256"],
                "Final candidate is not frozen epoch 3")
        model_access(args.lease_file, model_dir,
                     identity["manifest_sha256"], protocol_sha256, owner)
        runtime, gdn_restore = _runtime_preparation(patch)
        tensor = qualify.within_local(Path(candidate["adapter_path"]))
        adapter_dir = tensor.parent
        reference = qualify.within_local(Path(candidate["logit_reference_path"]))
        parity = _reload_adapter(model_dir, adapter_dir, tensor,
                                 reference, dev_rows[0]["input_ids"])
        model_access(args.lease_file, model_dir,
                     identity["manifest_sha256"], protocol_sha256, owner)
        model, tokenizer = mlx_lm.load(str(model_dir),
                                       adapter_path=str(adapter_dir), lazy=False)
        _MODEL_ACTIVE = True
        try:
            for row in dev_rows:
                qualify.validate_runtime_tokenizer(tokenizer, row)
            replayed, summary = score_development(model, dev_rows,
                lambda: model_access(args.lease_file, model_dir,
                                     identity["manifest_sha256"],
                                     protocol_sha256, owner))
            comparison = _compare_dev(candidate["development_rows"], replayed)
            prior = candidate["development_summary"]["by_source"]
            current = summary["by_source"]
            require(all(abs(current[name][key] - prior[name][key]) <= 1e-3
                        for name in ("original", "game") for key in
                        ("action_token_nll", "full_suffix_token_nll")),
                    "Reloaded secondary DEV summary differs")
        finally:
            del model, tokenizer
            gc.collect()
            mx.clear_cache()
            _MODEL_ACTIVE = False
        gdn_restore()
        verified = {"schema": VERIFIED_SCHEMA, "status": "verified",
                    "fixed_candidate_epoch": 3, "optimizer_updates": 0,
                    "sft_protocol_sha256": protocol_sha256,
                    "runtime_repair_sha256": RUNTIME_REPAIR_SHA256,
                    "gdn_patch_sha256": GDN_PATCH_SHA256,
                    "source_manifest_sha256": audit["source_manifest_sha256"],
                    "game_dataset_manifest_sha256":
                        audit["game_dataset_manifest_sha256"],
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
    parser.add_argument("mode", choices=("audit", "issue-lease", "proof", "pilot",
                                          "train", "verify"))
    parser.add_argument("--sft-protocol-sha256", required=True)
    parser.add_argument("--runtime-repair-sha256")
    parser.add_argument("--long-graph-protocol-sha256")
    parser.add_argument("--graph-branch",
                        choices=("primary_chunk_full",
                                 "fallback_chunk_suffix_fp32"))
    parser.add_argument("--primary-failure-receipt", type=Path)
    parser.add_argument("--primary-failure-sha256")
    parser.add_argument("--primary-controller-receipt", type=Path)
    parser.add_argument("--primary-controller-sha256")
    parser.add_argument("--gdn-proof-receipt", type=Path)
    parser.add_argument("--short-proof-receipt", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--game-dataset-dir", type=Path)
    parser.add_argument("--original-dataset-dir", type=Path)
    parser.add_argument("--tokenizer-manifest", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--identity-manifest", type=Path)
    parser.add_argument("--patch-file", type=Path)
    parser.add_argument("--ple-probe", type=Path)
    parser.add_argument("--lease-file", type=Path)
    parser.add_argument("--lease-seconds", type=int, default=90000)
    parser.add_argument("--pilot-row-id")
    parser.add_argument("--pilot-receipt", type=Path, action="append")
    parser.add_argument("--max-wall-seconds", type=int, default=86400)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--repeatability-only", action="store_true",
                        help="Zero-update 562-token gradient-noise diagnostic; never a qualification proof")
    parser.add_argument("--long-graph-only", action="store_true",
                        help="Zero-update 9199-token graph feasibility diagnostic; never a pilot")
    args = parser.parse_args(argv)
    try:
        require((not args.repeatability_only and not args.long_graph_only)
                or (args.mode == "proof"
                    and not (args.repeatability_only and args.long_graph_only)),
                "Zero-update diagnostic flags apply only to proof mode, one at a time")
        _, protocol_sha = load_protocol(args.sft_protocol_sha256)
        if args.mode == "issue-lease":
            require(all((args.model_dir, args.identity_manifest,
                         args.output_dir)),
                    "Lease issuance needs model, identity and new output path")
            result = issue_lease(args.model_dir, args.identity_manifest,
                                 args.output_dir, protocol_sha,
                                 args.lease_seconds)
        else:
            require(all((args.game_dataset_dir, args.original_dataset_dir,
                         args.tokenizer_manifest, args.output_dir)),
                    "SFT audit/model mode needs both sealed datasets and output")
            train_rows, dev_rows, audit = load_datasets(args.game_dataset_dir,
                args.original_dataset_dir, args.tokenizer_manifest, protocol_sha)
            if args.mode == "audit":
                output = output_directory(args.output_dir, AUDITS)
                qualify.write_once(output / "AUDIT.json", audit)
                result = audit
            else:
                require(all((args.model_dir, args.identity_manifest,
                             args.patch_file, args.ple_probe, args.lease_file,
                             args.runtime_repair_sha256,
                             args.gdn_proof_receipt)),
                        "Model mode needs pinned model, lease and runtime-repair proof")
                if args.mode == "proof":
                    require(not args.resume, "Short numerical proof cannot resume")
                    if args.long_graph_only:
                        require(args.long_graph_protocol_sha256 ==
                                    LONG_GRAPH_SHA256 and args.graph_branch,
                                "Long graph needs frozen diagnostic protocol/branch")
                        result = run_long_graph_diagnostic(args, train_rows,
                                                           audit, protocol_sha)
                    else:
                        result = (run_repeatability(args, train_rows, audit,
                                                    protocol_sha)
                                  if args.repeatability_only else
                                  run_short_proof(args, train_rows, audit,
                                                  protocol_sha))
                elif args.mode == "pilot":
                    require(not args.repeatability_only and
                            not args.long_graph_only,
                            "Zero-update diagnostics apply only to proof mode")
                    require(isinstance(args.pilot_row_id, str)
                            and args.short_proof_receipt is not None
                            and not args.resume and args.max_wall_seconds > 0,
                            "Pilot needs its short proof and representative row")
                    result = run_pilot(args, train_rows, audit, protocol_sha)
                elif args.mode == "train":
                    require(not args.repeatability_only and
                            not args.long_graph_only,
                            "Zero-update diagnostics apply only to proof mode")
                    require(args.short_proof_receipt is not None,
                            "Full SFT needs a passing short numerical proof")
                    result = run_training(args, train_rows, dev_rows, audit,
                                          protocol_sha)
                else:
                    require(not args.resume and
                            args.short_proof_receipt is not None
                            and not args.repeatability_only
                            and not args.long_graph_only,
                            "Reload verification needs its short proof and no resume")
                    result = verify_final(args, dev_rows, audit,
                                          protocol_sha)
        print(json.dumps({"status": result.get("status"),
                          "schema": result.get("schema"),
                          "output_dir": str(args.output_dir)},
                         sort_keys=True))
        return (2 if args.long_graph_only and result.get("status") !=
                "graph_evaluated_zero_update" else 0)
    except Exception as exc:
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__,
                          "error": str(exc)}, sort_keys=True), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
