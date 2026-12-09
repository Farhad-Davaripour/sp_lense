"""Isolated Research5 continuation of compact-v2 Qwen4 epochs 6 and 7.

The completed five-epoch run is read-only. Each extension epoch restores the
exact saved adapter and Adam state, runs in one exclusive Mini model process,
then writes a new immutable checkpoint in a separate Research5 run root.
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
import game_ops_compact_v2_train as v2
import qualify
import train as original_train


ROOT = qualify.ROOT
PRIVATE = qualify.STUDY_LOCAL / "game-operations-compact-v2-epoch67-sft"
RUNS = PRIVATE / "runs"
PILOTS = PRIVATE / "pilots"
LEASES = PRIVATE / "leases"
PROTOCOL_REL = "protocol/qwen4_game_operations_compact_v2_epoch67.yaml"
PROTOCOL_SHA256 = "f776c4b97bf67039d9c8c3f67b733e50305bdcbb67acc5fc34208d02554ce883"
PROTOCOL_SCHEMA = "research5.qwen4-game-operations-compact-v2-epoch67.v1"
RUN_SCHEMA = "research5.qwen4-game-operations-compact-v2-epoch67-run.v1"
CANDIDATE_SCHEMA = "research5.qwen4-game-operations-compact-v2-epoch67-candidate.v1"
RELOAD_SCHEMA = "research5.qwen4-game-operations-compact-v2-epoch67-reload.v1"
PILOT_SCHEMA = "research5.qwen4-game-operations-compact-v2-epoch67-parent-restore.v1"
LEASE_OWNER = "qwen4-game-operations-compact-v2-epoch67-sft"
OWNER_SCHEMA = v1.OWNER_SCHEMA
MODEL_LOCK = v1.MODEL_LOCK
OLD_FACTORIAL_LOCK = v1.OLD_FACTORIAL_LOCK
HEX64 = re.compile(r"^[0-9a-f]{64}$")
ATTEMPT = v1.ATTEMPT
BASE_IDENTITY_SHA256 = v2.BASE_IDENTITY_SHA256
TOKENIZER_MANIFEST_SHA256 = "9769257fbd1551b3fcb1544dfcd7135d8126675cadbb8d62dc34fc009239e5f4"
TARGET_MAPPING_SHA256 = v2.TARGET_MAPPING_SHA256
SOURCE_SHA256 = v2.SOURCE_SHA256
DATASET_SHA256 = v2.DATASET_SHA256
EPOCHS = (6, 7)
RANK = 16
LR = 1e-5
SEED = 20261218
UPDATES_PER_EPOCH = 390
PARENT_STEP = 1950
WALL_SECONDS = 43200
MONITOR_ROOT = qualify.STUDY_LOCAL / "game/game_ops_compact_v2_epoch67_game/monitor"
EVAL_PROTOCOL_REL = "protocol/qwen4_game_ops_compact_v2_epoch67_game.yaml"
EVAL_PROFILE_ID = "game_ops_compact_v2_epoch67_game"
EVAL_SUMMARY_SCHEMA = "research5.qwen4-game-ops-compact-v2-epoch67-game-summary.v1"
DEV_SEEDS = (2026122301, 2026122302, 2026122303)
PARENT_RUN = qualify.STUDY_LOCAL / "game-operations-compact-v2-sft/runs/run_0001"
PARENT_RUN_SHA = "297a24caff7d2e145ee1492a50ebe82061119b8777b70a8d06de121f14d01f7d"
PARENT_TRAJECTORY_SHA = "2f7d71e295e535b17c20dbf5abab8fae9cd40b272479ce9a93b88e081e29ac59"
PARENT_CANDIDATE_SHA = "0faa44be4f54e145dca189d4896129c446a6525efec4a3554f1bbb3078d612a7"
PARENT_ADAPTER_SHA = "427d03b1cae2d25b30ebadc8ce627d5208c3c4e323b48df63c2aa19219d6fe19"
PARENT_OPTIMIZER_SHA = "950cd0758f3ad3b8d62c487cb9fd7cfdb75670ee4e95c264a8df17a267740b76"
PARENT_RELOAD_SHA = "e5f2f88a14d8f5d9c738a04d2a70f2143eec13c0b672343d5f6340644449aed9"
PARENT_PUBLIC_SHA = "4c97a5b11f5d2bf1515ed3efc2cee06ca57d05b9d8f3201b608351ec75084239"
PARENT_TRAINER_SHA = "9b14381672c5d529497aa013b3e8b46c9591775923a3445d22016b361c4bee9a"
V1_TRAINER_SHA = "2ac0777ca641dafa3edd1c3b260c0840911bddc0e9e5d3abf23561b2f6336b94"
ORIGINAL_TRAINER_SHA = "326704ad820ac8a3330c64d5f82c5a8233337d2e330af4653c124a5e79a5afb6"
_MODEL_ACTIVE = False


def require(ok: bool, message: str) -> None:
    if not ok:
        raise qualify.GateError(message)


def canonical(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"),
                       ensure_ascii=False, allow_nan=False) + "\n").encode()


def append_jsonl(path: Path, value: dict) -> None:
    with path.open("ab" if path.exists() else "xb") as stream:
        stream.write(canonical(value))
        stream.flush()
        os.fsync(stream.fileno())


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in qualify.regular_file(path).read_bytes().splitlines()
            if line]


def tracked(relative: str) -> Path:
    return v1.tracked(relative)


def load_protocol(expected_sha: str) -> dict:
    require(expected_sha == PROTOCOL_SHA256 and HEX64.fullmatch(expected_sha) is not None,
            "Epoch67 frozen protocol SHA argument differs")
    path = tracked(PROTOCOL_REL)
    require(qualify.sha256(path) == expected_sha,
            "Epoch67 tracked training protocol bytes changed")
    plan = yaml.safe_load(path.read_bytes())
    require(isinstance(plan, dict)
            and plan.get("schema") == PROTOCOL_SCHEMA
            and plan.get("status") == "preregistered_before_epoch6_model_calls",
            "Epoch67 protocol schema/status differs")
    parent, model, tune, evaluation, isolation = (
        plan.get(name, {}) for name in
        ("parent", "model", "training", "evaluation", "isolation"))
    require(parent.get("protocol_sha256") == v2.PROTOCOL_SHA256
            and parent.get("trainer_sha256") == PARENT_TRAINER_SHA
            and parent.get("run_manifest_sha256") == PARENT_RUN_SHA
            and parent.get("trajectory_complete_sha256") == PARENT_TRAJECTORY_SHA
            and parent.get("epoch05_candidate_sha256") == PARENT_CANDIDATE_SHA
            and parent.get("epoch05_adapter_sha256") == PARENT_ADAPTER_SHA
            and parent.get("epoch05_optimizer_sha256") == PARENT_OPTIMIZER_SHA
            and parent.get("epoch05_reload_sha256") == PARENT_RELOAD_SHA
            and parent.get("final_public_result_sha256") == PARENT_PUBLIC_SHA
            and parent.get("source_manifest_sha256") == SOURCE_SHA256
            and parent.get("tokenized_dataset_manifest_sha256") == DATASET_SHA256
            and model.get("revision") == "f8a506500fc92edbc677b9155bf561745b85d942"
            and model.get("identity_manifest_sha256") == BASE_IDENTITY_SHA256
            and model.get("adapter_target_mapping_sha256") == TARGET_MAPPING_SHA256
            and model.get("target_preset") == "shared_block"
            and model.get("text_blocks") == 40
            and model.get("adapted_modules") == 310
            and model.get("rank") == RANK
            and tune.get("global_epochs") == list(EPOCHS)
            and tune.get("initial_adam_step") == PARENT_STEP
            and tune.get("optimizer") == "Adam"
            and float(tune.get("learning_rate", -1)) == LR
            and tune.get("deterministic_shuffle_seed") == SEED
            and tune.get("original_train_once") == 136
            and tune.get("prior_compact_v1_train_once") == 60
            and tune.get("compact_v2_targets_twice") == 178
            and tune.get("initial_discovery_extra_repeats") == 16
            and tune.get("updates_per_epoch") == UPDATES_PER_EPOCH
            and tune.get("cumulative_updates") == {6: 2340, 7: 2730}
            and tune.get("max_full_tokens") == 1536
            and evaluation.get("protocol_path") == EVAL_PROTOCOL_REL
            and evaluation.get("development_seeds") == list(DEV_SEEDS)
            and evaluation.get("final_seeds") == [2026122401, 2026122402, 2026122403]
            and isolation.get("output_root") == PRIVATE.relative_to(ROOT).as_posix()
            and isolation.get("wall_limit_seconds_per_epoch") == WALL_SECONDS
            and isolation.get("memory_policy") ==
                "telemetry_only_no_numeric_threshold",
            "Epoch67 parent/model/optimizer/dataset/split pin differs")
    return plan


def load_rows(args, plan: dict) -> tuple[list[dict], list[dict], dict]:
    old_plan, _ = v2.load_protocol(v2.PROTOCOL_SHA256)
    rows, dev, audit = v2.load_datasets(old_plan,
        args.v2_dataset_dir, args.v1_dataset_dir,
        args.original_dataset_dir, args.tokenizer_manifest)
    require(audit.get("status") == "passed_no_model_load"
            and audit.get("source_manifest_sha256") == SOURCE_SHA256
            and audit.get("dataset_manifest_sha256") == DATASET_SHA256
            and audit.get("updates_per_epoch") == UPDATES_PER_EPOCH
            and audit.get("max_row_tokens", 1537) <= 1536
            and audit.get("visible_input_collisions", {}).get(
                "conflicting_targets") == 0,
            "Epoch67 sealed compact-v2 rows differ")
    return rows, dev, audit


def parent_candidate(audit: dict) -> dict:
    """Check all five immutable parent checkpoints and the exact step-1950 state."""
    require(qualify.sha256(tracked("tools/qwen4/game_ops_compact_v2_train.py")) ==
                PARENT_TRAINER_SHA
            and qualify.sha256(tracked("protocol/qwen4_game_operations_compact_v2_five_epoch.yaml")) ==
                v2.PROTOCOL_SHA256
            and qualify.sha256(tracked("scenarios/qwen4_game_operations_compact_v2/SOURCE_MANIFEST.json")) ==
                SOURCE_SHA256
            and qualify.sha256(tracked("results/qwen4_game_ops_compact_v2_epoch_game.json")) ==
                PARENT_PUBLIC_SHA,
            "Epoch67 parent tracked source/result changed")
    run = qualify.within_local(PARENT_RUN)
    manifest = qualify.regular_file(run / "RUN_MANIFEST.json")
    trajectory = qualify.regular_file(run / "TRAJECTORY_COMPLETE.json")
    candidate_path = qualify.regular_file(run / "epoch05/CANDIDATE.json")
    reload_path = qualify.regular_file(run / "epoch05/EPOCH_RELOAD_VERIFIED.json")
    require(qualify.sha256(manifest) == PARENT_RUN_SHA
            and qualify.sha256(trajectory) == PARENT_TRAJECTORY_SHA
            and qualify.sha256(candidate_path) == PARENT_CANDIDATE_SHA
            and qualify.sha256(reload_path) == PARENT_RELOAD_SHA,
            "Epoch67 parent five-epoch receipt bytes changed")
    records = v2.checkpoint_records(run, PARENT_RUN_SHA, audit)
    require(len(records) == 5 and records[-1]["candidate_sha256"] ==
                PARENT_CANDIDATE_SHA,
            "Epoch67 parent checkpoint ledger is incomplete")
    complete = qualify.json_file(trajectory)
    candidate = qualify.json_file(candidate_path)
    reload = qualify.json_file(reload_path)
    require(complete.get("status") == "five_epoch_checkpoints_complete"
            and complete.get("optimizer_updates") == PARENT_STEP
            and candidate.get("schema") == v2.CANDIDATE_SCHEMA
            and candidate.get("epoch") == 5
            and candidate.get("optimizer_updates") == PARENT_STEP
            and candidate.get("adapter_sha256") == PARENT_ADAPTER_SHA
            and candidate.get("optimizer_sha256") == PARENT_OPTIMIZER_SHA
            and reload.get("schema") == v2.RELOAD_SCHEMA
            and reload.get("status") == "verified"
            and reload.get("candidate_sha256") == PARENT_CANDIDATE_SHA
            and reload.get("candidate_optimizer_updates") == PARENT_STEP
            and reload.get("optimizer_updates") == 0
            and reload.get("adapter_tensor_max_abs") == 0
            and reload.get("fixed_token_logit_max_abs", float("inf")) <= 1e-3,
            "Epoch67 parent terminal adapter/reload differs")
    for field, expected in (("adapter_path", PARENT_ADAPTER_SHA),
                            ("optimizer_path", PARENT_OPTIMIZER_SHA)):
        path = qualify.regular_file(qualify.within_local(Path(candidate[field])))
        require(path.is_relative_to(run / "epoch05")
                and qualify.sha256(path) == expected,
                f"Epoch67 parent {field} changed")
    return candidate


def mixed_epoch(rows: list[dict], epoch: int, audit: dict) -> list[dict]:
    require(epoch in EPOCHS, "Epoch67 shuffle needs global epoch 6 or 7")
    original = [row for row in rows if row["schema"] == qualify.ROW_SCHEMA]
    old = [row for row in rows if row["schema"] == v1.ROW_SCHEMA]
    new = [row for row in rows if row["schema"] == v2.ROW_SCHEMA]
    initial = [row for row in new if row["id"] == v2.DISCOVERY_ID]
    require(len(original) == 136 and len(old) == 60
            and len(new) == 89 and len(initial) == 1
            and audit["updates_per_epoch"] == UPDATES_PER_EPOCH,
            "Epoch67 mixture source count differs")
    order = original + old + new * 2 + initial * 16
    random.Random(SEED + epoch).shuffle(order)
    require(len(order) == UPDATES_PER_EPOCH,
            "Epoch67 optimizer update schedule differs")
    return order


def issue_lease(args, plan: dict) -> dict:
    model_dir = qualify.within_local(args.model_dir)
    identity_path = qualify.regular_file(qualify.within_local(args.identity_manifest))
    require(qualify.sha256(identity_path) == BASE_IDENTITY_SHA256,
            "Epoch67 base identity differs")
    target = qualify.within_local(args.output_dir, must_exist=False)
    require(target.parent == LEASES.resolve(strict=False)
            and target.suffix == ".json"
            and ATTEMPT.fullmatch(target.stem) is not None
            and not target.exists() and not target.is_symlink()
            and type(args.lease_seconds) is int
            and 6000 <= args.lease_seconds <= 86400,
            "Epoch67 lease path or duration differs")
    now = datetime.now(timezone.utc)
    receipt = {"schema": qualify.LEASE_SCHEMA,
               "owner": LEASE_OWNER,
               "protocol_sha256": PROTOCOL_SHA256,
               "model_dir": str(model_dir),
               "identity_manifest_sha256": BASE_IDENTITY_SHA256,
               "issued_utc": now.isoformat(),
               "expires_utc": (now + timedelta(
                   seconds=args.lease_seconds)).isoformat()}
    qualify.write_once(target, receipt)
    return {"status": "issued", "output_dir": str(target),
            "lease_sha256": qualify.sha256(target)}


def checked_lease(path: Path, model_dir: Path) -> dict:
    file = qualify.regular_file(qualify.within_local(path))
    checked = qualify.check_lease(file, model_dir, owner=LEASE_OWNER)
    receipt = qualify.json_file(file)
    require(receipt.get("protocol_sha256") == PROTOCOL_SHA256
            and receipt.get("identity_manifest_sha256") == BASE_IDENTITY_SHA256,
            "Epoch67 lease protocol/model identity differs")
    return checked


def require_lease_horizon(args, seconds: int) -> None:
    checked_lease(args.lease_file, qualify.within_local(args.model_dir))
    lease = qualify.json_file(args.lease_file)
    expires = datetime.fromisoformat(lease["expires_utc"])
    require(expires.tzinfo is not None and expires >
            datetime.now(timezone.utc) + timedelta(seconds=seconds),
            "Epoch67 lease lacks planned wall and transition margin")


def preflight() -> dict:
    return v2.preflight()


@contextmanager
def model_owner(role: str):
    global _MODEL_ACTIVE
    require(role in {"epoch67_pilot_restore", "epoch67_train_epoch",
                     "epoch67_verify_epoch"},
            "Unknown epoch67 model-owner role")
    require(sys.platform == "darwin" and callable(getattr(os, "getuid", None)),
            "Epoch67 model work requires the Apple-silicon Mini")
    claim = {"schema": OWNER_SCHEMA, "role": role,
             "protocol_sha256": PROTOCOL_SHA256,
             "trainer_sha256": qualify.sha256(Path(__file__)),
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
        require(lock.read_bytes() == raw,
                "Epoch67 model owner changed")
        yield claim
    finally:
        require(not _MODEL_ACTIVE,
                "Epoch67 model cleanup unverified; owner retained")
        require(lock.is_file() and not lock.is_symlink()
                and lock.read_bytes() == raw and os.getpid() == claim["pid"],
                "Epoch67 model owner changed; manual review required")
        lock.unlink()


def model_access(owner: dict, args) -> None:
    require(MODEL_LOCK.is_file() and not MODEL_LOCK.is_symlink()
            and MODEL_LOCK.read_bytes() == canonical(owner)
            and owner["pid"] == os.getpid()
            and owner["trainer_sha256"] == qualify.sha256(Path(__file__)),
            "Current process lost exact epoch67 model ownership")
    checked_lease(args.lease_file, qualify.within_local(args.model_dir))
    qualify.check_foreign_workloads()
    require(qualify.sha256(tracked(PROTOCOL_REL)) == PROTOCOL_SHA256
            and qualify.sha256(tracked(v2.PROTOCOL_REL)) == v2.PROTOCOL_SHA256
            and qualify.sha256(tracked(v2.SOURCE_REL)) == SOURCE_SHA256
            and qualify.sha256(Path(v1.__file__)) == V1_TRAINER_SHA
            and qualify.sha256(Path(original_train.__file__)) ==
                ORIGINAL_TRAINER_SHA,
            "Epoch67 training source changed while model loaded")


def identity_gate(args) -> tuple[dict, Path, Path]:
    model_dir = qualify.within_local(args.model_dir)
    identity = qualify.regular_file(qualify.within_local(args.identity_manifest))
    patch = qualify.regular_file(qualify.within_local(args.patch_file))
    tokenizer = qualify.regular_file(qualify.within_local(args.tokenizer_manifest))
    checked_lease(args.lease_file, model_dir)
    value = qualify.validate_identity(identity, model_dir, patch)
    require(value["manifest_sha256"] == BASE_IDENTITY_SHA256
            and value["revision"] ==
                "f8a506500fc92edbc677b9155bf561745b85d942",
            "Epoch67 Qwen4 model identity/revision differs")
    qualify.validate_ple_probe(args.ple_probe)
    require(qualify.sha256(tokenizer) == TOKENIZER_MANIFEST_SHA256,
            "Epoch67 tokenizer manifest differs")
    return value, model_dir, patch


def load_model(args, rows: list[dict], dev: list[dict],
               *, runtime_ready: dict | None = None):
    """Fresh pinned base with the same all-40 shared-block adapter map."""
    global _MODEL_ACTIVE
    import mlx_lm

    identity, model_dir, patch = identity_gate(args)
    runtime = runtime_ready if runtime_ready is not None else \
        v1.prepare_runtime(patch)
    model, tokenizer = mlx_lm.load(str(model_dir), lazy=False)
    _MODEL_ACTIVE = True
    for row in rows + dev:
        qualify.validate_runtime_tokenizer(tokenizer, row)
        action = tokenizer.decode(
            row["input_ids"][row["action_start_token"]:row["eos_position"]],
            skip_special_tokens=False)
        require(action == row["messages"][-1]["content"]
                and json.loads(action) == row["target_action"],
                f"Epoch67 action token span differs: {row['id']}")
    layers, targets, config, static = v1.setup_adapter(model, model_dir)
    require(targets["mapping_sha256"] == TARGET_MAPPING_SHA256
            and targets["layer_count"] == 40
            and targets["expected_module_count"] == 310,
            "Epoch67 all-40 rank-16 target map differs")
    return model, tokenizer, layers, targets, config, static, runtime


def cleanup_model() -> None:
    global _MODEL_ACTIVE
    import mlx.core as mx
    gc.collect()
    mx.clear_cache()
    _MODEL_ACTIVE = False


def output_directory(path: Path, parent: Path, *, create: bool) -> Path:
    target = qualify.within_local(path, must_exist=False)
    require(target.parent == parent.resolve(strict=False)
            and ATTEMPT.fullmatch(target.name) is not None
            and not target.is_symlink(),
            "Epoch67 output must be one fresh private attempt/run")
    if create:
        target.mkdir(parents=True, exist_ok=False)
    else:
        require(target.is_dir(), "Epoch67 output run is missing")
    return target


def run_manifest(audit: dict, pilot_receipt: Path) -> dict:
    eval_profile_sha = qualify.sha256(tracked(EVAL_PROTOCOL_REL))
    require(qualify.sha256(Path(v1.__file__)) == V1_TRAINER_SHA
            and qualify.sha256(Path(original_train.__file__)) ==
                ORIGINAL_TRAINER_SHA,
            "Epoch67 pinned original training helpers changed")
    return {"schema": RUN_SCHEMA, "status": "epoch67_trajectory",
            "protocol_sha256": PROTOCOL_SHA256,
            "source_manifest_sha256": SOURCE_SHA256,
            "dataset_manifest_sha256": DATASET_SHA256,
            "parent_protocol_sha256": v2.PROTOCOL_SHA256,
            "parent_epoch05_candidate_sha256": PARENT_CANDIDATE_SHA,
            "parent_epoch05_adapter_sha256": PARENT_ADAPTER_SHA,
            "parent_epoch05_optimizer_sha256": PARENT_OPTIMIZER_SHA,
            "parent_epoch05_reload_sha256": PARENT_RELOAD_SHA,
            "parent_run_manifest_sha256": PARENT_RUN_SHA,
            "parent_trajectory_sha256": PARENT_TRAJECTORY_SHA,
            "pilot_receipt_sha256": qualify.sha256(pilot_receipt),
            "eval_profile_sha256": eval_profile_sha,
            "model_identity_sha256": BASE_IDENTITY_SHA256,
            "tokenizer_manifest_sha256": TOKENIZER_MANIFEST_SHA256,
            "target_mapping_sha256": TARGET_MAPPING_SHA256,
            "rank": RANK, "target_preset": "shared_block",
            "optimizer": "Adam", "optimizer_initialization":
                "exact_continuation_from_parent_epoch05",
            "learning_rate": LR, "initial_adam_step": PARENT_STEP,
            "epochs": list(EPOCHS), "seed": SEED,
            "train_rows_original": audit["train_rows_original"],
            "train_rows_v1": audit["train_rows_v1"],
            "train_rows_v2_unique": audit["train_rows_v2_unique"],
            "initial_discovery_extra_repeats": 16,
            "updates_per_epoch": UPDATES_PER_EPOCH,
            "max_full_tokens": 1536,
            "trainer_sha256": qualify.sha256(Path(__file__)),
            "v2_trainer_sha256": PARENT_TRAINER_SHA,
            "v1_trainer_sha256": V1_TRAINER_SHA,
            "original_trainer_sha256": ORIGINAL_TRAINER_SHA,
            "memory_policy": "telemetry_only_no_numeric_threshold"}


def _artifact(path: Path, sha256: str, run: Path) -> Path:
    file = qualify.regular_file(qualify.within_local(path))
    require(file.is_relative_to(run) and qualify.sha256(file) == sha256,
            f"Epoch67 checkpoint artifact changed: {file.name}")
    return file


def checkpoint_records(run: Path, manifest_sha: str,
                       audit: dict) -> list[dict]:
    ledger = run / "CHECKPOINTS.jsonl"
    records = read_jsonl(ledger) if ledger.exists() else []
    require(len(records) <= 2, "More than two epoch67 checkpoints")
    for local_index, item in enumerate(records):
        epoch = EPOCHS[local_index]
        expected = run / f"epoch{epoch:02d}/CANDIDATE.json"
        require(Path(item.get("candidate_path", "")) == expected
                and item.get("epoch") == epoch
                and item.get("optimizer_updates") == epoch * UPDATES_PER_EPOCH
                and item.get("candidate_sha256") == qualify.sha256(
                    qualify.regular_file(expected)),
                "Epoch67 checkpoint ledger changed")
        candidate = qualify.json_file(expected)
        require(candidate.get("schema") == CANDIDATE_SCHEMA
                and candidate.get("status") == "complete"
                and candidate.get("candidate_role") == "epoch67_monitor"
                and candidate.get("epoch") == epoch
                and candidate.get("optimizer_updates") ==
                    epoch * UPDATES_PER_EPOCH
                and candidate.get("updates_per_epoch") == UPDATES_PER_EPOCH
                and candidate.get("run_manifest_sha256") == manifest_sha
                and candidate.get("protocol_sha256") == PROTOCOL_SHA256
                and candidate.get("source_manifest_sha256") == SOURCE_SHA256
                and candidate.get("dataset_manifest_sha256") == DATASET_SHA256
                and candidate.get("model_identity_sha256") == BASE_IDENTITY_SHA256
                and candidate.get("target_mapping_sha256") == TARGET_MAPPING_SHA256
                and candidate.get("parent_epoch05_candidate_sha256") ==
                    PARENT_CANDIDATE_SHA
                and candidate.get("rank") == RANK
                and candidate.get("target_preset") == "shared_block"
                and candidate.get("optimizer_initialization") ==
                    "exact_continuation_from_parent_epoch05",
                "Epoch67 candidate source or optimizer step differs")
        for field, sha_field in (
            ("adapter_path", "adapter_sha256"),
            ("optimizer_path", "optimizer_sha256"),
            ("logit_reference_path", "logit_reference_sha256"),
            ("dev_rows_path", "dev_rows_sha256"),
            ("dev_summary_path", "dev_summary_sha256"),
        ):
            _artifact(Path(candidate[field]), candidate[sha_field], run)
        config = qualify.regular_file(expected.parent / "adapters/adapter_config.json")
        require(qualify.sha256(config) == candidate["adapter_config_sha256"],
                "Epoch67 adapter config changed")
    for future in EPOCHS[len(records):]:
        require(not (run / f"epoch{future:02d}").exists(),
                "Partial epoch67 checkpoint needs review before resume")
    return records


def verify_pilot(path: Path, audit: dict) -> dict:
    file = qualify.regular_file(qualify.within_local(path))
    require(file.name == "PARENT_RESTORE_VERIFIED.json"
            and file.parent.parent == PILOTS.resolve(strict=True),
            "Epoch67 parent pilot path differs")
    value = qualify.json_file(file)
    require(value.get("schema") == PILOT_SCHEMA
            and value.get("status") == "verified"
            and value.get("optimizer_updates") == 0
            and value.get("protocol_sha256") == PROTOCOL_SHA256
            and value.get("parent_candidate_sha256") == PARENT_CANDIDATE_SHA
            and value.get("parent_adapter_sha256") == PARENT_ADAPTER_SHA
            and value.get("parent_optimizer_sha256") == PARENT_OPTIMIZER_SHA
            and value.get("source_manifest_sha256") == SOURCE_SHA256
            and value.get("dataset_manifest_sha256") == DATASET_SHA256
            and value.get("adapter_values_exact") is True
            and value.get("adam_state_exact") is True
            and value.get("adam_step") == PARENT_STEP
            and value.get("inference_reload", {}).get(
                "adapter_tensor_max_abs") == 0
            and value.get("inference_reload", {}).get(
                "optimizer_updates_after_reload") == 0
            and value.get("inference_reload", {}).get(
                "fixed_token_logit_max_abs", float("inf")) <= 1e-3
            and value.get("fixed_token_logit_max_abs", float("inf")) <= 1e-3,
            "Epoch67 parent adapter/Adam restore pilot differs")
    return value


def verify_monitor_summary(path: Path, *, arm: str,
                           candidate_sha: str | None,
                           run_manifest_sha: str | None) -> dict:
    name = "base" if arm == "qwen4_base" else arm.removeprefix("qwen4_r5_")
    expected = MONITOR_ROOT / name / "SUMMARY.json"
    file = qualify.regular_file(qualify.within_local(path))
    require(file == expected.resolve(strict=True),
            "Epoch67 monitor summary path differs")
    result = qualify.json_file(file)
    seeds = list(DEV_SEEDS)
    profile_sha = qualify.sha256(tracked(EVAL_PROTOCOL_REL))
    require(result.get("schema") == EVAL_SUMMARY_SCHEMA
            and result.get("profile_id") == EVAL_PROFILE_ID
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
            "Epoch67 monitor identity or denominator differs")
    paths = result.get("case_audit_path_by_seed")
    hashes = result.get("case_audit_sha256")
    require(isinstance(paths, dict) and isinstance(hashes, dict)
            and set(paths) == set(hashes) == set(map(str, seeds)),
            "Epoch67 monitor lacks three replay-audited files")
    for seed in map(str, seeds):
        path = qualify.regular_file(qualify.within_local(Path(paths[seed])))
        require(path.is_relative_to(file.parent)
                and qualify.sha256(path) == hashes[seed],
                f"Epoch67 monitor audit changed for seed {seed}")
        audit = qualify.json_file(path)
        require(audit.get("schema") ==
                    "research5.qwen4-game-ops-compact-v2-epoch67-game-audit.v1"
                and audit.get("phase") == "monitor"
                and audit.get("arm") == arm
                and str(audit.get("seed")) == seed
                and (audit.get("integrity_status") == "verified"
                     and audit.get("evidence_status") == "audited_complete"
                     and audit.get("replay_passed") is True
                     or audit.get("integrity_status") ==
                        "watchdog_verified_no_complete_worker"
                     and audit.get("evidence_status") == "incomplete"
                     and audit.get("survival_hours") is None),
                f"Epoch67 monitor audit integrity differs for seed {seed}")
    return {"summary_sha256": qualify.sha256(file),
            "profile_sha256": profile_sha,
            "case_audit_sha256": hashes}


def pilot_restore(args, rows: list[dict], dev: list[dict], audit: dict) -> dict:
    """A new PID proves parent Adam step 1950 before any extension update."""
    global _MODEL_ACTIVE
    parent = parent_candidate(audit)
    output = output_directory(args.output_dir, PILOTS, create=True)
    receipt_path = output / "PARENT_RESTORE_VERIFIED.json"
    with model_owner("epoch67_pilot_restore") as owner:
        before = preflight()
        require_lease_horizon(args, 6000)
        model_access(owner, args)
        model = tokenizer = layers = optimizer = None
        try:
            import mlx.optimizers as optim

            identity, model_dir, patch = identity_gate(args)
            runtime = v1.prepare_runtime(patch)
            tensor = qualify.regular_file(Path(parent["adapter_path"]))
            reference = qualify.regular_file(Path(
                parent["logit_reference_path"]))
            inference_parity = v2.fresh_reload_adapter(
                model_dir, tensor.parent, tensor, reference,
                dev[0]["input_ids"])
            require(inference_parity["adapter_tensor_max_abs"] == 0
                    and inference_parity["fixed_token_logit_max_abs"] <= 1e-3
                    and inference_parity["optimizer_updates_after_reload"] == 0,
                    "Epoch67 parent inference adapter reload differs")
            model_access(owner, args)
            model, tokenizer, layers, targets, config, static, _ = load_model(
                args, rows, dev, runtime_ready=runtime)
            optimizer = optim.Adam(learning_rate=LR)
            restored = original_train.restore_epoch(
                model, optimizer, parent, dev[0])
            require(restored["adapter_values_exact"] is True
                    and restored["adam_state_exact"] is True
                    and restored["adam_step"] == PARENT_STEP
                    and restored["fixed_token_logit_max_abs"] <= 1e-3,
                    "Epoch67 parent adapter/Adam/logits restoration differs")
            model_access(owner, args)
            receipt = {"schema": PILOT_SCHEMA, "status": "verified",
                       "optimizer_updates": 0,
                       "protocol_sha256": PROTOCOL_SHA256,
                       "source_manifest_sha256": SOURCE_SHA256,
                       "dataset_manifest_sha256": DATASET_SHA256,
                       "parent_candidate_sha256": PARENT_CANDIDATE_SHA,
                       "parent_adapter_sha256": PARENT_ADAPTER_SHA,
                       "parent_optimizer_sha256": PARENT_OPTIMIZER_SHA,
                       "target_mapping_sha256": TARGET_MAPPING_SHA256,
                       "inference_reload": inference_parity,
                       **restored, "runtime": runtime,
                       "static_memory_estimate": static,
                       "preflight": before,
                       "finished_utc": qualify.utc()}
            qualify.write_once(receipt_path, receipt)
            return receipt
        finally:
            model = tokenizer = layers = optimizer = None
            gc.collect()
            if _MODEL_ACTIVE:
                cleanup_model()


def save_epoch(model, optimizer, run: Path, epoch: int,
               config: dict, dev_rows: list[dict], dev_scores: list[dict],
               dev_summary: dict, audit: dict, manifest_sha: str) -> dict:
    import mlx.core as mx
    from mlx.utils import tree_flatten

    folder = run / f"epoch{epoch:02d}"
    folder.mkdir(exist_ok=False)
    tensor, adapter_config = v1.save_adapter(
        model, folder / "adapters", config,
        "Research5 compact-v2 exact Adam continuation epoch 6/7")
    reference = folder / "LOGIT_REFERENCE.safetensors"
    mx.save_safetensors(str(reference),
        {"final_logits": v1.fixed_logits(model, dev_rows[0]["input_ids"])})
    trainable = set(dict(tree_flatten(model.trainable_parameters())))
    state = tree_flatten(optimizer.state, destination={})
    mx.eval(optimizer.state)
    original_train.validate_adam_state_metadata(
        state, trainable, epoch * UPDATES_PER_EPOCH)
    optimizer_path = folder / "optimizer.safetensors"
    mx.save_safetensors(str(optimizer_path), state)
    dev_path = folder / "DEV_ROWS.jsonl"
    with dev_path.open("xb") as output:
        for row in dev_scores:
            output.write(canonical(row))
    summary_path = folder / "DEV_SUMMARY.json"
    qualify.write_once(summary_path, dev_summary)
    candidate = {"schema": CANDIDATE_SCHEMA, "status": "complete",
                 "candidate_role": "epoch67_monitor",
                 "epoch": epoch,
                 "optimizer_updates": epoch * UPDATES_PER_EPOCH,
                 "updates_per_epoch": UPDATES_PER_EPOCH,
                 "optimizer_initialization":
                    "exact_continuation_from_parent_epoch05",
                 "rank": RANK, "target_preset": "shared_block",
                 "run_manifest_sha256": manifest_sha,
                 "protocol_sha256": PROTOCOL_SHA256,
                 "source_manifest_sha256": SOURCE_SHA256,
                 "dataset_manifest_sha256": DATASET_SHA256,
                 "parent_epoch05_candidate_sha256": PARENT_CANDIDATE_SHA,
                 "parent_epoch05_adapter_sha256": PARENT_ADAPTER_SHA,
                 "parent_epoch05_optimizer_sha256": PARENT_OPTIMIZER_SHA,
                 "model_identity_sha256": BASE_IDENTITY_SHA256,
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
                 "development_rows": dev_scores,
                 "development_summary": dev_summary}
    qualify.write_once(folder / "CANDIDATE.json", candidate)
    return candidate


def train_epoch(args, rows: list[dict], dev: list[dict], audit: dict) -> dict:
    global _MODEL_ACTIVE
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    parent = parent_candidate(audit)
    pilot_file = qualify.regular_file(qualify.within_local(args.pilot_receipt))
    verify_pilot(pilot_file, audit)
    epoch = args.epoch
    require(epoch in EPOCHS, "Train-epoch needs global epoch 6 or 7")
    run = output_directory(args.output_dir, RUNS, create=(epoch == 6))
    attempt = run / f"attempt_epoch{epoch:02d}"
    require(not attempt.exists() and not attempt.is_symlink(),
            "Epoch67 training attempt already exists")
    attempt.mkdir(exist_ok=False)
    with model_owner("epoch67_train_epoch") as owner:
        before = preflight()
        require_lease_horizon(args, WALL_SECONDS + 900)
        model_access(owner, args)
        expected_manifest = run_manifest(audit, pilot_file)
        manifest_path = run / "RUN_MANIFEST.json"
        if epoch == 6:
            qualify.write_once(manifest_path, expected_manifest)
            qualify.write_once(run / "DATASET_AUDIT.json", audit)
        else:
            require(qualify.json_file(qualify.regular_file(manifest_path)) ==
                        expected_manifest
                    and qualify.json_file(run / "DATASET_AUDIT.json") == audit,
                    "Epoch67 resumed run source/dataset changed")
        manifest_sha = qualify.sha256(manifest_path)
        checkpoints = checkpoint_records(run, manifest_sha, audit)
        require(len(checkpoints) == epoch - 6,
                "Epoch67 must train only the next global epoch")
        if epoch == 7:
            prior_path = run / "epoch06/EPOCH_RELOAD_VERIFIED.json"
            prior = qualify.json_file(qualify.regular_file(prior_path))
            prior_candidate = qualify.json_file(
                run / "epoch06/CANDIDATE.json")
            require(prior.get("schema") == RELOAD_SCHEMA
                    and prior.get("status") == "verified"
                    and prior.get("epoch") == 6
                    and prior.get("optimizer_updates") == 0
                    and prior.get("candidate_optimizer_updates") == 2340
                    and prior.get("candidate_sha256") ==
                        checkpoints[0]["candidate_sha256"]
                    and prior.get("adapter_sha256") ==
                        prior_candidate["adapter_sha256"]
                    and prior.get("run_manifest_sha256") == manifest_sha
                    and prior.get("protocol_sha256") == PROTOCOL_SHA256
                    and prior.get("adapter_values_exact") is True
                    and prior.get("adam_state_exact") is True
                    and prior.get("adam_step") == 2340
                    and prior.get("adapter_tensor_max_abs") == 0
                    and prior.get("fixed_token_logit_max_abs",
                                  float("inf")) <= 1e-3,
                    "Epoch6 exact adapter/Adam zero-update reload missing")
            require(args.previous_monitor_receipt is not None
                    and args.monitor_base_receipt is not None
                    and args.monitor_parent_receipt is not None,
                    "Epoch7 needs base, epoch5 and epoch6 three-case monitors")
            previous = verify_monitor_summary(
                args.previous_monitor_receipt, arm="qwen4_r5_epoch06",
                candidate_sha=checkpoints[0]["candidate_sha256"],
                run_manifest_sha=manifest_sha)
            base = verify_monitor_summary(
                args.monitor_base_receipt, arm="qwen4_base",
                candidate_sha=None, run_manifest_sha=None)
            anchor = verify_monitor_summary(
                args.monitor_parent_receipt, arm="qwen4_r5_epoch05",
                candidate_sha=PARENT_CANDIDATE_SHA,
                run_manifest_sha=PARENT_RUN_SHA)
        else:
            require(args.previous_monitor_receipt is None
                    and args.monitor_base_receipt is None
                    and args.monitor_parent_receipt is None,
                    "Epoch6 must not consume extension monitor outcomes")
            previous = base = anchor = None
        qualify.write_once(attempt / "ATTEMPT.json", {
            "schema": "research5.qwen4-game-operations-compact-v2-epoch67-attempt.v1",
            "status": "started", "epoch": epoch,
            "run_manifest_sha256": manifest_sha,
            "lease_sha256": qualify.sha256(args.lease_file),
            "previous_monitor_summary_sha256":
                previous["summary_sha256"] if previous else None,
            "monitor_base_summary_sha256":
                base["summary_sha256"] if base else None,
            "monitor_parent_summary_sha256":
                anchor["summary_sha256"] if anchor else None,
            "parent_pid": os.getpid(), "started_utc": qualify.utc(),
            "memory_telemetry_only": before["memory_telemetry_only"]})
        model = tokenizer = optimizer = layers = restore = None
        value_grad = loss = grads = None
        try:
            model, tokenizer, layers, targets, config, static, runtime = \
                load_model(args, rows, dev)
            restore = qualify.enable_gradient_checkpointing(
                layers, ple_patch=True)
            optimizer = optim.Adam(learning_rate=LR)
            predecessor = (parent if epoch == 6 else qualify.json_file(
                run / "epoch06/CANDIDATE.json"))
            restored = original_train.restore_epoch(
                model, optimizer, predecessor, dev[0])
            require(restored["adapter_values_exact"] is True
                    and restored["adam_state_exact"] is True
                    and restored["adam_step"] == (epoch-1) * UPDATES_PER_EPOCH
                    and restored["fixed_token_logit_max_abs"] <= 1e-3,
                    "Epoch67 predecessor adapter/Adam/logits differ")
            qualify.write_once(attempt / "RESTORE_VERIFIED.json", restored)
            value_grad = nn.value_and_grad(model, v1.full_head_loss)
            started = time.perf_counter()
            updates = (epoch - 1) * UPDATES_PER_EPOCH
            model.train()
            progress = attempt / "UPDATES.jsonl"
            for row in mixed_epoch(rows, epoch, audit):
                model_access(owner, args)
                require(time.perf_counter() - started <= WALL_SECONDS,
                        "Epoch67 train-epoch exceeded fixed wall cap")
                loss, grads = value_grad(model, row["input_ids"],
                                         row["prompt_tokens"])
                mx.eval(loss, grads)
                value = float(loss.item())
                require(math.isfinite(value),
                        f"Nonfinite epoch67 loss at update {updates+1}")
                model_access(owner, args)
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
            require(updates == epoch * UPDATES_PER_EPOCH,
                    "Epoch67 optimizer update count differs")
            model_access(owner, args)
            scored, summary = v2._score_dev(
                model, dev, lambda: model_access(owner, args))
            model.eval()
            candidate = save_epoch(model, optimizer, run, epoch,
                config, dev, scored, summary, audit, manifest_sha)
            candidate_path = run / f"epoch{epoch:02d}/CANDIDATE.json"
            append_jsonl(run / "CHECKPOINTS.jsonl", {
                "epoch": epoch, "optimizer_updates": updates,
                "candidate_path": str(candidate_path),
                "candidate_sha256": qualify.sha256(candidate_path)})
            if epoch == 7:
                complete = checkpoint_records(run, manifest_sha, audit)
                require(len(complete) == 2,
                        "Epoch67 two-checkpoint ledger incomplete")
                qualify.write_once(run / "TRAJECTORY_COMPLETE.json", {
                    "schema": "research5.qwen4-game-operations-compact-v2-epoch67-trajectory.v1",
                    "status": "two_extension_checkpoints_complete",
                    "optimizer_updates": updates,
                    "updates_per_epoch": UPDATES_PER_EPOCH,
                    "run_manifest_sha256": manifest_sha,
                    "checkpoint_ledger_sha256": qualify.sha256(
                        run / "CHECKPOINTS.jsonl"),
                    "candidate_sha256_by_epoch": {
                        str(item["epoch"]): item["candidate_sha256"]
                        for item in complete},
                    "game_monitor_results_not_included": True,
                    "finished_utc": qualify.utc()})
            result = {
                "schema": "research5.qwen4-game-operations-compact-v2-epoch67-stage.v1",
                "status": "epoch_complete_pending_reload_and_game",
                "epoch": epoch, "optimizer_updates": updates,
                "updates_per_epoch": UPDATES_PER_EPOCH,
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
            gc.collect()
            if _MODEL_ACTIVE:
                cleanup_model()


def verify_epoch(args, rows: list[dict], dev: list[dict], audit: dict) -> dict:
    """Fresh PID checks inference reload, then separate exact Adam restore."""
    global _MODEL_ACTIVE
    import mlx.optimizers as optim

    parent_candidate(audit)
    pilot_file = qualify.regular_file(qualify.within_local(args.pilot_receipt))
    verify_pilot(pilot_file, audit)
    epoch = args.epoch
    run = output_directory(args.output_dir, RUNS, create=False)
    manifest_path = qualify.regular_file(run / "RUN_MANIFEST.json")
    require(qualify.json_file(manifest_path) == run_manifest(audit, pilot_file),
            "Epoch67 verification source/run manifest changed")
    manifest_sha = qualify.sha256(manifest_path)
    checkpoints = checkpoint_records(run, manifest_sha, audit)
    require(epoch in EPOCHS[:len(checkpoints)],
            "Epoch67 verification needs a completed candidate")
    folder = run / f"epoch{epoch:02d}"
    target = folder / "EPOCH_RELOAD_VERIFIED.json"
    require(not target.exists() and not target.is_symlink(),
            "Epoch67 checkpoint already has a reload receipt")
    candidate_path = folder / "CANDIDATE.json"
    candidate = qualify.json_file(candidate_path)
    with model_owner("epoch67_verify_epoch") as owner:
        before = preflight()
        require_lease_horizon(args, 6000)
        model_access(owner, args)
        identity, model_dir, patch = identity_gate(args)
        runtime = v1.prepare_runtime(patch)
        model = tokenizer = layers = optimizer = None
        try:
            tensor_path = qualify.regular_file(Path(candidate["adapter_path"]))
            reference = qualify.regular_file(Path(
                candidate["logit_reference_path"]))
            inference_parity = v2.fresh_reload_adapter(
                model_dir, folder / "adapters", tensor_path,
                reference, dev[0]["input_ids"])
            require(inference_parity["adapter_tensor_max_abs"] == 0
                    and inference_parity["fixed_token_logit_max_abs"] <= 1e-3
                    and inference_parity["optimizer_updates_after_reload"] == 0,
                    "Epoch67 fresh inference adapter reload differs")
            model_access(owner, args)
            model, tokenizer, layers, targets, config, static, _ = load_model(
                args, rows, dev, runtime_ready=runtime)
            optimizer = optim.Adam(learning_rate=LR)
            restored = original_train.restore_epoch(
                model, optimizer, candidate, dev[0])
            require(restored["adapter_values_exact"] is True
                    and restored["adam_state_exact"] is True
                    and restored["adam_step"] == epoch * UPDATES_PER_EPOCH
                    and restored["fixed_token_logit_max_abs"] <= 1e-3,
                    "Epoch67 fresh Adam/adapter/logit reload differs")
            model_access(owner, args)
            receipt = {"schema": RELOAD_SCHEMA, "status": "verified",
                       "epoch": epoch,
                       "candidate_optimizer_updates":
                           candidate["optimizer_updates"],
                       "optimizer_updates": 0,
                       "protocol_sha256": PROTOCOL_SHA256,
                       "source_manifest_sha256": SOURCE_SHA256,
                       "dataset_manifest_sha256": DATASET_SHA256,
                       "parent_epoch05_candidate_sha256": PARENT_CANDIDATE_SHA,
                       "model_identity_sha256": BASE_IDENTITY_SHA256,
                       "run_manifest_sha256": manifest_sha,
                       "candidate_sha256": qualify.sha256(candidate_path),
                       "adapter_sha256": candidate["adapter_sha256"],
                       "adapter_tensor_max_abs":
                           inference_parity["adapter_tensor_max_abs"],
                       "fixed_token_logit_max_abs":
                           max(inference_parity["fixed_token_logit_max_abs"],
                               restored["fixed_token_logit_max_abs"]),
                       "adapter_values_exact": True,
                       "adam_state_exact": True,
                       "adam_step": restored["adam_step"],
                       "inference_reload": inference_parity,
                       "optimizer_reload": restored,
                       "runtime": runtime, "preflight": before,
                       "finished_utc": qualify.utc()}
            qualify.write_once(target, receipt)
            return receipt
        finally:
            model = tokenizer = layers = optimizer = None
            gc.collect()
            if _MODEL_ACTIVE:
                cleanup_model()


def audit_only(args, plan: dict, rows: list[dict], dev: list[dict],
               audit: dict) -> dict:
    parent_candidate(audit)
    first = mixed_epoch(rows, 6, audit)
    second = mixed_epoch(rows, 7, audit)
    require(len(first) == len(second) == UPDATES_PER_EPOCH,
            "Epoch67 model-free shuffle count differs")
    output = output_directory(args.output_dir, PRIVATE / "audits", create=True)
    receipt = {"schema": "research5.qwen4-game-operations-compact-v2-epoch67-audit.v1",
               "status": "passed_no_model_load",
               "protocol_sha256": PROTOCOL_SHA256,
               "source_manifest_sha256": SOURCE_SHA256,
               "dataset_manifest_sha256": DATASET_SHA256,
               "parent_candidate_sha256": PARENT_CANDIDATE_SHA,
               "parent_optimizer_sha256": PARENT_OPTIMIZER_SHA,
               "parent_adam_step": PARENT_STEP,
               "updates_per_epoch": UPDATES_PER_EPOCH,
               "mixed_order_sha256": {
                   str(epoch): hashlib.sha256(canonical(
                       [row["id"] for row in ordered])).hexdigest()
                   for epoch, ordered in ((6, first), (7, second))},
               "train_rows": len(rows), "dev_rows": len(dev),
               "max_row_tokens": audit["max_row_tokens"],
               "memory_policy": "telemetry_only_no_numeric_threshold",
               "model_calls": 0,
               "created_utc": qualify.utc()}
    qualify.write_once(output / "AUDIT.json", receipt)
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("audit", "issue-lease",
                                         "pilot-restore", "train-epoch",
                                         "verify-epoch"))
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
    parser.add_argument("--monitor-parent-receipt", type=Path)
    args = parser.parse_args(argv)
    try:
        plan = load_protocol(args.protocol_sha256)
        require(args.output_dir is not None,
                "Epoch67 needs a private output directory")
        if args.mode == "issue-lease":
            require(args.model_dir is not None
                    and args.identity_manifest is not None,
                    "Epoch67 lease needs pinned model/identity")
            result = issue_lease(args, plan)
        else:
            require(all(getattr(args, name) is not None for name in
                        ("v2_dataset_dir", "v1_dataset_dir",
                         "original_dataset_dir", "tokenizer_manifest")),
                    "Epoch67 modes need all three sealed datasets")
            rows, dev, audit = load_rows(args, plan)
            if args.mode == "audit":
                result = audit_only(args, plan, rows, dev, audit)
            else:
                require(all(getattr(args, name) is not None for name in
                            ("model_dir", "identity_manifest", "patch_file",
                             "ple_probe", "lease_file")),
                        "Epoch67 model stage needs pinned model and fresh lease")
                if args.mode == "pilot-restore":
                    require(args.epoch is None and args.pilot_receipt is None,
                            "Epoch67 pilot-restore does not train")
                    result = pilot_restore(args, rows, dev, audit)
                elif args.mode == "train-epoch":
                    require(args.pilot_receipt is not None
                            and args.epoch in EPOCHS,
                            "Epoch67 training needs parent pilot and epoch 6/7")
                    result = train_epoch(args, rows, dev, audit)
                else:
                    require(args.mode == "verify-epoch"
                            and args.pilot_receipt is not None
                            and args.epoch in EPOCHS,
                            "Epoch67 reload needs parent pilot and epoch 6/7")
                    result = verify_epoch(args, rows, dev, audit)
        print(json.dumps({"status": result.get("status"),
                          "schema": result.get("schema"),
                          "epoch": result.get("epoch"),
                          "output_dir": str(args.output_dir)}, sort_keys=True))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "failed",
                          "error_type": type(exc).__name__,
                          "error": str(exc)[:300]}, sort_keys=True),
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
