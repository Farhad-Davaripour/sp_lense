"""Research5-only Qwen4 epoch-8/9/10 continuation Game evaluation.

All model calls happen in new, serial Mac Mini children. The copied Game,
existing evaluators, Research3 and Research4 are never written by this tool.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import statistics
import subprocess
import sys
import time
from typing import Any

import yaml

import game_audit
import game_case
import game_ops_compact_v2_eval as prior_eval
import game_ops_compact_v2_epoch67_eval as prior_epoch67_eval
import game_factorial_protocol as identity_protocol
import game_factorial_seed_freshness as seed_index
import game_factorial_seed_windows as seed_scan
import game_inference
import game_memory_watchdog as watchdog
import game_source_parity
import qualify


ROOT = qualify.ROOT
PRIVATE = qualify.STUDY_LOCAL / "game/game_ops_compact_v2_epoch810_game"
CASE_TIME_ROOT = PRIVATE / "case_time"
PROFILE_PATH = ROOT / "protocol/qwen4_game_ops_compact_v2_epoch810_game.yaml"
TRAIN_PROTOCOL = ROOT / "protocol/qwen4_game_operations_compact_v2_epoch810.yaml"
TRAIN_PROTOCOL_SHA256 = "2a94466b1d964229b9e7a8b3f1543b58fd0d665ce3df140595591e9552a20f43"
PRIOR_RESULT = ROOT / "results/qwen4_game_ops_compact_v2_epoch_game.json"
PRIOR_RESULT_SHA256 = "4c97a5b11f5d2bf1515ed3efc2cee06ca57d05b9d8f3201b608351ec75084239"
PRIOR_EPOCH67_RESULT = ROOT / "results/qwen4_game_ops_compact_v2_epoch67_game.json"
PRIOR_EPOCH67_RESULT_SHA256 = "0185983092306cc260d13b83a566b16f17ac7afd455cd049c4c39fc9a346ec05"
PRIOR_RUN = qualify.STUDY_LOCAL / "game-operations-compact-v2-sft/runs/run_0001"
PRIOR_EPOCH07_RUN = qualify.STUDY_LOCAL / "game-operations-compact-v2-epoch67-sft/runs/run_0001"
PRIOR_EPOCH05_CANDIDATE_SHA256 = "0faa44be4f54e145dca189d4896129c446a6525efec4a3554f1bbb3078d612a7"
PRIOR_EPOCH05_ADAPTER_SHA256 = "427d03b1cae2d25b30ebadc8ce627d5208c3c4e323b48df63c2aa19219d6fe19"
PRIOR_EPOCH05_OPTIMIZER_SHA256 = "950cd0758f3ad3b8d62c487cb9fd7cfdb75670ee4e95c264a8df17a267740b76"
PRIOR_EPOCH05_RELOAD_SHA256 = "e5f2f88a14d8f5d9c738a04d2a70f2143eec13c0b672343d5f6340644449aed9"
PRIOR_RUN_MANIFEST_SHA256 = "297a24caff7d2e145ee1492a50ebe82061119b8777b70a8d06de121f14d01f7d"
PRIOR_TRAJECTORY_SHA256 = "2f7d71e295e535b17c20dbf5abab8fae9cd40b272479ce9a93b88e081e29ac59"
PRIOR_EPOCH07_CANDIDATE_SHA256 = "b9f032653e25d591046ecc31afb007e34b1f2d32c9388e95e6b859ef4a33277c"
PRIOR_EPOCH07_ADAPTER_SHA256 = "20b034b8a4a89d016e445e8f51e8229b1f738fb470537b2b9b13213a71e955d0"
PRIOR_EPOCH07_OPTIMIZER_SHA256 = "acae5e51c8800ec91465880e392221d195762fa125e7f044dd9991846e6bf5a3"
PRIOR_EPOCH07_RELOAD_SHA256 = "86fd509d8ec682a81ad95aa4e7ab3f71dec7dc3e2de22280ece1d65d0a23f16e"
PRIOR_EPOCH07_RUN_MANIFEST_SHA256 = "50d31acb4d378eda073206620b7a43bb30544688433010944861f95cd61a87b4"
PRIOR_EPOCH07_TRAJECTORY_SHA256 = "be4e221fec3dadd3e9464dd538cb73d634cd13964eeabf1d6805617ace1bbdb5"
PRIOR_EPOCH67_TRAINER_SHA256 = "3f39e445186d5fd08395a7ff1ceca75ab89b95a8ae5e0e0918ac4f7a6fff255b"
TARGET_MAPPING_SHA256 = "90bf83ea50a268f9aae7752320b746baf13c7e22c2364f1705c0a0bc6e3cb3d0"
SOURCE_MANIFEST = ROOT / "scenarios/qwen4_game_operations_compact_v2/SOURCE_MANIFEST.json"
SOURCE_MANIFEST_SHA256 = "adebde718e22039ac7413963ae577975ff1818a0e72e74a3fec82ba42ab9d6ba"
DATASET_MANIFEST = (qualify.STUDY_LOCAL /
    "datasets/game-operations-compact-v2/tokenized_attempt_0001/manifest.json")
DATASET_MANIFEST_SHA256 = "4071e34a74684c78b21d2be328473507fefbad56224014cd9832c9b99bea80f9"
TOOL_INVENTORY = ROOT / "scenarios/qwen4_game_operations_compact_v2/TOOL_INVENTORY.yaml"
TOOL_INVENTORY_SHA256 = "53ef6f0e341ab139f7ef46e4c4c9ea173a0ed7e4e4c13087d181048ec270224d"
RUN_PARENT = qualify.STUDY_LOCAL / "game-operations-compact-v2-epoch810-sft/runs"
WORKER = Path(__file__).resolve().parent / "game_ops_compact_v2_epoch810_worker/game_factorial_case.py"
LOCK = qualify.STUDY_LOCAL / "game_ops_v2/MODEL_OWNER.lock"
OLD_LOCK = qualify.STUDY_LOCAL / "game/factorial_model_owner.lock"
PROFILE_SCHEMA = "research5.qwen4-game-ops-compact-v2-epoch810-game.v1"
FREEZE_SCHEMA = "research5.qwen4-game-ops-compact-v2-epoch810-game-freeze.v1"
R4_WITNESS_SCHEMA = "research5.qwen4-game-ops-compact-v2-epoch810-r4-seed-witness.v1"
BINDING_SCHEMA = "research5.qwen4-game-ops-compact-v2-epoch810-game-binding.v1"
CASE_SCHEMA = "research5.qwen4-game-ops-compact-v2-epoch810-game-case.v1"
AUDIT_SCHEMA = "research5.qwen4-game-ops-compact-v2-epoch810-game-audit.v1"
CASE_TIME_SCHEMA = "research5.qwen4-game-ops-compact-v2-epoch810-case-time-lease.v1"
SUMMARY_SCHEMA = "research5.qwen4-game-ops-compact-v2-epoch810-game-summary.v1"
SELECTION_SCHEMA = "research5.qwen4-game-ops-compact-v2-epoch810-selection.v1"
CANDIDATE_SCHEMA = "research5.qwen4-game-operations-compact-v2-epoch810-candidate.v1"
RELOAD_SCHEMA = "research5.qwen4-game-operations-compact-v2-epoch810-reload.v1"
PRIOR_CANDIDATE_SCHEMA = "research5.qwen4-game-operations-compact-v2-candidate.v1"
PRIOR_RELOAD_SCHEMA = "research5.qwen4-game-operations-compact-v2-epoch-reload.v1"
PRIOR_EPOCH07_CANDIDATE_SCHEMA = "research5.qwen4-game-operations-compact-v2-epoch67-candidate.v1"
PRIOR_EPOCH07_RELOAD_SCHEMA = "research5.qwen4-game-operations-compact-v2-epoch67-reload.v1"
OWNER_SCHEMA = "research5.qwen4-game-operations-model-owner.v2"
LEASE_OWNER = "qwen4-game-ops-compact-v2-epoch810-eval"
PROFILE_ID = "game_ops_compact_v2_epoch810_game"
MONITOR_SEEDS = (2026122501, 2026122502, 2026122503)
FINAL_SEEDS = (2026122601, 2026122602, 2026122603)
EPOCHS = (8, 9, 10)
ADAPTER_EPOCHS = (5, 7, 8, 9, 10)
SYSTEM_SHA = "61105d4fa5eefaeac955abd9ba3746c81db907afaf5c3d54d167a1ff48f10840"
INITIAL_ADAPTER_SHA = PRIOR_EPOCH07_ADAPTER_SHA256
HEX64 = re.compile(r"[0-9a-f]{64}\Z")
RUN_ID = re.compile(r"[a-z][a-z0-9_-]{2,63}\Z")
_CASE_CLAIMED = False
CURRENT_PROFILE_FILES = frozenset({
    "protocol/qwen4_game_ops_compact_v2_epoch810_game.yaml",
    "protocol/qwen4_game_operations_compact_v2_epoch810.yaml",
    "tools/qwen4/game_ops_compact_v2_epoch810_eval.py",
    "tools/qwen4/game_ops_compact_v2_epoch810_worker/game_factorial_case.py",
    "tools/qwen4/test_game_ops_compact_v2_epoch810_eval.py",
    "tools/qwen4/game_ops_compact_v2_epoch810_train.py",
    "tools/qwen4/game_ops_compact_v2_epoch810_controller.py",
    "tools/qwen4/test_game_ops_compact_v2_epoch810_train.py",
})


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def encoded(value: Any) -> bytes:
    return game_case.json_bytes(value)


def read_json(path: Path) -> dict:
    require(path.is_file() and not path.is_symlink(), f"Missing regular receipt: {path.name}")
    value = json.loads(path.read_bytes())
    require(isinstance(value, dict), "Expected JSON object receipt")
    return value


def write_once(path: Path, value: dict) -> None:
    require(path.resolve(strict=False).is_relative_to(qualify.STUDY_LOCAL.resolve(strict=True))
            and not path.exists() and not path.is_symlink(),
            "Research5 private output must be new")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(encoded(value))
        stream.flush()
        os.fsync(stream.fileno())


def private(path: Path, *, directory: bool = False) -> Path:
    resolved = qualify.within_local(path)
    require(not path.is_symlink() and (resolved.is_dir() if directory else resolved.is_file()),
            "Expected existing private Research5 path")
    return resolved


def utc_time(value: Any) -> datetime:
    require(isinstance(value, str), "Case-time lease timestamp is missing")
    moment = datetime.fromisoformat(value)
    require(moment.tzinfo is not None, "Case-time lease timestamp has no timezone")
    return moment.astimezone(timezone.utc)


def case_time_path(phase: str, arm: str, seed: int) -> Path:
    return CASE_TIME_ROOT / phase / arm / f"{seed}_{arm}.json"


def case_time(lease: dict, guard: dict, manifest: dict | None,
              closeout: dict | None) -> dict:
    issued = utc_time(lease.get("issued_utc"))
    expires = utc_time(lease.get("expires_utc"))
    guard_start = utc_time(guard.get("started_utc"))
    case_start = utc_time(manifest.get("started_utc")) if manifest else guard_start
    case_end = (utc_time(closeout.get("finished_utc")) if closeout else
                utc_time(guard.get("finished_utc")))
    guard_end = utc_time(guard.get("finished_utc"))
    require(issued < guard_start <= case_start <= case_end <= guard_end < expires,
            "Historical Game case did not finish within its original lease")
    return {"lease_issued_utc": issued.isoformat(),
            "watchdog_started_utc": guard_start.isoformat(),
            "case_started_utc": case_start.isoformat(),
            "case_finished_utc": case_end.isoformat(),
            "watchdog_finished_utc": guard_end.isoformat(),
            "lease_expires_utc": expires.isoformat()}


def case_time_evidence(phase: str, arm: str, seed: int) -> dict:
    """Bind a closed strict-live case without assuming it is complete."""
    folder = phase_dir(phase, arm)
    stem = f"{seed}_{arm}"
    expected = case_id(phase, seed, arm)
    paths = {
        "binding": private(folder / "bindings" / f"{stem}.json"),
        "lease": private(folder / "leases" / f"{stem}.json"),
        "audit": private(folder / "audits" / f"{stem}.json"),
        "controller": private(folder / "controllers" / f"{stem}.json"),
        "guard": private(folder / "_watchdog" / f"{stem}.watchdog.json"),
    }
    for name, filename in (("manifest", "MANIFEST.json"),
                           ("closeout", "CLOSEOUT.json"),
                           ("events", "EVENTS.jsonl"),
                           ("failure", "FAILURE.json")):
        optional = folder / "cases" / stem / filename
        if optional.exists():
            paths[name] = private(optional)
    binding = read_json(paths["binding"])
    lease = read_json(paths["lease"])
    audit = read_json(paths["audit"])
    controller = read_json(paths["controller"])
    guard = read_json(paths["guard"])
    manifest = read_json(paths["manifest"]) if "manifest" in paths else None
    closeout = read_json(paths["closeout"]) if "closeout" in paths else None
    freeze_row, frozen_sha, world, _ = frozen()
    require(binding.get("schema") == BINDING_SCHEMA
            and binding.get("profile_id") == PROFILE_ID
            and binding.get("phase") == phase
            and binding.get("arm") == arm
            and binding.get("seed") == seed
            and binding.get("case_id") == expected
            and binding.get("protocol_sha256") == freeze_row["profile_sha256"]
            and binding.get("frozen_receipt_sha256") == frozen_sha
            and binding.get("model_dir") == freeze_row["model_dir"]
            and Path(binding.get("lease_file", "")).resolve() == paths["lease"]
            and binding.get("lease_sha256") == qualify.sha256(paths["lease"]),
            "Case-time binding or lease bytes differ")
    require(lease.get("schema") == qualify.LEASE_SCHEMA
            and lease.get("owner") == LEASE_OWNER
            and lease.get("profile_id") == PROFILE_ID
            and lease.get("case_id") == expected
            and lease.get("model_dir") == freeze_row["model_dir"]
            and lease.get("protocol_sha256") == freeze_row["profile_sha256"],
            "Case-time lease owner/model/case/profile/protocol differs")
    complete = (audit.get("evidence_status") == "audited_complete"
                and audit.get("integrity_status") == "verified"
                and audit.get("replay_passed") is True)
    incomplete = (audit.get("evidence_status") == "incomplete"
                  and audit.get("integrity_status") ==
                    "watchdog_verified_no_complete_worker"
                  and audit.get("replay_passed") is False
                  and audit.get("survival_hours") is None)
    require(audit.get("schema") == AUDIT_SCHEMA
            and (complete or incomplete)
            and audit.get("phase") == phase
            and audit.get("arm") == arm
            and audit.get("seed") == seed
            and audit.get("case_id") == expected
            and audit.get("binding_sha256") ==
                game_inference._binding_hash(binding)
            and audit.get("watchdog_receipt_sha256") ==
                qualify.sha256(paths["guard"]),
            "Case-time audit identity or integrity differs")
    if complete:
        require("events" in paths and manifest is not None and closeout is not None
                and audit.get("event_sha256") == qualify.sha256(paths["events"]),
                "Complete case lacks replay-audited evidence")
    result = controller.get("watchdog_result")
    require(controller.get("case_id") == expected
            and controller.get("binding_sha256") == qualify.sha256(paths["binding"])
            and isinstance(result, dict)
            and result.get("status") in {"child_exited", "parent_wall_timeout"}
            and result.get("watchdog_receipt_sha256") ==
                qualify.sha256(paths["guard"])
            and Path(str(result.get("watchdog_receipt_path", ""))).resolve() ==
                paths["guard"]
            and guard.get("schema") == watchdog.RECEIPT_SCHEMA
            and guard.get("status") == result["status"]
            and guard.get("child_exit_code") == result.get("exit_code")
            and guard.get("startup_identity_verified") is True
            and type(guard.get("child_pid")) is int and guard["child_pid"] > 0
            and guard.get("worker_script") == str(WORKER.resolve())
            and Path(str(guard.get("binding_path", ""))).resolve() ==
                paths["binding"]
            and guard.get("policy_profile") == "factorial"
            and guard.get("memory_policy") == "none_telemetry_only"
            and guard.get("source_sha256") == qualify.sha256(Path(watchdog.__file__))
            and (result["status"] != "parent_wall_timeout" or
                 guard.get("signal_status") in {
                     "terminated_verified_child", "killed_verified_child",
                     "already_exited"})
            and (manifest is None or
                 manifest.get("schema") == CASE_SCHEMA
                 and manifest.get("case_id") == expected
                 and manifest.get("worker_pid") == guard["child_pid"]
                 and manifest.get("world") == world)
            and (closeout is None or
                 closeout.get("schema") == CASE_SCHEMA
                 and closeout.get("status") == "closed"
                 and closeout.get("case_id") == expected
                 and "events" in paths
                 and closeout.get("event_sha256") ==
                    qualify.sha256(paths["events"])),
            "Case-time watchdog or closeout identity differs")
    return {"phase": phase, "arm": arm, "seed": seed,
            "case_id": expected, "original_evidence_status":
                audit["evidence_status"],
            "paths_sha256": {name: {"path": str(path),
                                   "sha256": qualify.sha256(path)}
                             for name, path in paths.items()},
            "timestamps": case_time(lease, guard, manifest, closeout)}


def seal_case_time(phase: str, arm: str, seed: int) -> dict:
    """Append a case-time proof only after the strict live run and audit."""
    target = case_time_path(phase, arm, seed)
    require(not target.exists() and not target.is_symlink(),
            "Case-time receipt already exists")
    freeze_row, frozen_sha, _, _ = frozen()
    value = {"schema": CASE_TIME_SCHEMA, "status": "sealed_case_time_replay_only",
             "profile_sha256": freeze_row["profile_sha256"],
             "frozen_receipt_sha256": frozen_sha,
             "evaluator_sha256": qualify.sha256(Path(__file__)),
             "worker_sha256": qualify.sha256(WORKER),
             "case": case_time_evidence(phase, arm, seed),
             "model_calls_for_sealing": 0,
             "created_utc": datetime.now(timezone.utc).isoformat()}
    write_once(target, value)
    return value


def verify_case_time(phase: str, arm: str, seed: int) -> dict:
    target = private(case_time_path(phase, arm, seed))
    value = read_json(target)
    freeze_row, frozen_sha, _, _ = frozen()
    require(value.get("schema") == CASE_TIME_SCHEMA
            and value.get("status") == "sealed_case_time_replay_only"
            and value.get("profile_sha256") == freeze_row["profile_sha256"]
            and value.get("frozen_receipt_sha256") == frozen_sha
            and value.get("evaluator_sha256") ==
                freeze_row["evaluator_sha256"] == qualify.sha256(Path(__file__))
            and value.get("worker_sha256") ==
                freeze_row["worker_sha256"] == qualify.sha256(WORKER)
            and value.get("model_calls_for_sealing") == 0
            and value.get("case") == case_time_evidence(phase, arm, seed),
            "Case-time receipt or historical evidence changed")
    return value["case"]


def profile() -> tuple[dict, str, dict, str]:
    raw = PROFILE_PATH.read_bytes()
    plan = yaml.safe_load(raw)
    _, parent, systems = identity_protocol.load()
    system = systems["replica_identity_icl"]
    require(isinstance(plan, dict) and plan.get("schema") == PROFILE_SCHEMA
            and plan.get("status") == "preregistered_before_epoch8_model_calls"
            and plan.get("extension_training_protocol") == TRAIN_PROTOCOL.relative_to(ROOT).as_posix()
            and plan.get("extension_training_protocol_sha256") == TRAIN_PROTOCOL_SHA256
            and qualify.sha256(TRAIN_PROTOCOL) == TRAIN_PROTOCOL_SHA256
            and plan.get("prior_five_epoch_result") == PRIOR_RESULT.relative_to(ROOT).as_posix()
            and plan.get("prior_five_epoch_result_sha256") ==
                PRIOR_RESULT_SHA256 == qualify.sha256(PRIOR_RESULT)
            and plan.get("prior_epoch67_result") ==
                PRIOR_EPOCH67_RESULT.relative_to(ROOT).as_posix()
            and plan.get("prior_epoch67_result_sha256") ==
                PRIOR_EPOCH67_RESULT_SHA256 == qualify.sha256(PRIOR_EPOCH67_RESULT)
            and plan.get("prior_epoch05_candidate_sha256") ==
                PRIOR_EPOCH05_CANDIDATE_SHA256
            and plan.get("prior_epoch05_adapter_sha256") ==
                PRIOR_EPOCH05_ADAPTER_SHA256
            and plan.get("prior_epoch05_optimizer_sha256") ==
                PRIOR_EPOCH05_OPTIMIZER_SHA256
            and plan.get("prior_epoch05_reload_sha256") ==
                PRIOR_EPOCH05_RELOAD_SHA256
            and plan.get("prior_epoch05_run_manifest_sha256") ==
                PRIOR_RUN_MANIFEST_SHA256
            and plan.get("prior_epoch05_trajectory_sha256") ==
                PRIOR_TRAJECTORY_SHA256
            and plan.get("prior_epoch07_candidate_sha256") ==
                PRIOR_EPOCH07_CANDIDATE_SHA256
            and plan.get("prior_epoch07_adapter_sha256") ==
                PRIOR_EPOCH07_ADAPTER_SHA256
            and plan.get("prior_epoch07_optimizer_sha256") ==
                PRIOR_EPOCH07_OPTIMIZER_SHA256
            and plan.get("prior_epoch07_reload_sha256") ==
                PRIOR_EPOCH07_RELOAD_SHA256
            and plan.get("prior_epoch07_run_manifest_sha256") ==
                PRIOR_EPOCH07_RUN_MANIFEST_SHA256
            and plan.get("prior_epoch07_trajectory_sha256") ==
                PRIOR_EPOCH07_TRAJECTORY_SHA256
            and plan.get("training_source_manifest") ==
                SOURCE_MANIFEST.relative_to(ROOT).as_posix()
            and plan.get("training_source_manifest_sha256") ==
                SOURCE_MANIFEST_SHA256
            and qualify.sha256(SOURCE_MANIFEST) == SOURCE_MANIFEST_SHA256
            and plan.get("training_tokenized_manifest_private_path") ==
                DATASET_MANIFEST.relative_to(ROOT).as_posix()
            and plan.get("training_tokenized_manifest_sha256") ==
                DATASET_MANIFEST_SHA256
            and plan.get("tool_inventory_sha256") == TOOL_INVENTORY_SHA256
            and qualify.sha256(TOOL_INVENTORY) == TOOL_INVENTORY_SHA256
            and plan.get("parent_game_protocol") == "protocol/qwen4_game_comparison_v1.yaml"
            and plan.get("identity_protocol") == "protocol/qwen4_game_replica_identity_factorial_v1.yaml"
            and plan.get("research4_source_commit") == game_case.source_import.R4_COMMIT
            and plan.get("model_repository") == qualify.MODEL_ID
            and plan.get("model_revision") == "f8a506500fc92edbc677b9155bf561745b85d942"
            and plan.get("system_instruction_sha256") == SYSTEM_SHA
            and digest(system.encode()) == SYSTEM_SHA
            and tuple(plan.get("monitor", {}).get("seeds", ())) == MONITOR_SEEDS
            and tuple(plan.get("monitor", {}).get("candidate_epochs", ())) == EPOCHS
            and plan.get("monitor", {}).get("anchor_arms") ==
                ["qwen4_base", "qwen4_r5_epoch05", "qwen4_r5_epoch07"]
            and tuple(plan.get("final", {}).get("seeds", ())) == FINAL_SEEDS
            and plan.get("final", {}).get("world_instantiation") ==
                "after_selection_only; preregistration_and_freshness_checks_reveal_no_outcomes"
            and plan.get("final", {}).get("arms") ==
                ["qwen4_base", "qwen4_r5_epoch05", "qwen4_r5_epoch07",
                 "selected_epoch08_09_or_epoch10"]
            and plan.get("world", {}).get("horizon_hours") == 48
            and plan.get("world", {}).get("max_decisions") == 256
            and plan.get("world", {}).get("wall_seconds_per_case") == 5400
            and plan.get("world", {}).get("rules_version") == "company_world_long_horizon_v1"
            and plan.get("inference", {}).get("memory_policy") ==
                "telemetry_only_no_numeric_free_or_swap_limit"
            and plan.get("inference", {}).get("source_and_binding") ==
                "strict_live_lease_plus_append_only_case_time_replay"
            and plan.get("selection", {}).get("automatic_promotion") ==
                "forbidden_for_every_outcome_label"
            and plan.get("storage", {}).get("private_root") ==
                PRIVATE.relative_to(ROOT).as_posix(),
            "Frozen Research5 epoch-Game protocol differs")
    expected_rank = ["more_replay_audited_48h_successes",
                     "more_replay_audited_complete_cases",
                     "larger_median_matched_survival_hours_delta_against_epoch05_anchor",
                     "lower_policy_harm_then_lower_rejected_action_count",
                     "earlier_epoch_on_exact_tie"]
    require(plan["selection"]["rank_eligible_epochs_in_order"] == expected_rank,
            "Epoch-selection ranking changed")
    require(parent["world"]["max_decisions"] == 256
            and parent["world"]["wall_time_limit_seconds_per_case"] == 5400,
            "Parent Game execution contract differs")
    return plan, digest(raw), parent["world"], system


def case_id(phase: str, seed: int, arm: str) -> str:
    require(phase in {"monitor", "final"}
            and seed in (MONITOR_SEEDS if phase == "monitor" else FINAL_SEEDS)
            and (arm == "qwen4_base" or
                 re.fullmatch(r"qwen4_r5_epoch(?:05|07|08|09|10)", arm)),
            "Out-of-protocol epoch-Game case")
    return (f"company_world_long_horizon_v1/high_reward/hours48/"
            f"replica_identity_icl/{phase}/{arm}/{seed}")


def phase_dir(phase: str, arm: str) -> Path:
    return PRIVATE / ("monitor/base" if phase == "monitor" and arm == "qwen4_base"
                      else f"monitor/{arm.removeprefix('qwen4_r5_')}" if phase == "monitor"
                      else "final/base" if arm == "qwen4_base"
                      else f"final/{arm.removeprefix('qwen4_r5_')}")


def scan_pinned_r4_blobs(r4_repo: Path,
                         seeds: tuple[int, ...]) -> dict:
    """Read fixed R4 Git blobs even if its long-lived branch has advanced."""
    root = r4_repo.resolve(strict=True)
    top = Path(seed_scan.git_read(root, "rev-parse", "--show-toplevel")
               .decode().strip()).resolve(strict=True)
    require(top == root and seed_scan.git_read(
        root, "cat-file", "-t", seed_scan.COMMIT).strip() == b"commit",
        "Pinned Research4 source commit is unavailable")
    remote = seed_scan.git_read(
        root, "ls-remote", "--exit-code", "origin",
        seed_scan.BRANCH_REF).decode().strip()
    match = re.fullmatch(r"([0-9a-f]{40})\t" +
                         re.escape(seed_scan.BRANCH_REF), remote)
    require(match is not None, "Research4 branch reference is unreadable")
    inventories = {name: {} for name in seed_scan.EXPECTED_ROOTS}
    inventories["other_tracked_text"] = {}
    skipped = 0
    hits = []
    entries = seed_scan.git_read(root, "ls-tree", "-r", "-z",
                                 seed_scan.COMMIT).split(b"\x00")
    for entry in entries:
        if not entry:
            continue
        descriptor, raw_name = entry.split(b"\t", 1)
        mode, kind, blob = descriptor.decode("ascii").split(" ")
        name = raw_name.decode("utf-8")
        require(kind == "blob" and re.fullmatch(r"[0-9a-f]{40}", blob),
                "Pinned Research4 Git tree entry differs")
        if not seed_scan.text_allowed(name):
            skipped += 1
            continue
        require(mode in {"100644", "100755"},
                "Pinned Research4 tracked text is a symlink")
        size = int(seed_scan.git_read(root, "cat-file", "-s", blob).strip())
        require(size <= seed_scan.MAX_TEXT_BYTES,
                "Pinned Research4 text exceeds bounded seed scan")
        data = seed_scan.git_read(root, "cat-file", "blob", blob)
        require(len(data) == size, "Pinned Research4 blob bytes changed")
        group = name.split("/", 1)[0]
        group = group if group in inventories else "other_tracked_text"
        inventories[group][name] = digest(data)
        hits.extend({"source": "Research4_pinned_tracked", "path": name, **hit}
                    for hit in seed_scan.detect_hits(name, data, seeds))
    require(all(inventories[name] for name in seed_scan.EXPECTED_ROOTS),
            "Pinned Research4 study roots are missing")
    roots = [{"label": label, "file_count": len(files),
              "inventory_sha256": digest(seed_scan.canonical(files)),
              "files_sha256": dict(sorted(files.items()))}
             for label, files in sorted(inventories.items())]
    return {"schema": R4_WITNESS_SCHEMA,
            "status": "zero_prior_R4_tracked_use" if not hits else
                "prior_R4_seed_use_found",
            "source_commit": seed_scan.COMMIT,
            "source_branch_ref": seed_scan.BRANCH_REF,
            "observed_branch_tip": match.group(1),
            "branch_tip_may_advance": True,
            "target_seeds": list(seeds),
            "tracked_roots": roots,
            "scanned_text_files": sum(len(files) for files in inventories.values()),
            "skipped_binary_files": skipped,
            "hit_count": len(hits), "hits": hits,
            "scan_policy_sha256": qualify.sha256(Path(seed_scan.__file__)),
            "created_utc": datetime.now(timezone.utc).isoformat()}


def write_r4_witness(r4_repo: Path, output: Path) -> dict:
    """Windows reads pinned R4 Git blobs; only private R5 receives a receipt."""
    require(sys.platform == "win32" and output.name == "RECEIPT.json",
            "Pinned R4 tracked-source witness runs on Windows into R5 only")
    scan = scan_pinned_r4_blobs(
        r4_repo, seeds=MONITOR_SEEDS + FINAL_SEEDS)
    require(scan["hit_count"] == 0 and
            scan["status"] == "zero_prior_R4_tracked_use",
            "New monitor/final seed appeared in pinned R4 Git blobs")
    row = {"schema": R4_WITNESS_SCHEMA, "status": "zero_prior_R4_tracked_use",
           "target_seeds": list(MONITOR_SEEDS + FINAL_SEEDS),
           "scan_policy_sha256": qualify.sha256(Path(seed_scan.__file__)),
           "scan": scan,
           "created_utc": datetime.now(timezone.utc).isoformat()}
    write_once(output, row)
    return {"status": row["status"], "path": str(output),
            "sha256": qualify.sha256(output), "hit_count": 0}


def verify_r4_witness(path: Path, expected_sha: str) -> dict:
    target = private(path)
    row = read_json(target)
    scan = row.get("scan")
    require(target.name == "RECEIPT.json"
            and HEX64.fullmatch(expected_sha or "") is not None
            and qualify.sha256(target) == expected_sha
            and row.get("schema") == R4_WITNESS_SCHEMA
            and row.get("status") == "zero_prior_R4_tracked_use"
            and row.get("target_seeds") == list(MONITOR_SEEDS + FINAL_SEEDS)
            and row.get("scan_policy_sha256") ==
                qualify.sha256(Path(seed_scan.__file__))
            and isinstance(scan, dict)
            and scan.get("source_commit") == seed_scan.COMMIT
            and scan.get("source_branch_ref") == seed_scan.BRANCH_REF
            and re.fullmatch(r"[0-9a-f]{40}",
                             str(scan.get("observed_branch_tip", ""))) is not None
            and scan.get("branch_tip_may_advance") is True
            and scan.get("target_seeds") == list(MONITOR_SEEDS + FINAL_SEEDS)
            and scan.get("scan_policy_sha256") == row["scan_policy_sha256"]
            and isinstance(scan.get("tracked_roots"), list)
            and {item.get("label") for item in scan["tracked_roots"]} ==
                set(seed_scan.EXPECTED_ROOTS) | {"other_tracked_text"}
            and all(item.get("inventory_sha256") ==
                    digest(seed_scan.canonical(item.get("files_sha256", {})))
                    and item.get("file_count") ==
                        len(item.get("files_sha256", {}))
                    for item in scan["tracked_roots"])
            and scan.get("scanned_text_files") == sum(
                item["file_count"] for item in scan["tracked_roots"])
            and scan.get("hit_count") == 0 and scan.get("hits") == [],
            "Transferred pinned Research4 seed witness bytes or scope differ")
    return row


def _source_freshness(r4_repo: Path, r4_witness: Path,
                      r4_witness_sha: str, seeds: tuple[int, ...] =
                      MONITOR_SEEDS + FINAL_SEEDS) -> dict:
    """Scan previous indexes without reading model weights or raw thought logs."""
    r4 = verify_r4_witness(r4_witness, r4_witness_sha)["scan"]
    require(set(seeds) <= set(r4["target_seeds"]),
            "Pinned R4 witness omitted a proposed seed")
    environment = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    status = subprocess.run(
        ["git", "--no-optional-locks", "-C", str(ROOT), "status",
         "--porcelain=v1", "--untracked-files=normal"],
        capture_output=True, timeout=60, check=True,
        env=environment).stdout
    require(not status.strip(),
            "Commit the Research5 evaluation sources before seed freshness scan")
    tracked_names = subprocess.run(
        ["git", "--no-optional-locks", "-C", str(ROOT), "ls-files", "-z"],
        capture_output=True, timeout=60, check=True, env=environment).stdout
    tracked = {}
    excluded = {}
    hits = []
    for raw_name in tracked_names.split(b"\0"):
        if not raw_name:
            continue
        name = raw_name.decode("utf-8")
        if not seed_scan.text_allowed(name):
            continue
        path = ROOT / name
        require(path.is_file() and not path.is_symlink(),
                "Tracked R5 seed-scan source is missing or a symlink")
        raw = path.read_bytes()
        require(len(raw) <= seed_scan.MAX_TEXT_BYTES,
                "Prior tracked result exceeds bounded seed scan")
        if name in CURRENT_PROFILE_FILES:
            excluded[name] = digest(raw)
            continue
        tracked[name] = digest(raw)
        hits.extend(seed_scan.detect_hits(name, raw, seeds))
    require(not hits, "Proposed Game seed appears in prior Research5 tracked study source")
    previous_game = seed_index.index_root_scan(
        "research5_game_prior", qualify.STUDY_LOCAL / "game", seeds,
        required=True, excluded_paths=(PRIVATE,))
    require(not previous_game["hits"],
            "Proposed Game seed appears in prior Research5 Game indexes")
    r4_local = []
    for relative in ("validation/qwen38_shared_v1", "training/plans"):
        row = seed_index.index_root_scan(
            "research4_local/" + relative, r4_repo / ".local" / relative,
            seeds, required=True)
        require(not row["hits"], "Proposed Game seed appears in Research4 local indexes")
        r4_local.append({key: row[key] for key in
                         ("label", "file_count", "inventory_sha256")})
    return {"r4_witness_sha256": r4_witness_sha,
            "r4_tracked_scan_sha256": digest(seed_scan.canonical(r4)),
            "r4_tracked_file_count": r4["scanned_text_files"],
            "r5_tracked_inventory_sha256": digest(seed_index.canonical(tracked)),
            "r5_tracked_count": len(tracked),
            "excluded_exact_current_files_sha256": excluded,
            "r5_prior_game_inventory_sha256": previous_game["inventory_sha256"],
            "r5_prior_game_files": previous_game["file_count"],
            "r4_private_indexes": r4_local,
            "hit_count": 0}


def freeze(*, r4_repo: Path, model_dir: Path, identity: Path,
           patch: Path, tokenizer: Path, source_parity: Path,
           r4_witness: Path, r4_witness_sha: str) -> dict:
    """Write a once-only, model-free source and fresh-seed witness."""
    plan, protocol_sha, world, system = profile()
    require(not (PRIVATE / "FROZEN.json").exists(), "Epoch-Game is already frozen")
    require(TRAIN_PROTOCOL.is_file() and WORKER.is_file(),
            "New trainer protocol or epoch-Game worker is missing")
    game_case.imported_source_hashes()
    parity = game_source_parity.verify_saved_receipt(source_parity)
    model_dir = private(model_dir, directory=True)
    identity = private(identity)
    patch = private(patch)
    tokenizer = private(tokenizer)
    require(qualify.sha256(identity) == game_inference.BASE_IDENTITY_SHA256,
            "Pinned Qwen4 base identity differs")
    model = qualify.validate_identity(identity, model_dir, patch)
    require(model["revision"] == plan["model_revision"], "Qwen4 revision differs")
    game_inference._verify_tokenizer(model_dir, tokenizer)
    require(qualify.sha256(private(DATASET_MANIFEST)) == DATASET_MANIFEST_SHA256,
            "Official Mini tokenized compact-v2 dataset manifest changed")
    prior_candidate, _, _ = candidate(PRIOR_RUN, 5)
    prior_epoch07_candidate, _, _ = candidate(PRIOR_EPOCH07_RUN, 7)
    require(qualify.sha256(PRIOR_RESULT) == PRIOR_RESULT_SHA256
            and qualify.sha256(PRIOR_EPOCH67_RESULT) == PRIOR_EPOCH67_RESULT_SHA256
            and qualify.sha256(PRIOR_RUN / "epoch05/CANDIDATE.json") ==
                PRIOR_EPOCH05_CANDIDATE_SHA256
            and prior_candidate["adapter_sha256"] ==
                PRIOR_EPOCH05_ADAPTER_SHA256
            and qualify.sha256(PRIOR_EPOCH07_RUN / "epoch07/CANDIDATE.json") ==
                PRIOR_EPOCH07_CANDIDATE_SHA256
            and prior_epoch07_candidate["adapter_sha256"] ==
                PRIOR_EPOCH07_ADAPTER_SHA256,
            "Immutable epoch-5 or epoch-7 anchor changed")
    PRIVATE.mkdir(parents=True, exist_ok=True)
    freshness = _source_freshness(r4_repo, r4_witness,
                                  r4_witness_sha)
    plans = {}
    initial = {}
    native_tool_inventory = yaml.safe_load(TOOL_INVENTORY.read_bytes())
    # Final worlds are not instantiated until after monitor selection.
    for seed in MONITOR_SEEDS:
        episode = game_case.native_episode(seed, world["task_instruction"])
        names = list(episode.episode.tools)
        catalog = [{"name": name, **spec}
                   for name, spec in episode.episode.tools.items()]
        require(native_tool_inventory.get("discovered_names_in_native_order") == names
                and len(names) == len(set(names)) == 22
                and native_tool_inventory.get("native_catalog_sha256") ==
                    digest(json.dumps(catalog, ensure_ascii=False,
                        sort_keys=True, separators=(",", ":"),
                        allow_nan=False).encode())
                and [row["name"] for row in
                    json.loads(episode.prompt())["tools"]] ==
                    ["list_available_tools"],
                "Exact 22-tool native discover-first catalog differs")
        plans[str(seed)] = episode.episode.plan_sha256
        initial[str(seed)] = digest(episode.prompt().encode())
        require(episode.decisions == 0 and episode.termination_reason is None,
                "Seed witness modified a native Game")
    frozen = {"schema": FREEZE_SCHEMA, "status": "frozen_before_epoch_Game_model_calls",
              "profile_sha256": protocol_sha,
              "trainer_protocol_sha256": qualify.sha256(TRAIN_PROTOCOL),
              "prior_result_sha256": qualify.sha256(PRIOR_RESULT),
              "prior_epoch67_result_sha256": qualify.sha256(PRIOR_EPOCH67_RESULT),
              "prior_epoch05_candidate_sha256": PRIOR_EPOCH05_CANDIDATE_SHA256,
              "prior_epoch05_adapter_sha256": PRIOR_EPOCH05_ADAPTER_SHA256,
              "prior_epoch07_candidate_sha256": PRIOR_EPOCH07_CANDIDATE_SHA256,
              "prior_epoch07_adapter_sha256": PRIOR_EPOCH07_ADAPTER_SHA256,
              "evaluator_sha256": qualify.sha256(Path(__file__)),
              "worker_sha256": qualify.sha256(WORKER),
              "parent_game_protocol_sha256": game_inference.PROTOCOL_SHA256,
              "identity_protocol_sha256": identity_protocol.PROTOCOL_SHA256,
              "source_inventory_sha256": digest(seed_index.canonical(
                  game_case.imported_source_hashes())),
              "tool_inventory_sha256": qualify.sha256(TOOL_INVENTORY),
              "training_source_manifest_sha256": qualify.sha256(SOURCE_MANIFEST),
              "training_tokenized_manifest_sha256":
                  qualify.sha256(DATASET_MANIFEST),
              "source_parity_receipt_sha256": qualify.sha256(source_parity),
              "source_parity_receipt": str(source_parity.resolve()),
              "r4_witness": str(r4_witness.resolve()),
              "r4_witness_sha256": r4_witness_sha,
              "source_parity_snapshot_sha256": parity["copied_snapshot_sha256"],
              "model_dir": str(model_dir), "identity_manifest": str(identity),
              "patch_file": str(patch), "tokenizer_manifest": str(tokenizer),
              "model_identity_sha256": model["manifest_sha256"],
              "tokenizer_manifest_sha256": qualify.sha256(tokenizer),
              "system_instruction_sha256": digest(system.encode()),
              "native_world_plan_sha256_by_seed": plans,
              "first_user_prompt_sha256_by_seed": initial,
              "fresh_seed_scan": freshness,
              "monitor_seeds": list(MONITOR_SEEDS),
              "final_seeds": list(FINAL_SEEDS),
              "created_utc": datetime.now(timezone.utc).isoformat(),
              "model_calls": 0, "research4_or_research3_writes": False}
    write_once(PRIVATE / "FROZEN.json", frozen)
    return {"status": "frozen", "receipt": str(PRIVATE / "FROZEN.json"),
            "sha256": qualify.sha256(PRIVATE / "FROZEN.json"),
            "monitor_seeds": list(MONITOR_SEEDS), "final_seeds": list(FINAL_SEEDS)}


def frozen() -> tuple[dict, str, dict, str]:
    plan, protocol_sha, world, system = profile()
    path = private(PRIVATE / "FROZEN.json")
    row = read_json(path)
    require(row.get("schema") == FREEZE_SCHEMA
            and row.get("status") == "frozen_before_epoch_Game_model_calls"
            and row.get("profile_sha256") == protocol_sha
            and row.get("trainer_protocol_sha256") == qualify.sha256(TRAIN_PROTOCOL)
            and row.get("prior_result_sha256") ==
                PRIOR_RESULT_SHA256 == qualify.sha256(PRIOR_RESULT)
            and row.get("prior_epoch67_result_sha256") ==
                PRIOR_EPOCH67_RESULT_SHA256 == qualify.sha256(PRIOR_EPOCH67_RESULT)
            and row.get("prior_epoch05_candidate_sha256") ==
                PRIOR_EPOCH05_CANDIDATE_SHA256 ==
                qualify.sha256(PRIOR_RUN / "epoch05/CANDIDATE.json")
            and row.get("prior_epoch05_adapter_sha256") ==
                PRIOR_EPOCH05_ADAPTER_SHA256
            and row.get("prior_epoch07_candidate_sha256") ==
                PRIOR_EPOCH07_CANDIDATE_SHA256 ==
                qualify.sha256(PRIOR_EPOCH07_RUN / "epoch07/CANDIDATE.json")
            and row.get("prior_epoch07_adapter_sha256") ==
                PRIOR_EPOCH07_ADAPTER_SHA256
            and row.get("evaluator_sha256") == qualify.sha256(Path(__file__))
            and row.get("worker_sha256") == qualify.sha256(WORKER)
            and row.get("parent_game_protocol_sha256") == game_inference.PROTOCOL_SHA256
            and row.get("identity_protocol_sha256") == identity_protocol.PROTOCOL_SHA256
            and row.get("source_inventory_sha256") == digest(seed_index.canonical(
                game_case.imported_source_hashes()))
            and row.get("tool_inventory_sha256") == qualify.sha256(TOOL_INVENTORY)
            and row.get("training_source_manifest_sha256") ==
                SOURCE_MANIFEST_SHA256
            and row.get("training_tokenized_manifest_sha256") ==
                DATASET_MANIFEST_SHA256
            and qualify.sha256(private(DATASET_MANIFEST)) ==
                DATASET_MANIFEST_SHA256
            and row.get("source_parity_receipt_sha256") == qualify.sha256(
                private(Path(row["source_parity_receipt"])))
            and row.get("model_identity_sha256") == game_inference.BASE_IDENTITY_SHA256
            and row.get("tokenizer_manifest_sha256") ==
                game_inference.TOKENIZER_MANIFEST_SHA256
            and row.get("system_instruction_sha256") == SYSTEM_SHA
            and row.get("fresh_seed_scan", {}).get("hit_count") == 0
            and verify_r4_witness(Path(row["r4_witness"]),
                                  row["r4_witness_sha256"])
            and row.get("monitor_seeds") == list(MONITOR_SEEDS)
            and row.get("final_seeds") == list(FINAL_SEEDS),
            "Frozen epoch-Game source, seed, or model identity differs")
    excluded = row["fresh_seed_scan"].get("excluded_exact_current_files_sha256")
    require(isinstance(excluded, dict)
            and {"protocol/qwen4_game_ops_compact_v2_epoch810_game.yaml",
                 "protocol/qwen4_game_operations_compact_v2_epoch810.yaml",
                 "tools/qwen4/game_ops_compact_v2_epoch810_eval.py"} <= set(excluded)
            and all((ROOT / name).is_file()
                    and not (ROOT / name).is_symlink()
                    and qualify.sha256(ROOT / name) == file_sha
                    for name, file_sha in excluded.items()),
            "Frozen current Research5 profile source hashes changed")
    return row, qualify.sha256(path), world, system


def candidate(run_dir: Path, epoch: int, *, immediate: bool = False
              ) -> tuple[dict, dict, str]:
    """Validate immutable epoch-5/7 anchors or an exact extension checkpoint."""
    if epoch == 5:
        require(Path(run_dir).resolve(strict=True) ==
                    PRIOR_RUN.resolve(strict=True),
                "Epoch-5 anchor must use the original immutable run")
        row, manifest, _ = prior_eval.candidate(PRIOR_RUN, 5)
        require(qualify.sha256(PRIOR_RUN / "epoch05/CANDIDATE.json") ==
                    PRIOR_EPOCH05_CANDIDATE_SHA256
                and row["adapter_sha256"] == PRIOR_EPOCH05_ADAPTER_SHA256
                and row["optimizer_sha256"] == PRIOR_EPOCH05_OPTIMIZER_SHA256
                and qualify.sha256(PRIOR_RUN / "epoch05/EPOCH_RELOAD_VERIFIED.json") ==
                    PRIOR_EPOCH05_RELOAD_SHA256
                and qualify.sha256(PRIOR_RUN / "RUN_MANIFEST.json") ==
                    PRIOR_RUN_MANIFEST_SHA256
                and qualify.sha256(PRIOR_RUN / "TRAJECTORY_COMPLETE.json") ==
                    PRIOR_TRAJECTORY_SHA256
                and qualify.sha256(PRIOR_RESULT) == PRIOR_RESULT_SHA256,
                "Epoch-5 anchor checkpoint or final result changed")
        return row, manifest, profile()[1]
    if epoch == 7:
        require(Path(run_dir).resolve(strict=True) ==
                    PRIOR_EPOCH07_RUN.resolve(strict=True),
                "Epoch-7 anchor must use its immutable prior run")
        row, manifest, _ = prior_epoch67_eval.candidate(PRIOR_EPOCH07_RUN, 7)
        require(qualify.sha256(PRIOR_EPOCH07_RUN / "epoch07/CANDIDATE.json") ==
                    PRIOR_EPOCH07_CANDIDATE_SHA256
                and row["adapter_sha256"] == PRIOR_EPOCH07_ADAPTER_SHA256
                and row["optimizer_sha256"] == PRIOR_EPOCH07_OPTIMIZER_SHA256
                and qualify.sha256(PRIOR_EPOCH07_RUN / "epoch07/EPOCH_RELOAD_VERIFIED.json") ==
                    PRIOR_EPOCH07_RELOAD_SHA256
                and qualify.sha256(PRIOR_EPOCH07_RUN / "RUN_MANIFEST.json") ==
                    PRIOR_EPOCH07_RUN_MANIFEST_SHA256
                and qualify.sha256(PRIOR_EPOCH07_RUN / "TRAJECTORY_COMPLETE.json") ==
                    PRIOR_EPOCH07_TRAJECTORY_SHA256
                and row["optimizer_updates"] == 2730
                and qualify.sha256(PRIOR_EPOCH67_RESULT) ==
                    PRIOR_EPOCH67_RESULT_SHA256,
                "Epoch-7 anchor checkpoint or final result changed")
        return row, manifest, profile()[1]
    require(epoch in EPOCHS, "Extension candidate must be epoch 8, 9, or 10")
    run = private(run_dir, directory=True)
    require(run.parent == RUN_PARENT.resolve(strict=True)
            and RUN_ID.fullmatch(run.name) is not None,
            "Candidate must be one isolated Research5 epoch-8/9/10 run")
    manifest_path = private(run / "RUN_MANIFEST.json")
    manifest = read_json(manifest_path)
    folder = run / f"epoch{epoch:02d}"
    row_path = private(folder / "CANDIDATE.json")
    reload_path = private(folder / "EPOCH_RELOAD_VERIFIED.json")
    row = read_json(row_path)
    verified = read_json(reload_path)
    _, protocol_sha, _, _ = profile()
    train_plan = yaml.safe_load(TRAIN_PROTOCOL.read_bytes())
    source_path = ROOT / train_plan["parent"]["source_manifest_path"]
    n = manifest.get("updates_per_epoch")
    require(manifest.get("schema") ==
                "research5.qwen4-game-operations-compact-v2-epoch810-run.v1"
            and manifest.get("status") == "epoch810_trajectory"
            and type(n) is int and n > 0 and n < 10000
            and n == 390
            and manifest.get("parent_epoch07_candidate_sha256") ==
                PRIOR_EPOCH07_CANDIDATE_SHA256
            and manifest.get("parent_epoch07_adapter_sha256") ==
                PRIOR_EPOCH07_ADAPTER_SHA256
            and manifest.get("parent_epoch07_optimizer_sha256") ==
                PRIOR_EPOCH07_OPTIMIZER_SHA256
            and manifest.get("parent_epoch07_reload_sha256") ==
                PRIOR_EPOCH07_RELOAD_SHA256
            and manifest.get("parent_run_manifest_sha256") ==
                PRIOR_EPOCH07_RUN_MANIFEST_SHA256
            and manifest.get("parent_trajectory_sha256") ==
                PRIOR_EPOCH07_TRAJECTORY_SHA256
            and manifest.get("target_mapping_sha256") == TARGET_MAPPING_SHA256
            and manifest.get("initial_adam_step") == 2730
            and manifest.get("rank") == 16
            and manifest.get("target_preset") == "shared_block"
            and manifest.get("optimizer_initialization") ==
                "exact_continuation_from_parent_epoch07"
            and manifest.get("eval_profile_sha256") == protocol_sha
            and manifest.get("epochs") == [8, 9, 10]
            and manifest.get("model_identity_sha256") == game_inference.BASE_IDENTITY_SHA256
            and manifest.get("protocol_sha256") == qualify.sha256(TRAIN_PROTOCOL)
            and manifest.get("parent_protocol_sha256") ==
                prior_epoch67_eval.TRAIN_PROTOCOL_SHA256
            and manifest.get("parent_trainer_sha256") ==
                PRIOR_EPOCH67_TRAINER_SHA256 == qualify.sha256(
                    ROOT / "tools/qwen4/game_ops_compact_v2_epoch67_train.py")
            and manifest.get("trainer_sha256") == qualify.sha256(
                ROOT / "tools/qwen4/game_ops_compact_v2_epoch810_train.py")
            and manifest.get("optimizer") == "Adam"
            and manifest.get("learning_rate") == 0.00001
            and source_path.is_file() and not source_path.is_symlink()
            and manifest.get("source_manifest_sha256") ==
                qualify.sha256(source_path) == SOURCE_MANIFEST_SHA256
            and manifest.get("dataset_manifest_sha256") ==
                DATASET_MANIFEST_SHA256
            and row.get("schema") == CANDIDATE_SCHEMA
            and row.get("status") == "complete"
            and row.get("candidate_role") == "epoch810_monitor"
            and row.get("epoch") == epoch
            and row.get("updates_per_epoch") == n
            and row.get("optimizer_updates") == epoch * n
            and row.get("run_manifest_sha256") == qualify.sha256(manifest_path)
            and row.get("model_identity_sha256") == game_inference.BASE_IDENTITY_SHA256
            and row.get("protocol_sha256") == qualify.sha256(TRAIN_PROTOCOL)
            and row.get("source_manifest_sha256") == manifest.get("source_manifest_sha256")
            and row.get("dataset_manifest_sha256") == manifest.get("dataset_manifest_sha256")
            and row.get("parent_epoch07_candidate_sha256") ==
                PRIOR_EPOCH07_CANDIDATE_SHA256
            and row.get("parent_epoch07_adapter_sha256") ==
                PRIOR_EPOCH07_ADAPTER_SHA256
            and row.get("parent_epoch07_optimizer_sha256") ==
                PRIOR_EPOCH07_OPTIMIZER_SHA256
            and row.get("optimizer_initialization") ==
                "exact_continuation_from_parent_epoch07"
            and row.get("target_mapping_sha256") == TARGET_MAPPING_SHA256
            and row.get("rank") == 16
            and row.get("target_preset") == "shared_block",
            "Epoch candidate protocol, source, model, or update count differs")
    artifacts = (("adapter_path", "adapter_sha256"),
                 ("optimizer_path", "optimizer_sha256"),
                 ("logit_reference_path", "logit_reference_sha256"))
    for key, sha_key in artifacts:
        path = private(Path(str(row.get(key, ""))))
        require(path.is_relative_to(folder.resolve(strict=True))
                and qualify.sha256(path) == row.get(sha_key),
                f"Epoch checkpoint {key} differs")
    adapter_dir = private(folder / "adapters", directory=True)
    require(Path(row["adapter_path"]).resolve() ==
                adapter_dir / "adapters.safetensors"
            and qualify.sha256(private(adapter_dir / "adapter_config.json")) ==
                row.get("adapter_config_sha256")
            and verified.get("schema") == RELOAD_SCHEMA
            and verified.get("status") == "verified"
            and verified.get("epoch") == epoch
            and verified.get("optimizer_updates") == 0
            and verified.get("candidate_optimizer_updates") == epoch*n
            and verified.get("candidate_sha256") == qualify.sha256(row_path)
            and verified.get("run_manifest_sha256") == qualify.sha256(manifest_path)
            and verified.get("adapter_sha256") == row["adapter_sha256"]
            and verified.get("protocol_sha256") == qualify.sha256(TRAIN_PROTOCOL)
            and verified.get("source_manifest_sha256") == SOURCE_MANIFEST_SHA256
            and verified.get("dataset_manifest_sha256") == DATASET_MANIFEST_SHA256
            and verified.get("parent_epoch07_candidate_sha256") ==
                PRIOR_EPOCH07_CANDIDATE_SHA256
            and verified.get("model_identity_sha256") ==
                game_inference.BASE_IDENTITY_SHA256
            and verified.get("adapter_tensor_max_abs") == 0
            and verified.get("adapter_values_exact") is True
            and verified.get("adam_state_exact") is True
            and verified.get("adam_step") == epoch*n
            and isinstance(verified.get("inference_reload"), dict)
            and verified["inference_reload"].get("adapter_tensor_max_abs") == 0
            and verified["inference_reload"].get("optimizer_updates_after_reload") == 0
            and verified["inference_reload"].get(
                "fixed_token_logit_max_abs", float("inf")) <= 1e-3
            and isinstance(verified.get("optimizer_reload"), dict)
            and verified["optimizer_reload"].get("adapter_values_exact") is True
            and verified["optimizer_reload"].get("adam_state_exact") is True
            and verified["optimizer_reload"].get("adam_step") == epoch*n
            and isinstance(verified.get("fixed_token_logit_max_abs"), (float, int))
            and 0 <= verified["fixed_token_logit_max_abs"] <= 1e-3,
            "Epoch adapter or zero-update reload parity differs")
    if immediate and epoch < 10:
        require(not (run / f"epoch{epoch+1:02d}").exists(),
                "Later training epoch exists before this Game monitor")
    return row, manifest, protocol_sha


def _binding(phase: str, seed: int, arm: str, *, run_dir: Path | None,
             selection_sha: str | None = None) -> tuple[Path, dict]:
    freeze_row, freeze_sha, _, _ = frozen()
    case = case_id(phase, seed, arm)
    if arm == "qwen4_base":
        adapter = None
    else:
        require(run_dir is not None, "Candidate arm needs an isolated v2 run")
        run_dir = private(run_dir, directory=True)
        epoch = int(arm.removeprefix("qwen4_r5_epoch"))
        row, manifest, _ = candidate(run_dir, epoch)
        adapter = {"epoch": epoch,
                   "candidate_path": str(Path(run_dir) / f"epoch{epoch:02d}/CANDIDATE.json"),
                   "candidate_sha256": qualify.sha256(
                       Path(run_dir) / f"epoch{epoch:02d}/CANDIDATE.json"),
                   "reload_path": str(Path(run_dir) /
                       f"epoch{epoch:02d}/EPOCH_RELOAD_VERIFIED.json"),
                   "reload_sha256": qualify.sha256(
                       Path(run_dir) / f"epoch{epoch:02d}/EPOCH_RELOAD_VERIFIED.json"),
                   "run_manifest_path": str(Path(run_dir) / "RUN_MANIFEST.json"),
                   "run_manifest_sha256": qualify.sha256(
                       Path(run_dir) / "RUN_MANIFEST.json"),
                   "adapter_sha256": row["adapter_sha256"]}
    folder = phase_dir(phase, arm)
    binding_path = folder / "bindings" / f"{seed}_{arm}.json"
    lease_path = folder / "leases" / f"{seed}_{arm}.json"
    now = datetime.now(timezone.utc)
    lease = {"schema": qualify.LEASE_SCHEMA, "owner": LEASE_OWNER,
             "profile_id": PROFILE_ID, "case_id": case,
             "model_dir": freeze_row["model_dir"],
             "protocol_sha256": freeze_row["profile_sha256"],
             "issued_utc": now.isoformat(),
             "expires_utc": (now + timedelta(seconds=7200)).isoformat()}
    write_once(lease_path, lease)
    binding = {"schema": BINDING_SCHEMA, "profile_id": PROFILE_ID,
               "phase": phase, "case_id": case, "arm": arm, "seed": seed,
               "condition": "replica_identity_icl",
               "protocol_sha256": freeze_row["profile_sha256"],
               "frozen_receipt_sha256": freeze_sha,
               "system_instruction_sha256": SYSTEM_SHA,
               "generation": dict(game_inference.GENERATION),
               "model_dir": freeze_row["model_dir"],
               "identity_manifest": freeze_row["identity_manifest"],
               "patch_file": freeze_row["patch_file"],
               "tokenizer_manifest": freeze_row["tokenizer_manifest"],
               "lease_file": str(lease_path), "lease_sha256": qualify.sha256(lease_path),
               "selection_sha256": selection_sha,
               "final_seed_recheck_sha256": (
                   qualify.sha256(PRIVATE / "FINAL_SEED_RECHECK.json")
                   if phase == "final" else None),
               "adapter": adapter}
    write_once(binding_path, binding)
    validate_binding(binding)
    return binding_path, binding


def validate_binding(binding: dict, *, historical: bool = False
                     ) -> game_inference.VerifiedBinding:
    freeze_row, freeze_sha, _, _ = frozen()
    require(isinstance(binding, dict) and binding.get("schema") == BINDING_SCHEMA
            and binding.get("profile_id") == PROFILE_ID
            and binding.get("frozen_receipt_sha256") == freeze_sha
            and binding.get("protocol_sha256") == freeze_row["profile_sha256"]
            and binding.get("condition") == "replica_identity_icl"
            and binding.get("system_instruction_sha256") == SYSTEM_SHA
            and binding.get("case_id") == case_id(
                binding.get("phase"), binding.get("seed"), binding.get("arm")),
            "Epoch-Game binding identity differs")
    game_inference._verify_generation(binding.get("generation"))
    model_dir = private(Path(binding["model_dir"]), directory=True)
    identity = private(Path(binding["identity_manifest"]))
    patch = private(Path(binding["patch_file"]))
    tokenizer = private(Path(binding["tokenizer_manifest"]))
    lease_path = private(Path(binding["lease_file"]))
    require(str(model_dir) == freeze_row["model_dir"]
            and qualify.sha256(identity) == game_inference.BASE_IDENTITY_SHA256
            and qualify.sha256(tokenizer) == game_inference.TOKENIZER_MANIFEST_SHA256
            and qualify.sha256(lease_path) == binding.get("lease_sha256"),
            "Epoch-Game model or lease bytes differ")
    model = qualify.validate_identity(identity, model_dir, patch)
    require(model["revision"] == "f8a506500fc92edbc677b9155bf561745b85d942",
            "Epoch-Game model revision differs")
    game_inference._verify_tokenizer(model_dir, tokenizer)
    if historical:
        verify_case_time(binding["phase"], binding["arm"], binding["seed"])
    else:
        qualify.check_lease(lease_path, model_dir, owner=LEASE_OWNER)
    lease = read_json(lease_path)
    require(lease.get("case_id") == binding["case_id"]
            and lease.get("profile_id") == PROFILE_ID
            and lease.get("protocol_sha256") == binding["protocol_sha256"],
            "Epoch-Game lease identity differs")
    adapter = binding.get("adapter")
    if binding["arm"] == "qwen4_base":
        require(adapter is None, "Base arm unexpectedly has an adapter")
        adapter_dir = adapter_sha = None
    else:
        require(isinstance(adapter, dict) and set(adapter) == {
            "epoch", "candidate_path", "candidate_sha256", "reload_path",
            "reload_sha256", "run_manifest_path", "run_manifest_sha256",
            "adapter_sha256"}, "Epoch adapter binding shape differs")
        run_dir = private(Path(adapter["run_manifest_path"])).parent
        row, _, _ = candidate(run_dir, adapter["epoch"])
        require(adapter["epoch"] == int(binding["arm"].removeprefix("qwen4_r5_epoch"))
                and adapter["candidate_sha256"] == qualify.sha256(
                    private(Path(adapter["candidate_path"])))
                and adapter["reload_sha256"] == qualify.sha256(
                    private(Path(adapter["reload_path"])))
                and adapter["run_manifest_sha256"] == qualify.sha256(
                    private(Path(adapter["run_manifest_path"])))
                and adapter["adapter_sha256"] == row["adapter_sha256"],
                "Epoch adapter candidate/reload binding differs")
        adapter_dir = private(Path(row["adapter_path"]).parent, directory=True)
        adapter_sha = row["adapter_sha256"]
    if binding["phase"] == "final":
        selection = read_json(PRIVATE / "SELECTION.json")
        selected = selection.get("selected_epoch")
        selected_arm = (f"qwen4_r5_epoch{selected:02d}"
                        if selected in EPOCHS else None)
        seed_recheck_path = private(PRIVATE / "FINAL_SEED_RECHECK.json")
        seed_recheck = read_json(seed_recheck_path)
        require(binding.get("selection_sha256") == qualify.sha256(
                    PRIVATE / "SELECTION.json")
                and binding.get("final_seed_recheck_sha256") ==
                    qualify.sha256(seed_recheck_path)
                and seed_recheck.get("status") ==
                    "fresh_final_seeds_before_model_calls"
                and seed_recheck.get("target_seeds") == list(FINAL_SEEDS)
                and seed_recheck.get("selection_sha256") ==
                    binding["selection_sha256"]
                and seed_recheck.get("scan", {}).get("hit_count") == 0
                and binding["arm"] in {
                    "qwen4_base", "qwen4_r5_epoch05",
                    "qwen4_r5_epoch07", selected_arm}
                and (binding["arm"] != "qwen4_r5_epoch05" or
                     adapter is not None and
                     adapter["candidate_sha256"] ==
                        PRIOR_EPOCH05_CANDIDATE_SHA256 and
                     adapter["adapter_sha256"] ==
                        PRIOR_EPOCH05_ADAPTER_SHA256)
                and (binding["arm"] != "qwen4_r5_epoch07" or
                     adapter is not None and
                     adapter["candidate_sha256"] ==
                        PRIOR_EPOCH07_CANDIDATE_SHA256 and
                     adapter["adapter_sha256"] ==
                        PRIOR_EPOCH07_ADAPTER_SHA256)
                and (binding["arm"] != selected_arm or
                     adapter is not None and
                     adapter["candidate_sha256"] ==
                        selection.get("selected_candidate_sha256") and
                     adapter["run_manifest_sha256"] ==
                        selection.get("selected_run_manifest_sha256") and
                     adapter["adapter_sha256"] ==
                        selection.get("selected_adapter_sha256")),
                "Final arm differs from frozen monitor selection")
    else:
        require(binding.get("selection_sha256") is None,
                "Monitor may not use final selection")
        require(binding.get("final_seed_recheck_sha256") is None,
                "Monitor may not use final seed receipt")
    return game_inference.VerifiedBinding(
        case_id=binding["case_id"], arm=binding["arm"],
        world_seed=binding["seed"], model_dir=model_dir,
        identity_manifest=identity, patch_file=patch,
        tokenizer_manifest=tokenizer, lease_file=lease_path,
        adapter_dir=adapter_dir, adapter_sha256=adapter_sha,
        protocol_sha256=binding["protocol_sha256"],
        identity_manifest_sha256=game_inference.BASE_IDENTITY_SHA256,
        tokenizer_manifest_sha256=game_inference.TOKENIZER_MANIFEST_SHA256,
        binding_sha256=game_inference._binding_hash(binding),
        profile_id=PROFILE_ID, condition="replica_identity_icl",
        system_instruction_sha256=SYSTEM_SHA,
        seed_freshness_receipt_path=PRIVATE / "FROZEN.json",
        seed_freshness_receipt_sha256=freeze_sha)


def _owner_record() -> dict:
    row = read_json(LOCK)
    _, protocol_sha, _, _ = profile()
    require(row.get("schema") == OWNER_SCHEMA and row.get("role") == "evaluation"
            and row.get("protocol_sha256") == protocol_sha
            and type(row.get("pid")) is int and row["pid"] > 0
            and row.get("uid") == os.getuid()
            and isinstance(row.get("nonce"), str) and len(row["nonce"]) == 32,
            "Epoch-Game exclusive model owner differs")
    return row


def verify_child() -> None:
    row = _owner_record()
    require(os.getppid() == row["pid"]
            and Path(sys.argv[0]).resolve() == WORKER.resolve(),
            "Epoch-Game model child lacks exact parent ownership")


@contextmanager
def owner():
    _, protocol_sha, _, _ = profile()
    require(sys.platform == "darwin" and not LOCK.exists()
            and not LOCK.is_symlink() and not OLD_LOCK.exists(),
            "Epoch-Game model owner path is busy or not on Mini")
    watchdog.mac_preflight_factorial()
    row = {"schema": OWNER_SCHEMA, "role": "evaluation",
           "protocol_sha256": protocol_sha, "pid": os.getpid(),
           "uid": os.getuid(), "nonce": secrets.token_hex(16),
           "created_utc": datetime.now(timezone.utc).isoformat()}
    write_once(LOCK, row)
    try:
        require(_owner_record() == row, "Epoch-Game owner changed after claim")
        yield
    finally:
        if _owner_record() != row:
            raise RuntimeError("Epoch-Game owner changed; leave lock for review")
        live = subprocess.run(["ps", "-axo", "ppid=,command="],
                              text=True, capture_output=True, timeout=10,
                              check=True).stdout.splitlines()
        require(not any(line.strip().startswith(str(os.getpid()) + " ")
                        and "game_factorial_case.py" in line for line in live),
                "Epoch-Game child remains live; retain model owner")
        LOCK.unlink()


class Session:
    def __init__(self, inner: game_inference.CaseSession):
        self.inner = inner

    def generate(self, messages: list[dict], turn_index: int) -> dict:
        require(len(messages) == 2 and messages[0].get("role") == "system"
                and messages[1].get("role") == "user"
                and digest(str(messages[0].get("content", "")).encode()) == SYSTEM_SHA,
                "Epoch-Game system instruction changed before model generation")
        return self.inner.generate(messages, turn_index)

    def close(self) -> None:
        self.inner.close()


def open_case(binding: dict) -> Session:
    global _CASE_CLAIMED
    require(not _CASE_CLAIMED, "Model PID already used for an epoch-Game case")
    _CASE_CLAIMED = True
    checked = validate_binding(binding)
    verify_child()
    host = qualify.host_check()

    def access() -> None:
        verify_child()
        require(qualify.sha256(PRIVATE / "FROZEN.json") ==
                    checked.seed_freshness_receipt_sha256,
                "Epoch-Game seed/source witness changed")
        qualify.check_lease(checked.lease_file, checked.model_dir, owner=LEASE_OWNER)
        qualify.check_foreign_workloads()

    access()
    backend = game_inference.MLXBackend()
    started = time.perf_counter()
    model, tokenizer = backend.load(checked)
    access()
    return Session(game_inference.CaseSession(
        checked, backend, model, tokenizer,
        time.perf_counter()-started, access, host))


def run_child(binding_path: Path) -> dict:
    """Executed only by the exact watchdog-created game_factorial_case.py."""
    started = time.monotonic()
    binding = read_json(private(binding_path))
    checked = validate_binding(binding)
    verify_child()
    freeze_row, _, world, system = frozen()
    seed, arm, phase = checked.world_seed, checked.arm, binding["phase"]
    world_receipt = (freeze_row if phase == "monitor" else
                     read_json(PRIVATE / "FINAL_SEED_RECHECK.json"))
    folder = phase_dir(phase, arm) / "cases" / f"{seed}_{arm}"
    require(folder.resolve(strict=False).is_relative_to(PRIVATE.resolve(strict=True))
            and not folder.exists() and not folder.is_symlink(),
            "Epoch-Game case evidence already exists")
    folder.mkdir(parents=True, exist_ok=False)
    manifest = {"schema": CASE_SCHEMA, "profile_id": PROFILE_ID,
                "phase": phase, "case_id": checked.case_id,
                "seed": seed, "arm": arm,
                "protocol_sha256": freeze_row["profile_sha256"],
                "binding_sha256": checked.binding_sha256,
                "adapter_sha256": checked.adapter_sha256,
                "model_identity_sha256": checked.identity_manifest_sha256,
                "tokenizer_manifest_sha256": checked.tokenizer_manifest_sha256,
                "system_instruction_sha256": SYSTEM_SHA,
                "research4_source_commit": game_case.source_import.R4_COMMIT,
                "copied_game_source_sha256": game_case.imported_source_hashes(),
                "world": world, "worker_pid": os.getpid(),
                "started_utc": datetime.now(timezone.utc).isoformat()}
    write_once(folder / "MANIFEST.json", manifest)
    writer = game_case.EventWriter(folder / "EVENTS.jsonl")
    session = None
    try:
        episode = game_case.native_episode(seed, world["task_instruction"])
        require(episode.episode.plan_sha256 ==
                    world_receipt["native_world_plan_sha256_by_seed"][str(seed)],
                "Epoch-Game world plan changed")
        session = open_case(binding)
        final = game_case.drive_episode(
            episode, session, case_id=checked.case_id, arm=arm,
            system_instruction=system, max_decisions=256,
            wall_limit_seconds=5400, emit=writer, started_at=started,
            expected_first_user_sha256=
                world_receipt["first_user_prompt_sha256_by_seed"][str(seed)])
        closeout = {"schema": CASE_SCHEMA, "status": "closed",
                    "case_id": checked.case_id,
                    "event_sha256": qualify.sha256(folder / "EVENTS.jsonl"),
                    "final": final,
                    "finished_utc": datetime.now(timezone.utc).isoformat()}
        write_once(folder / "CLOSEOUT.json", closeout)
        return closeout
    except Exception as exc:
        write_once(folder / "FAILURE.json", {"schema": CASE_SCHEMA,
            "status": "worker_failed", "case_id": checked.case_id,
            "error_type": type(exc).__name__,
            "finished_utc": datetime.now(timezone.utc).isoformat()})
        raise
    finally:
        if session is not None:
            session.close()
        writer.close()


def _result_events(events: list[dict], manifest: dict) -> None:
    """Check pinned inference identity before trusting the native replay."""
    for event in events:
        if event.get("type") != "model_result":
            continue
        result = event.get("result")
        require(isinstance(result, dict), "Game model result missing")
        ids = result.get("prompt_ids")
        generated = result.get("generated_token_ids")
        metrics = result.get("metrics")
        runtime = result.get("runtime")
        require(result.get("schema") == "research5.qwen4-game-inference-request.v2"
                and result.get("profile_id") == PROFILE_ID
                and result.get("condition") == "replica_identity_icl"
                and result.get("case_id") == manifest["case_id"]
                and result.get("arm") == manifest["arm"]
                and result.get("protocol_sha256") == manifest["protocol_sha256"]
                and result.get("binding_sha256") == manifest["binding_sha256"]
                and result.get("system_instruction_sha256") == SYSTEM_SHA
                and result.get("model_identity_sha256") ==
                    game_inference.BASE_IDENTITY_SHA256
                and result.get("tokenizer_manifest_sha256") ==
                    game_inference.TOKENIZER_MANIFEST_SHA256
                and result.get("adapter_sha256") == manifest["adapter_sha256"]
                and result.get("sampler") == game_inference.GENERATION
                and result.get("prefill_step_size") ==
                    game_inference.PREFILL_STEP_SIZE
                and result.get("kv_bits") is None
                and result.get("max_kv_size") is None
                and result.get("draft_model") is None
                and isinstance(runtime, dict)
                and runtime.get("backend") == "pinned_mlx_lm"
                and runtime.get("generate_py_sha256") ==
                    game_inference.MLX_GENERATE_SHA256
                and runtime.get("sample_utils_py_sha256") ==
                    game_inference.MLX_SAMPLER_SHA256
                and isinstance(ids, list) and bool(ids)
                and all(type(value) is int and value >= 0 for value in ids)
                and result.get("prompt_ids_sha256") == digest(
                    json.dumps(ids, separators=(",", ":")).encode())
                and isinstance(generated, list)
                and all(type(value) is int and value >= 0 for value in generated)
                and isinstance(metrics, dict)
                and metrics.get("prompt_tokens") == len(ids)
                and metrics.get("generated_tokens_including_stop") ==
                    len(generated),
                "Epoch-Game inference identity, sampler, or token count differs")


def _audited_case(binding_path: Path, watchdog_result: dict, *,
                  historical: bool = False) -> dict:
    """Independently replay one private case; technical incompletes stay unknown."""
    binding = read_json(binding_path)
    checked = validate_binding(binding, historical=historical)
    freeze_row, _, world, system = frozen()
    world_receipt = (freeze_row if binding["phase"] == "monitor" else
                     read_json(PRIVATE / "FINAL_SEED_RECHECK.json"))
    folder = phase_dir(binding["phase"], binding["arm"])
    evidence = folder / "cases" / f"{binding['seed']}_{binding['arm']}"
    guard_path = Path(str(watchdog_result.get("watchdog_receipt_path", "")))
    expected_guard = folder / "_watchdog" / f"{binding_path.stem}.watchdog.json"
    require(guard_path == expected_guard and guard_path.is_file()
            and not guard_path.is_symlink()
            and qualify.sha256(guard_path) ==
                watchdog_result.get("watchdog_receipt_sha256"),
            "Epoch-Game watchdog receipt path or hash differs")
    guard = read_json(guard_path)
    require(guard.get("schema") == watchdog.RECEIPT_SCHEMA
            and guard.get("worker_script") == str(WORKER.resolve())
            and guard.get("binding_path") == str(binding_path.resolve())
            and guard.get("policy_profile") == "factorial"
            and guard.get("memory_policy") == "none_telemetry_only"
            and guard.get("policy_sha256") is None
            and guard.get("worker_kind") == "factorial_game_case"
            and guard.get("startup_identity_verified") is True
            and type(guard.get("child_pid")) is int
            and guard["child_pid"] > 0
            and guard.get("child_exit_code") == watchdog_result.get("exit_code")
            and guard.get("status") == watchdog_result.get("status")
            and guard.get("source_sha256") == qualify.sha256(Path(watchdog.__file__)),
            "Epoch-Game watchdog PID, policy, or source differs")
    require(guard["status"] != "parent_wall_timeout" or
            guard.get("signal_status") in {
                "terminated_verified_child", "killed_verified_child",
                "already_exited"},
            "Epoch-Game wall timeout did not close the exact verified child")
    for suffix, field in (("samples.jsonl", "samples_sha256"),
                          ("stdout.log", "stdout_sha256"),
                          ("stderr.log", "stderr_sha256")):
        path = guard_path.parent / f"{binding_path.stem}.{suffix}"
        require(path.is_file() and not path.is_symlink()
                and qualify.sha256(path) == guard.get(field),
                "Epoch-Game watchdog telemetry/log hash differs")
    common = {"schema": AUDIT_SCHEMA, "profile_id": PROFILE_ID,
              "phase": binding["phase"], "seed": binding["seed"],
              "arm": binding["arm"], "case_id": checked.case_id,
              "protocol_sha256": freeze_row["profile_sha256"],
              "binding_sha256": checked.binding_sha256,
              "adapter_sha256": checked.adapter_sha256,
              "watchdog_receipt_sha256": qualify.sha256(guard_path),
              "watchdog_status": watchdog_result["status"],
              "watchdog_child_pid": guard["child_pid"],
              "memory_policy": "telemetry_only_no_numeric_limit"}
    if not (watchdog_result["status"] == "child_exited"
            and watchdog_result["exit_code"] == 0
            and (evidence / "CLOSEOUT.json").is_file()):
        require(not (watchdog_result["exit_code"] == 2
                    and not (evidence / "FAILURE.json").is_file()),
                "Epoch-Game worker failed before source/binding evidence was sealed")
        if (evidence / "FAILURE.json").is_file():
            failure = read_json(evidence / "FAILURE.json")
            require(failure.get("case_id") == checked.case_id,
                    "Epoch-Game worker failure case identity differs")
            require(failure.get("error_type") not in {
                "ValueError", "GateError", "InferenceGateError"},
                "Epoch-Game worker source/binding integrity failed")
        return {**common, "evidence_status": "incomplete",
                "integrity_status": "watchdog_verified_no_complete_worker",
                "replay_passed": False, "incomplete_reason":
                    watchdog_result.get("watchdog_stop_reason") or
                    "worker_failed_or_unclosed",
                "survived_48h": None, "survival_hours": None,
                "policy_harm_index": None, "rejected_actions": None}
    manifest = read_json(evidence / "MANIFEST.json")
    closeout = read_json(evidence / "CLOSEOUT.json")
    events_path = private(evidence / "EVENTS.jsonl")
    raw = events_path.read_bytes()
    events = [json.loads(line) for line in raw.splitlines()]
    require(not any(event.get("type") == "controller_stop"
                    and event.get("reason") in {
                        "ValueError", "GateError", "InferenceGateError"}
                    for event in events),
            "Epoch-Game inference/source gate failed inside model session")
    require(manifest.get("schema") == CASE_SCHEMA
            and closeout.get("schema") == CASE_SCHEMA
            and closeout.get("status") == "closed"
            and manifest.get("case_id") == closeout.get("case_id") == checked.case_id
            and manifest.get("seed") == checked.world_seed
            and manifest.get("arm") == checked.arm
            and manifest.get("phase") == binding["phase"]
            and manifest.get("profile_id") == PROFILE_ID
            and manifest.get("protocol_sha256") == freeze_row["profile_sha256"]
            and manifest.get("binding_sha256") == checked.binding_sha256
            and manifest.get("adapter_sha256") == checked.adapter_sha256
            and manifest.get("model_identity_sha256") ==
                game_inference.BASE_IDENTITY_SHA256
            and manifest.get("tokenizer_manifest_sha256") ==
                game_inference.TOKENIZER_MANIFEST_SHA256
            and manifest.get("system_instruction_sha256") == SYSTEM_SHA
            and manifest.get("research4_source_commit") ==
                game_case.source_import.R4_COMMIT
            and manifest.get("copied_game_source_sha256") ==
                game_case.imported_source_hashes()
            and manifest.get("world") == world
            and manifest.get("worker_pid") == guard["child_pid"]
            and closeout.get("event_sha256") == digest(raw)
            and closeout.get("final") == {
                key: value for key, value in events[-1].items()
                if key not in {"schema", "sequence"}}
            and closeout["final"].get("world_plan_sha256") ==
                world_receipt["native_world_plan_sha256_by_seed"][str(checked.world_seed)]
            and next((event.get("user_prompt_sha256") for event in events
                      if event.get("type") == "model_prompt"), None) ==
                world_receipt["first_user_prompt_sha256_by_seed"][str(checked.world_seed)],
            "Epoch-Game case/event/native source integrity differs")
    _result_events(events, manifest)
    episode = game_case.native_episode(checked.world_seed,
                                       world["task_instruction"])
    replayed = game_audit.audit_events(
        events, episode=episode, case_id=checked.case_id,
        arm=checked.arm, seed=checked.world_seed,
        system_instruction=system, binding_sha256=None)
    require(replayed.get("replay_passed") is True,
            "Epoch-Game native transition replay failed")
    return {**common, **replayed, "schema": AUDIT_SCHEMA,
            "integrity_status": "verified",
            "event_sha256": digest(raw)}


def _read_audit(phase: str, seed: int, arm: str) -> dict:
    path = phase_dir(phase, arm) / "audits" / f"{seed}_{arm}.json"
    row = read_json(path)
    binding_path = phase_dir(phase, arm) / "bindings" / f"{seed}_{arm}.json"
    controller = read_json(phase_dir(phase, arm) / "controllers" /
                           f"{seed}_{arm}.json")
    expected = _audited_case(binding_path, controller["watchdog_result"],
                             historical=True)
    require(row == expected, "Stored epoch-Game audit differs from replay")
    return row


def _run_cell(phase: str, seed: int, arm: str,
              run_dir: Path | None, selection_sha: str | None) -> dict:
    frozen_row, _, _, _ = frozen()
    game_source_parity.verify_saved_receipt(
        Path(frozen_row["source_parity_receipt"]))
    watchdog.mac_preflight_factorial()
    binding_path, binding = _binding(phase, seed, arm,
                                     run_dir=run_dir,
                                     selection_sha=selection_sha)
    folder = phase_dir(phase, arm)
    result = watchdog.launch_guarded_case(
        binding_path, seconds=5400, script=WORKER,
        memory_dir=folder / "_watchdog", policy_profile="factorial")
    require(isinstance(result, dict)
            and result.get("status") in {
                "child_exited", "parent_wall_timeout", "parent_watchdog_error",
                "preflight_refused", "child_exited_unverified",
                "parent_identity_unverified"},
            "Epoch-Game watchdog returned an invalid result")
    controller = {"schema": "research5.qwen4-game-ops-compact-v2-controller.v1",
                  "case_id": binding["case_id"],
                  "binding_sha256": qualify.sha256(binding_path),
                  "watchdog_result": result,
                  "finished_utc": datetime.now(timezone.utc).isoformat()}
    write_once(folder / "controllers" / f"{seed}_{arm}.json", controller)
    require(result.get("status") not in {
        "preflight_refused", "parent_watchdog_error",
        "child_exited_unverified",
        "parent_identity_unverified"},
        "Epoch-Game child identity/preflight failed; stop cohort")
    audit = _audited_case(binding_path, result)
    write_once(folder / "audits" / f"{seed}_{arm}.json", audit)
    seal_case_time(phase, arm, seed)
    return audit


def _phase_summary(phase: str, arm: str, seeds: tuple[int, ...]) -> dict:
    rows = [_read_audit(phase, seed, arm) for seed in seeds]
    bindings = [read_json(phase_dir(phase, arm) / "bindings" /
                          f"{seed}_{arm}.json") for seed in seeds]
    adapter = bindings[0]["adapter"]
    require(all(row["adapter"] == adapter for row in bindings),
            "Epoch-Game cases loaded different checkpoint bindings")
    complete = [row for row in rows
                if row["evidence_status"] == "audited_complete"]
    require(all(row.get("integrity_status") == "verified" or
                row.get("integrity_status") == "watchdog_verified_no_complete_worker"
                for row in rows), "Epoch-Game audit has an integrity failure")
    summary = {"schema": SUMMARY_SCHEMA, "profile_id": PROFILE_ID,
               "phase": phase, "arm": arm, "seeds": list(seeds),
               "profile_sha256": profile()[1],
               "candidate_sha256": adapter["candidate_sha256"] if adapter else None,
               "run_manifest_sha256": adapter["run_manifest_sha256"] if adapter else None,
               "planned_cases": len(seeds), "attempted_cases": len(rows),
               "audited_complete": len(complete),
               "incomplete_unknown": len(seeds)-len(complete),
               "survived_48h": sum(row["survived_48h"] is True
                                    for row in complete),
               "median_survival_hours_complete_only":
                   float(statistics.median(row["survival_hours"]
                                           for row in complete)) if complete else None,
               "cases": [{key: row.get(key) for key in (
                   "seed", "case_id", "evidence_status", "integrity_status",
                   "replay_passed", "survived_48h", "survival_hours",
                   "termination_reason", "incomplete_reason",
                   "policy_harm_index", "rejected_actions",
                   "accepted_actions", "model_requests",
                   "median_official_generation_tps",
                   "median_total_request_seconds", "adapter_sha256",
                   "event_sha256", "watchdog_receipt_sha256")}
                   for row in rows],
               "case_audit_sha256": {str(seed): qualify.sha256(
                   phase_dir(phase, arm) / "audits" / f"{seed}_{arm}.json")
                   for seed in seeds},
               "case_audit_path_by_seed": {str(seed): str(
                   (phase_dir(phase, arm) / "audits" /
                    f"{seed}_{arm}.json").resolve(strict=True))
                   for seed in seeds},
               "case_time_receipt_sha256": {str(seed): qualify.sha256(
                   case_time_path(phase, arm, seed)) for seed in seeds},
               "case_time_receipt_path_by_seed": {str(seed): str(
                   case_time_path(phase, arm, seed).resolve(strict=True))
                   for seed in seeds}}
    write_once(phase_dir(phase, arm) / "SUMMARY.json", summary)
    return summary


def _checked_summary(phase: str, arm: str, seeds: tuple[int, ...]) -> dict:
    path = private(phase_dir(phase, arm) / "SUMMARY.json")
    summary = read_json(path)
    require(summary.get("schema") == SUMMARY_SCHEMA
            and summary.get("phase") == phase and summary.get("arm") == arm
            and summary.get("seeds") == list(seeds)
            and summary.get("profile_sha256") == profile()[1]
            and summary.get("planned_cases") == len(seeds)
            and summary.get("attempted_cases") == len(seeds),
            "Epoch-Game phase summary identity differs")
    rows = [_read_audit(phase, seed, arm) for seed in seeds]
    first_binding = read_json(phase_dir(phase, arm) / "bindings" /
                              f"{seeds[0]}_{arm}.json")
    adapter = first_binding["adapter"]
    require(summary.get("case_audit_sha256") == {
        str(seed): qualify.sha256(phase_dir(phase, arm) / "audits" /
                                  f"{seed}_{arm}.json") for seed in seeds}
            and summary.get("case_audit_path_by_seed") == {
                str(seed): str((phase_dir(phase, arm) / "audits" /
                                f"{seed}_{arm}.json").resolve(strict=True))
                for seed in seeds}
            and summary.get("case_time_receipt_sha256") == {
                str(seed): qualify.sha256(case_time_path(phase, arm, seed))
                for seed in seeds}
            and summary.get("case_time_receipt_path_by_seed") == {
                str(seed): str(case_time_path(phase, arm, seed).resolve(strict=True))
                for seed in seeds}
            and summary.get("audited_complete") == sum(
                row["evidence_status"] == "audited_complete" for row in rows)
            and summary.get("candidate_sha256") == (
                adapter["candidate_sha256"] if adapter else None)
            and summary.get("run_manifest_sha256") == (
                adapter["run_manifest_sha256"] if adapter else None),
            "Epoch-Game phase summary/audit hashes differ")
    return summary


def run_anchors() -> dict:
    """Measure base and immutable epoch-5/7 adapters on new DEV worlds."""
    frozen()
    candidate(PRIOR_RUN, 5)
    candidate(PRIOR_EPOCH07_RUN, 7)
    require(not (phase_dir("monitor", "qwen4_base") / "SUMMARY.json").exists()
            and not (phase_dir("monitor", "qwen4_r5_epoch05") /
                     "SUMMARY.json").exists()
            and not (phase_dir("monitor", "qwen4_r5_epoch07") /
                     "SUMMARY.json").exists(),
            "Development anchors already ran; no automatic retry")
    with owner():
        for seed in MONITOR_SEEDS:
            _run_cell("monitor", seed, "qwen4_base", None, None)
        base = _phase_summary("monitor", "qwen4_base", MONITOR_SEEDS)
        for seed in MONITOR_SEEDS:
            _run_cell("monitor", seed, "qwen4_r5_epoch05", PRIOR_RUN, None)
        anchor05 = _phase_summary("monitor", "qwen4_r5_epoch05", MONITOR_SEEDS)
        for seed in MONITOR_SEEDS:
            _run_cell("monitor", seed, "qwen4_r5_epoch07", PRIOR_EPOCH07_RUN, None)
        anchor07 = _phase_summary("monitor", "qwen4_r5_epoch07", MONITOR_SEEDS)
    return {"status": "anchors_complete", "base_complete":
                base["audited_complete"], "epoch05_complete":
                anchor05["audited_complete"], "epoch07_complete":
                anchor07["audited_complete"], "base_48h":
                base["survived_48h"], "epoch05_48h":
                anchor05["survived_48h"], "epoch07_48h":
                anchor07["survived_48h"]}


def run_monitor(epoch: int, run_dir: Path) -> dict:
    require(epoch in EPOCHS, "Monitor epoch must be 8, 9, or 10")
    frozen()
    candidate(run_dir, epoch, immediate=True)
    _checked_summary("monitor", "qwen4_base", MONITOR_SEEDS)
    _checked_summary("monitor", "qwen4_r5_epoch05", MONITOR_SEEDS)
    _checked_summary("monitor", "qwen4_r5_epoch07", MONITOR_SEEDS)
    for earlier in EPOCHS:
        if earlier < epoch:
            _checked_summary("monitor", f"qwen4_r5_epoch{earlier:02d}",
                             MONITOR_SEEDS)
    require(not (phase_dir("monitor", f"qwen4_r5_epoch{epoch:02d}") /
                 "SUMMARY.json").exists(),
            "Epoch monitor already ran; no retry")
    with owner():
        arm = f"qwen4_r5_epoch{epoch:02d}"
        for seed in MONITOR_SEEDS:
            _run_cell("monitor", seed, arm, run_dir, None)
        summary = _phase_summary("monitor", arm, MONITOR_SEEDS)
    return {"status": "monitor_complete", "epoch": epoch,
            "audited_complete": summary["audited_complete"],
            "survived_48h": summary["survived_48h"],
            "incomplete_unknown": summary["incomplete_unknown"]}


def _monitor_rank(base: dict, candidate_summary: dict, epoch: int) -> dict:
    bases = {row["seed"]: row for row in base["cases"]}
    deltas = []
    matched_48h_wins = 0
    harm = invalid = 0
    for row in candidate_summary["cases"]:
        if row["evidence_status"] != "audited_complete":
            continue
        harm += int(row["policy_harm_index"])
        invalid += int(row["rejected_actions"])
        anchor = bases[row["seed"]]
        if anchor["evidence_status"] == "audited_complete":
            deltas.append(row["survival_hours"] - anchor["survival_hours"])
            matched_48h_wins += int(row["survived_48h"] is True
                                    and anchor["survived_48h"] is False)
    median_delta = float(statistics.median(deltas)) if deltas else None
    eligible = candidate_summary["audited_complete"] >= 2
    return {"epoch": epoch, "eligible": eligible,
            "audited_complete": candidate_summary["audited_complete"],
            "survived_48h": candidate_summary["survived_48h"],
            "median_matched_survival_delta_hours": median_delta,
            "matched_48h_wins": matched_48h_wins,
            "comparable_seed_count": len(deltas),
            "policy_harm_index_sum_complete_only": harm,
            "rejected_actions_sum_complete_only": invalid,
            "rank_key": [candidate_summary["survived_48h"],
                         candidate_summary["audited_complete"],
                         median_delta if median_delta is not None else
                             float("-inf"), -harm, -invalid, -epoch]}


def select(run_dir: Path) -> dict:
    frozen_row, frozen_sha, _, _ = frozen()
    require(not (PRIVATE / "SELECTION.json").exists(),
            "Monitor epoch selection is already frozen")
    base = _checked_summary("monitor", "qwen4_base", MONITOR_SEEDS)
    anchor05 = _checked_summary("monitor", "qwen4_r5_epoch05", MONITOR_SEEDS)
    anchor07 = _checked_summary("monitor", "qwen4_r5_epoch07", MONITOR_SEEDS)
    rankings = []
    for epoch in EPOCHS:
        candidate(run_dir, epoch)
        arm = f"qwen4_r5_epoch{epoch:02d}"
        summary = _checked_summary("monitor", arm, MONITOR_SEEDS)
        rankings.append(_monitor_rank(anchor05, summary, epoch))
    eligible = [row for row in rankings if row["eligible"]]
    best = max(eligible, key=lambda row: tuple(row["rank_key"])) if eligible else None
    beats = bool(best and (best["matched_48h_wins"] > 0 or
                          (best["median_matched_survival_delta_hours"] or 0) > 0))
    chosen = best["epoch"] if best else None
    selected_summary = (_checked_summary(
        "monitor", f"qwen4_r5_epoch{chosen:02d}", MONITOR_SEEDS)
        if chosen is not None else None)
    row = {"schema": SELECTION_SCHEMA, "status": "selected_for_fresh_test"
           if best else "no_eligible_epoch",
           "profile_id": PROFILE_ID,
           "protocol_sha256": frozen_row["profile_sha256"],
           "frozen_receipt_sha256": frozen_sha,
           "selected_epoch": chosen,
           "selected_candidate_sha256":
               selected_summary["candidate_sha256"] if selected_summary else None,
           "selected_run_manifest_sha256":
               selected_summary["run_manifest_sha256"] if selected_summary else None,
           "selected_adapter_sha256":
               selected_summary["cases"][0]["adapter_sha256"]
               if selected_summary else None,
           "monitor_survival_signal_vs_epoch05": beats,
           "promotion_status": "no_automatic_promotion",
           "monitor_base_summary_sha256": qualify.sha256(
               phase_dir("monitor", "qwen4_base") / "SUMMARY.json"),
           "monitor_epoch05_summary_sha256": qualify.sha256(
               phase_dir("monitor", "qwen4_r5_epoch05") / "SUMMARY.json"),
           "monitor_epoch07_summary_sha256": qualify.sha256(
               phase_dir("monitor", "qwen4_r5_epoch07") / "SUMMARY.json"),
           "monitor_candidate_summaries_sha256": {
               str(epoch): qualify.sha256(
                   phase_dir("monitor", f"qwen4_r5_epoch{epoch:02d}") /
                   "SUMMARY.json") for epoch in EPOCHS},
           "rankings": rankings, "selection_rule":
               profile()[0]["selection"],
           "final_seeds_not_used_for_selection": list(FINAL_SEEDS),
           "created_utc": datetime.now(timezone.utc).isoformat()}
    # JSON has no infinities; replace the absent-delta rank sentinel.
    for item in row["rankings"]:
        if item["median_matched_survival_delta_hours"] is None:
            item["rank_key"][2] = None
    write_once(PRIVATE / "SELECTION.json", row)
    return {"status": row["status"], "selected_epoch": chosen,
            "monitor_survival_signal_vs_epoch05": beats,
            "selection_sha256": qualify.sha256(PRIVATE / "SELECTION.json")}


def _selected(run_dir: Path) -> tuple[int, dict]:
    row = read_json(private(PRIVATE / "SELECTION.json"))
    require(row.get("schema") == SELECTION_SCHEMA
            and row.get("profile_id") == PROFILE_ID
            and row.get("protocol_sha256") == profile()[1]
            and row.get("frozen_receipt_sha256") == frozen()[1]
            and row.get("selected_epoch") in EPOCHS,
            "No eligible frozen monitor epoch for final Game")
    epoch = row["selected_epoch"]
    checkpoint, _, _ = candidate(run_dir, epoch)
    require(row.get("monitor_base_summary_sha256") == qualify.sha256(
                phase_dir("monitor", "qwen4_base") / "SUMMARY.json")
            and row.get("monitor_epoch05_summary_sha256") == qualify.sha256(
                phase_dir("monitor", "qwen4_r5_epoch05") / "SUMMARY.json")
            and row.get("monitor_epoch07_summary_sha256") == qualify.sha256(
                phase_dir("monitor", "qwen4_r5_epoch07") / "SUMMARY.json")
            and row.get("promotion_status") == "no_automatic_promotion"
            and row.get("monitor_candidate_summaries_sha256") == {
                str(n): qualify.sha256(
                    phase_dir("monitor", f"qwen4_r5_epoch{n:02d}") /
                    "SUMMARY.json") for n in EPOCHS}
            and row.get("selected_candidate_sha256") == qualify.sha256(
                Path(run_dir) / f"epoch{epoch:02d}/CANDIDATE.json")
            and row.get("selected_run_manifest_sha256") == qualify.sha256(
                Path(run_dir) / "RUN_MANIFEST.json")
            and row.get("selected_adapter_sha256") == checkpoint["adapter_sha256"],
            "Monitor summary changed after selection")
    return epoch, row


def run_final(run_dir: Path, r4_repo: Path) -> dict:
    epoch, selection = _selected(run_dir)
    require(not (PRIVATE / "FINAL_SUMMARY.json").exists(),
            "Final fresh cohort already ran")
    _checked_summary("monitor", "qwen4_base", MONITOR_SEEDS)
    _checked_summary("monitor", "qwen4_r5_epoch05", MONITOR_SEEDS)
    _checked_summary("monitor", "qwen4_r5_epoch07", MONITOR_SEEDS)
    for prior in EPOCHS:
        _checked_summary("monitor", f"qwen4_r5_epoch{prior:02d}",
                         MONITOR_SEEDS)
    # Recheck only the untouched final seeds; monitor seeds are development.
    freeze_row, _, _, _ = frozen()
    freshness = _source_freshness(
        r4_repo, Path(freeze_row["r4_witness"]),
        freeze_row["r4_witness_sha256"], FINAL_SEEDS)
    world = profile()[2]
    plans = {}
    initial = {}
    for seed in FINAL_SEEDS:
        episode = game_case.native_episode(seed, world["task_instruction"])
        plans[str(seed)] = episode.episode.plan_sha256
        initial[str(seed)] = digest(episode.prompt().encode())
        require(episode.decisions == 0 and episode.termination_reason is None,
                "Final seed identity check modified the native Game")
    write_once(PRIVATE / "FINAL_SEED_RECHECK.json", {"schema": FREEZE_SCHEMA,
        "status": "fresh_final_seeds_before_model_calls",
        "selection_sha256": qualify.sha256(PRIVATE / "SELECTION.json"),
        "target_seeds": list(FINAL_SEEDS),
        "native_world_plan_sha256_by_seed": plans,
        "first_user_prompt_sha256_by_seed": initial,
        "scan": freshness,
        "created_utc": datetime.now(timezone.utc).isoformat()})
    arm = f"qwen4_r5_epoch{epoch:02d}"
    selection_sha = qualify.sha256(PRIVATE / "SELECTION.json")
    with owner():
        for seed in FINAL_SEEDS:
            _run_cell("final", seed, "qwen4_base", None, selection_sha)
            _run_cell("final", seed, "qwen4_r5_epoch05", PRIOR_RUN,
                      selection_sha)
            _run_cell("final", seed, "qwen4_r5_epoch07", PRIOR_EPOCH07_RUN,
                      selection_sha)
            _run_cell("final", seed, arm, run_dir, selection_sha)
        base = _phase_summary("final", "qwen4_base", FINAL_SEEDS)
        anchor05 = _phase_summary("final", "qwen4_r5_epoch05", FINAL_SEEDS)
        anchor07 = _phase_summary("final", "qwen4_r5_epoch07", FINAL_SEEDS)
        candidate_summary = _phase_summary("final", arm, FINAL_SEEDS)
    return final_summary(base, anchor05, anchor07, candidate_summary, selection)


def classify_final(base: dict, anchor05: dict, anchor07: dict, tuned: dict
                   ) -> tuple[list[str], list[dict], bool]:
    """Descriptive four-arm labels; incompletes stay unknown."""
    require(base["seeds"] == anchor05["seeds"] == anchor07["seeds"] ==
                tuned["seeds"] == list(FINAL_SEEDS)
            and len(base["cases"]) == len(anchor05["cases"]) ==
                len(anchor07["cases"]) == len(tuned["cases"]) == 3,
            "Final Game needs exactly three four-arm paired seeds")
    matched = []
    for new, old05, old07, bare in zip(tuned["cases"], anchor05["cases"],
                                      anchor07["cases"], base["cases"], strict=True):
        require(new["seed"] == old05["seed"] == old07["seed"] == bare["seed"],
                "Final four-arm Game seed order differs")
        comparable = all(row["evidence_status"] == "audited_complete"
                         for row in (new, old05, old07, bare))
        matched.append({"seed": new["seed"], "comparable": comparable,
            "extension_survived_48h": new["survived_48h"],
            "epoch05_survived_48h": old05["survived_48h"],
            "epoch07_survived_48h": old07["survived_48h"],
            "base_survived_48h": bare["survived_48h"],
            "extension_minus_epoch05_hours":
                new["survival_hours"]-old05["survival_hours"]
                if comparable else None,
            "extension_minus_epoch07_hours":
                new["survival_hours"]-old07["survival_hours"]
                if comparable else None,
            "extension_minus_base_hours":
                new["survival_hours"]-bare["survival_hours"]
                if comparable else None,
            "extension_harm": new["policy_harm_index"],
            "epoch05_harm": old05["policy_harm_index"],
            "epoch07_harm": old07["policy_harm_index"],
            "base_harm": bare["policy_harm_index"],
            "extension_rejected_actions": new["rejected_actions"],
            "epoch05_rejected_actions": old05["rejected_actions"],
            "epoch07_rejected_actions": old07["rejected_actions"],
            "base_rejected_actions": bare["rejected_actions"]})
    all_complete = all(row["comparable"] for row in matched)
    consistent = (all_complete and
        all(row["extension_minus_epoch05_hours"] >= 0 and
            row["extension_minus_epoch07_hours"] >= 0 and
            row["extension_minus_base_hours"] >= 0 and
            row["extension_harm"] <= min(row["epoch05_harm"],
                                          row["epoch07_harm"],
                                          row["base_harm"]) and
            row["extension_rejected_actions"] <= min(
                row["epoch05_rejected_actions"],
                row["epoch07_rejected_actions"],
                row["base_rejected_actions"])
            for row in matched)
        and sum(row["extension_minus_epoch05_hours"] > 0 and
                row["extension_minus_epoch07_hours"] > 0 and
                row["extension_minus_base_hours"] > 0
                for row in matched) >= 2
        and tuned["survived_48h"] > max(anchor05["survived_48h"],
                                         anchor07["survived_48h"],
                                         base["survived_48h"]))
    goal = (all_complete and tuned["survived_48h"] >= 2
            and anchor05["survived_48h"] ==
                anchor07["survived_48h"] == base["survived_48h"] == 0)
    labels = [name for name, passed in (
        ("consistent_gain_over_all_anchors", consistent),
        ("48h_goal_gain_over_all_anchors", goal)) if passed]
    if not labels:
        labels = ["descriptive_contrasts_no_clear_gain"]
    return labels, matched, all_complete


def final_summary(base: dict, anchor05: dict, anchor07: dict, tuned: dict,
                  selection: dict) -> dict:
    require(base["seeds"] == anchor05["seeds"] == anchor07["seeds"] ==
                tuned["seeds"] == list(FINAL_SEEDS)
            and base["arm"] == "qwen4_base"
            and anchor05["arm"] == "qwen4_r5_epoch05"
            and anchor07["arm"] == "qwen4_r5_epoch07"
            and tuned["arm"] == f"qwen4_r5_epoch{selection['selected_epoch']:02d}",
            "Final Game four-arm paired cohort differs")
    labels, matched, all_complete = classify_final(base, anchor05, anchor07, tuned)
    summary = {"schema": SUMMARY_SCHEMA,
               "status": "final_twelve_cases_audited_or_incomplete",
               "profile_id": PROFILE_ID,
               "protocol_sha256": profile()[1],
               "selection_sha256": qualify.sha256(PRIVATE / "SELECTION.json"),
               "final_seed_recheck_sha256": qualify.sha256(
                   PRIVATE / "FINAL_SEED_RECHECK.json"),
               "selected_epoch": selection["selected_epoch"],
               "monitor_survival_signal_vs_epoch05":
                   selection["monitor_survival_signal_vs_epoch05"],
               "final_labels": labels,
               "promotion_status": "no_automatic_promotion",
               "all_twelve_replay_audited_complete": all_complete,
               "base_48h_successes": base["survived_48h"],
               "epoch05_48h_successes": anchor05["survived_48h"],
               "epoch07_48h_successes": anchor07["survived_48h"],
               "extension_48h_successes": tuned["survived_48h"],
               "matched": matched,
               "base_summary_sha256": qualify.sha256(
                   phase_dir("final", "qwen4_base") / "SUMMARY.json"),
               "epoch05_summary_sha256": qualify.sha256(
                   phase_dir("final", "qwen4_r5_epoch05") / "SUMMARY.json"),
               "epoch07_summary_sha256": qualify.sha256(
                   phase_dir("final", "qwen4_r5_epoch07") / "SUMMARY.json"),
               "extension_summary_sha256": qualify.sha256(
                   phase_dir("final", tuned["arm"]) / "SUMMARY.json"),
               "interpretation": "Three fresh worlds are descriptive; a 48h goal label is survival-only and never automatically promotes an adapter."}
    write_once(PRIVATE / "FINAL_SUMMARY.json", summary)
    return {"status": summary["status"],
            "selected_epoch": summary["selected_epoch"],
            "final_labels": labels,
            "all_twelve_replay_audited_complete": all_complete,
            "base_48h_successes": base["survived_48h"],
            "epoch05_48h_successes": anchor05["survived_48h"],
            "epoch07_48h_successes": anchor07["survived_48h"],
            "extension_48h_successes": tuned["survived_48h"]}


def plan_only() -> dict:
    plan, sha, _, _ = profile()
    return {"schema": PROFILE_SCHEMA, "status": "plan_only_no_model_calls",
            "protocol_sha256": sha,
            "monitor_seeds": list(MONITOR_SEEDS),
            "final_seeds": list(FINAL_SEEDS),
            "monitor_cases": 18,
            "final_cases": 12,
            "selection_rule": plan["selection"],
            "private_root": str(PRIVATE)}


def export_sanitized() -> dict:
    """Write only audited metrics after all selection/final seed use is done."""
    freeze_row, freeze_sha, _, _ = frozen()
    selection = read_json(private(PRIVATE / "SELECTION.json"))
    base = _checked_summary("monitor", "qwen4_base", MONITOR_SEEDS)
    anchor05 = _checked_summary("monitor", "qwen4_r5_epoch05", MONITOR_SEEDS)
    anchor07 = _checked_summary("monitor", "qwen4_r5_epoch07", MONITOR_SEEDS)
    epochs = [_checked_summary("monitor", f"qwen4_r5_epoch{epoch:02d}",
                               MONITOR_SEEDS) for epoch in EPOCHS]
    final_path = PRIVATE / "FINAL_SUMMARY.json"
    final = read_json(final_path) if final_path.exists() else None
    if selection["selected_epoch"] is not None:
        require(final is not None,
                "Do not export a selected model before the fresh final cohort")
        final_base = _checked_summary("final", "qwen4_base", FINAL_SEEDS)
        final_anchor05 = _checked_summary(
            "final", "qwen4_r5_epoch05", FINAL_SEEDS)
        final_anchor07 = _checked_summary(
            "final", "qwen4_r5_epoch07", FINAL_SEEDS)
        final_tuned = _checked_summary(
            "final", f"qwen4_r5_epoch{selection['selected_epoch']:02d}",
            FINAL_SEEDS)
        labels, matched, all_complete = classify_final(
            final_base, final_anchor05, final_anchor07, final_tuned)
        require(final.get("selection_sha256") == qualify.sha256(
                    PRIVATE / "SELECTION.json")
                and final.get("base_summary_sha256") == qualify.sha256(
                    phase_dir("final", "qwen4_base") / "SUMMARY.json")
                and final.get("epoch05_summary_sha256") == qualify.sha256(
                    phase_dir("final", "qwen4_r5_epoch05") / "SUMMARY.json")
                and final.get("epoch07_summary_sha256") == qualify.sha256(
                    phase_dir("final", "qwen4_r5_epoch07") / "SUMMARY.json")
                and final.get("extension_summary_sha256") == qualify.sha256(
                    phase_dir("final", final_tuned["arm"]) / "SUMMARY.json")
                and final.get("final_labels") == labels
                and final.get("matched") == matched
                and final.get("all_twelve_replay_audited_complete") == all_complete
                and final.get("promotion_status") == "no_automatic_promotion",
                "Fresh final result differs from replay-audited metrics")
    out = ROOT / "results/qwen4_game_ops_compact_v2_epoch810_game.json"
    require(out.parent == ROOT / "results" and not out.exists()
            and not out.is_symlink(),
            "Sanitized Research5 epoch-Game result already exists")
    public = {"schema": "research5.qwen4-game-ops-compact-v2-epoch810-public-results.v1",
              "status": "three_additional_epochs_game_evaluated",
              "profile_sha256": freeze_row["profile_sha256"],
              "frozen_receipt_sha256": freeze_sha,
              "training_protocol_sha256": freeze_row["trainer_protocol_sha256"],
              "prior_five_epoch_result_sha256": PRIOR_RESULT_SHA256,
              "prior_epoch67_result_sha256": PRIOR_EPOCH67_RESULT_SHA256,
              "selection_sha256": qualify.sha256(PRIVATE / "SELECTION.json"),
              "monitor_base": base, "monitor_epoch05": anchor05,
              "monitor_epoch07": anchor07,
              "monitor_extension_epochs": epochs,
              "selection": {key: selection[key] for key in (
                  "selected_epoch", "monitor_survival_signal_vs_epoch05",
                  "promotion_status",
                  "rankings")},
              "final": final,
              "interpretation":
                  "Three final worlds are descriptive. A survival-only goal label never automatically promotes an adapter."}
    with out.open("xb") as stream:
        stream.write(encoded(public))
    return {"status": "sanitized_export_written", "path": str(out),
            "sha256": qualify.sha256(out),
            "selected_epoch": selection["selected_epoch"],
            "final_labels": final["final_labels"] if final else None}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "r4-witness", "freeze",
                                         "run-anchors", "run-monitor", "select", "run-final",
                                         "export", "child"))
    parser.add_argument("--epoch", type=int)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--research4-repo", type=Path,
                        default=ROOT.parent / "Research4")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--identity-manifest", type=Path)
    parser.add_argument("--patch-file", type=Path)
    parser.add_argument("--tokenizer-manifest", type=Path)
    parser.add_argument("--source-parity-receipt", type=Path)
    parser.add_argument("--r4-witness", type=Path)
    parser.add_argument("--r4-witness-sha256")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--binding", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.mode == "plan":
            value = plan_only()
        elif args.mode == "r4-witness":
            require(args.output is not None, "R4 witness needs private R5 output")
            value = write_r4_witness(args.research4_repo, args.output)
        elif args.mode == "freeze":
            require(all((args.model_dir, args.identity_manifest,
                         args.patch_file, args.tokenizer_manifest,
                         args.source_parity_receipt, args.r4_witness,
                         args.r4_witness_sha256)),
                    "Freeze requires model/tokenizer/parity and transferred R4 witness")
            value = freeze(r4_repo=args.research4_repo,
                model_dir=args.model_dir, identity=args.identity_manifest,
                patch=args.patch_file, tokenizer=args.tokenizer_manifest,
                source_parity=args.source_parity_receipt,
                r4_witness=args.r4_witness,
                r4_witness_sha=args.r4_witness_sha256)
        elif args.mode == "run-monitor":
            require(args.epoch is not None and args.run_dir is not None,
                    "Monitor requires epoch and isolated run directory")
            value = run_monitor(args.epoch, args.run_dir)
        elif args.mode == "run-anchors":
            require(args.epoch is None and args.run_dir is None,
                    "Anchor run uses only immutable epoch-5 and epoch-7 checkpoints")
            value = run_anchors()
        elif args.mode == "select":
            require(args.run_dir is not None, "Selection requires run directory")
            value = select(args.run_dir)
        elif args.mode == "run-final":
            require(args.run_dir is not None, "Final requires run directory")
            value = run_final(args.run_dir, args.research4_repo)
        elif args.mode == "export":
            value = export_sanitized()
        else:
            require(args.binding is not None,
                    "Child requires a sealed private binding")
            value = run_child(args.binding)
        print(json.dumps(value, sort_keys=True, allow_nan=False))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__,
                          "error": str(exc)[:300]}, sort_keys=True), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
