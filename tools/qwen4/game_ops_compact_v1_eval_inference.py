"""Pinned base/old/compact adapter boundary for one held-out Game worker PID."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

import game_inference
import game_ops_compact_v1_eval_owner as owner
import game_ops_compact_v1_eval_protocol as profile
import game_ops_compact_v1_eval_seed_freshness as freshness
import qualify


BINDING_SCHEMA = "research5.qwen4-game-ops-compact-v1-eval-binding.v1"
LEASE_OWNER = "qwen4-game-ops-compact-v1-eval"
BASE_KEYS = frozenset({
    "schema", "profile_id", "condition", "case_id", "arm",
    "protocol_sha256", "system_instruction_sha256", "generation",
    "model_dir", "identity_manifest", "patch_file",
    "tokenizer_manifest", "lease_file", "seed_freshness_receipt_path",
    "seed_freshness_receipt_sha256", "adapter",
})
OLD_ADAPTER_KEYS = frozenset({
    "adapter_dir", "candidate_path", "selection_path", "winner_verified_path",
})
NEW_ADAPTER_KEYS = frozenset({
    "adapter_dir", "candidate_path", "run_manifest_path", "result_path",
    "winner_verified_path",
})
_CASE_CLAIMED = False


def require(ok: bool, message: str) -> None:
    if not ok:
        raise game_inference.InferenceGateError(message)


def _path(value: Any, *, directory: bool = False) -> Path:
    return game_inference._path(value, "held-out model input", directory=directory)


def _candidate(adapter: Mapping[str, Any], identity_sha: str) -> tuple[Path, str]:
    require(isinstance(adapter, dict) and set(adapter) == NEW_ADAPTER_KEYS,
            "New held-out adapter needs candidate/run/reload receipts")
    directory = _path(adapter["adapter_dir"], directory=True)
    tensor = _path(str(directory / "adapters.safetensors"))
    config = _path(str(directory / "adapter_config.json"))
    candidate_path = _path(adapter["candidate_path"])
    run_path = _path(adapter["run_manifest_path"])
    result_path = _path(adapter["result_path"])
    winner_path = _path(adapter["winner_verified_path"])
    require(directory.parent == candidate_path.parent / "adapters"
            or directory == candidate_path.parent / "adapters",
            "Held-out candidate adapter directory differs from final epoch")
    candidate = qualify.json_file(candidate_path)
    run = qualify.json_file(run_path)
    result = qualify.json_file(result_path)
    winner = qualify.json_file(winner_path)
    tensor_sha = qualify.sha256(tensor)
    config_sha = qualify.sha256(config)
    run_sha = qualify.sha256(run_path)
    candidate_sha = qualify.sha256(candidate_path)
    result_sha = qualify.sha256(result_path)
    sft_protocol = qualify.ROOT / "protocol/qwen4_game_operations_compact_sft_v1.yaml"
    plan, _, _ = profile.load()
    require(candidate.get("schema") ==
                "research5.qwen4-game-operations-compact-sft-candidate.v1"
            and candidate.get("status") == "complete"
            and candidate.get("candidate_role") == "fixed_final_epoch3"
            and candidate.get("rank") == 16
            and candidate.get("epoch") == 3
            and candidate.get("optimizer_updates") == 768
            and candidate.get("run_manifest_sha256") == run_sha
            and candidate.get("adapter_sha256") == tensor_sha
            and candidate.get("adapter_config_sha256") == config_sha
            and candidate.get("model_identity_sha256") == identity_sha
            and candidate.get("compact_protocol_sha256") ==
                qualify.sha256(sft_protocol)
            and candidate.get("compact_source_manifest_sha256") ==
                plan["heldout"]["source_manifest_sha256"]
            and candidate.get("compact_dataset_manifest_sha256") ==
                plan["training_source"]["private_tokenized_dataset_manifest_sha256"]
            and candidate.get("target_mapping_sha256") ==
                run.get("target_mapping_sha256")
            and Path(str(candidate.get("adapter_path", ""))).resolve() == tensor,
            "Final epoch-3 candidate bytes or identity differ")
    require(run.get("schema") == "research5.qwen4-game-operations-compact-sft-run.v1"
            and run.get("model_identity_sha256") == identity_sha
            and run.get("compact_protocol_sha256") ==
                candidate.get("compact_protocol_sha256")
            and run.get("compact_source_manifest_sha256") ==
                candidate.get("compact_source_manifest_sha256")
            and run.get("compact_dataset_manifest_sha256") ==
                candidate.get("compact_dataset_manifest_sha256")
            and run.get("original_dataset_manifest_sha256") ==
                candidate.get("original_dataset_manifest_sha256")
            and run.get("compact_projection_sha256") ==
                plan["training_source"]["projection_sha256"]
            and result.get("schema") ==
                "research5.qwen4-game-operations-compact-sft-result.v1"
            and result.get("status") == "complete"
            and result.get("run_manifest_sha256") == run_sha
            and result.get("candidate_sha256") == candidate_sha
            and result.get("candidate_path") == str(candidate_path)
            and result.get("fixed_candidate_epoch") == 3
            and result.get("adapter_sha256") == tensor_sha
            and result.get("model_identity_sha256") == identity_sha
            and result.get("compact_protocol_sha256") ==
                candidate.get("compact_protocol_sha256")
            and result.get("compact_source_manifest_sha256") ==
                candidate.get("compact_source_manifest_sha256")
            and result.get("compact_dataset_manifest_sha256") ==
                candidate.get("compact_dataset_manifest_sha256")
            and result.get("optimizer_updates") == 768,
            "Game-operations training run identity differs")
    require(winner.get("schema") ==
                "research5.qwen4-game-operations-compact-sft-reload.v1"
            and winner.get("status") == "verified"
            and winner.get("optimizer_updates") == 0
            and winner.get("candidate_sha256") == candidate_sha
            and winner.get("run_manifest_sha256") == run_sha
            and winner.get("result_sha256") == result_sha
            and winner.get("adapter_sha256") == tensor_sha
            and winner.get("model_identity_sha256") == identity_sha
            and winner.get("compact_protocol_sha256") ==
                candidate.get("compact_protocol_sha256")
            and winner.get("compact_source_manifest_sha256") ==
                candidate.get("compact_source_manifest_sha256")
            and winner.get("compact_dataset_manifest_sha256") ==
                candidate.get("compact_dataset_manifest_sha256"),
            "Game-operations winner reload receipt differs")
    require(float(winner.get("adapter_tensor_max_abs", float("inf"))) == 0.0
            and float(winner.get("fixed_token_logit_max_abs", float("inf"))) <= 1e-3
            and winner.get("development_parity", {}).get("dev_rows_replayed") == 48,
            "Game-operations winner reload tensor or logits did not match")
    return directory, tensor_sha


def validate_binding(binding: Mapping[str, Any], *,
                     require_live_lease: bool = True) -> game_inference.VerifiedBinding:
    profile.load()
    require(isinstance(binding, Mapping) and set(binding) == BASE_KEYS
            and binding.get("schema") == BINDING_SCHEMA
            and binding.get("profile_id") == profile.PROFILE_ID
            and binding.get("condition") == "replica_identity_icl"
            and binding.get("protocol_sha256") == profile.PROTOCOL_SHA256
            and binding.get("system_instruction_sha256") == profile.SYSTEM_SHA256,
            "Held-out binding profile/system identity differs")
    arm, seed = profile.checked_case(str(binding.get("case_id", "")))
    require(binding.get("arm") == arm, "Held-out case arm differs")
    game_inference._verify_generation(binding.get("generation"))
    model_dir = _path(binding.get("model_dir"), directory=True)
    identity = _path(binding.get("identity_manifest"))
    patch = _path(binding.get("patch_file"))
    tokenizer = _path(binding.get("tokenizer_manifest"))
    lease_path = _path(binding.get("lease_file"))
    seed_receipt = _path(binding.get("seed_freshness_receipt_path"))
    seed_sha = binding.get("seed_freshness_receipt_sha256")
    require(isinstance(seed_sha, str) and
            hashlib.sha256(seed_receipt.read_bytes()).hexdigest() == seed_sha,
            "Held-out seed witness SHA differs")
    freshness.verify_receipt(seed_receipt,
        require_current_head=require_live_lease)
    require(qualify.sha256(identity) == game_inference.BASE_IDENTITY_SHA256,
            "Held-out Qwen4 base manifest differs")
    model_identity = qualify.validate_identity(identity, model_dir, patch)
    require(model_identity["revision"] ==
            "f8a506500fc92edbc677b9155bf561745b85d942",
            "Held-out base revision differs")
    game_inference._verify_tokenizer(model_dir, tokenizer)
    if require_live_lease:
        qualify.check_lease(lease_path, model_dir, owner=LEASE_OWNER)
    lease_data = qualify.json_file(lease_path)
    require(lease_data.get("schema") == qualify.LEASE_SCHEMA
            and lease_data.get("owner") == LEASE_OWNER
            and Path(str(lease_data.get("model_dir", ""))).resolve() == model_dir
            and lease_data.get("case_id") == binding["case_id"]
            and lease_data.get("profile_id") == profile.PROFILE_ID
            and lease_data.get("protocol_sha256") == profile.PROTOCOL_SHA256,
            "Held-out case lease identity differs")
    adapter = binding.get("adapter")
    if arm == "qwen4_base":
        require(adapter is None, "Held-out base arm cannot load an adapter")
        adapter_dir = adapter_sha = None
    elif arm == "qwen4_r5_adapter":
        require(isinstance(adapter, dict) and set(adapter) == OLD_ADAPTER_KEYS,
                "Held-out old adapter receipt set differs")
        adapter_dir, adapter_sha = game_inference._verify_adapter(
            adapter, game_inference.BASE_IDENTITY_SHA256)
        require(adapter_sha == profile.OLD_ADAPTER_SHA256,
                "Held-out old selected checkpoint differs")
    else:
        adapter_dir, adapter_sha = _candidate(
            adapter, game_inference.BASE_IDENTITY_SHA256)
        require(adapter_sha != profile.OLD_ADAPTER_SHA256,
                "New candidate unexpectedly equals the old adapter")
    return game_inference.VerifiedBinding(
        case_id=binding["case_id"], arm=arm, world_seed=seed,
        model_dir=model_dir, identity_manifest=identity,
        patch_file=patch, tokenizer_manifest=tokenizer,
        lease_file=lease_path, adapter_dir=adapter_dir,
        adapter_sha256=adapter_sha,
        protocol_sha256=profile.PROTOCOL_SHA256,
        identity_manifest_sha256=game_inference.BASE_IDENTITY_SHA256,
        tokenizer_manifest_sha256=game_inference.TOKENIZER_MANIFEST_SHA256,
        binding_sha256=game_inference._binding_hash(binding),
        profile_id=profile.PROFILE_ID, condition="replica_identity_icl",
        system_instruction_sha256=profile.SYSTEM_SHA256,
        seed_freshness_receipt_path=seed_receipt,
        seed_freshness_receipt_sha256=seed_sha)


def _access(verified: game_inference.VerifiedBinding) -> None:
    owner.verify_child()
    require(verified.seed_freshness_receipt_path is not None and
            qualify.sha256(verified.seed_freshness_receipt_path) ==
                verified.seed_freshness_receipt_sha256,
            "Held-out seed witness changed while model was loaded")
    freshness.verify_receipt(verified.seed_freshness_receipt_path)
    qualify.check_lease(verified.lease_file, verified.model_dir,
                        owner=LEASE_OWNER)
    qualify.check_foreign_workloads()


class Session:
    def __init__(self, inner: game_inference.CaseSession):
        self.inner = inner

    def generate(self, messages: list[dict], turn_index: int) -> dict:
        require(isinstance(messages, list) and len(messages) == 2
                and messages[0].get("role") == "system"
                and messages[1].get("role") == "user"
                and hashlib.sha256(str(messages[0].get("content", "")).encode()).hexdigest()
                    == profile.SYSTEM_SHA256,
                "Held-out system instruction differs before model generation")
        return self.inner.generate(messages, turn_index)

    def close(self) -> None:
        self.inner.close()


def open_case(binding: Mapping[str, Any], *, backend=None) -> Session:
    global _CASE_CLAIMED
    require(not _CASE_CLAIMED, "This PID already loaded a held-out Game case")
    _CASE_CLAIMED = True
    verified = validate_binding(binding)
    host = qualify.host_check()
    _access(verified)
    backend = backend if backend is not None else game_inference.MLXBackend()
    import time
    started = time.perf_counter()
    model, tokenizer = backend.load(verified)
    _access(verified)
    inner = game_inference.CaseSession(
        verified, backend, model, tokenizer,
        time.perf_counter() - started,
        lambda: _access(verified), host)
    return Session(inner)
