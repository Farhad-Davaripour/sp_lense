"""Seal nine private, immutable leases and model bindings for held-out Game."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys

import game_case
import game_ops_compact_v1_eval_inference as inference
import game_ops_compact_v1_eval_protocol as profile
import game_ops_compact_v1_eval_seed_freshness as freshness
import qualify


SCHEMA = "research5.qwen4-game-ops-compact-v1-binding-batch.v1"
ROOT = qualify.STUDY_LOCAL / "game/game_ops_compact_v1_bindings"
REQUIRED = (
    "model_dir", "identity_manifest", "patch_file", "tokenizer_manifest",
    "old_adapter_dir", "old_candidate_path", "old_selection_path",
    "old_winner_verified_path", "new_adapter_dir", "new_candidate_path",
    "new_run_manifest_path", "new_result_path",
    "new_winner_verified_path", "seed_receipt",
    "output_dir",
)


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _private(value: Path, *, directory: bool = False) -> Path:
    path = qualify.within_local(value)
    if directory:
        require(path.is_dir(), "Expected private Research5 directory")
    else:
        qualify.regular_file(path)
    return path


def _target(value: Path) -> Path:
    target = qualify.within_local(value, must_exist=False)
    require(target.parent == ROOT.resolve(strict=False)
            and not target.exists() and not target.is_symlink(),
            "Held-out binding batch must be a fresh private direct child")
    return target


def _write(path: Path, value: dict) -> None:
    with path.open("xb") as stream:
        stream.write(game_case.json_bytes(value))


def plan() -> dict:
    profile.load()
    return {"schema": SCHEMA, "status": "plan_only_no_model_call",
            "lease_seconds": profile.LEASE_SECONDS,
            "cases": profile.cases(), "writes": False}


def build(inputs: dict[str, Path]) -> dict:
    protocol, _, _ = profile.load()
    require(all(name in inputs and inputs[name] is not None for name in REQUIRED),
            "Held-out binding build lacks required inputs")
    qualify.host_check()
    qualify.check_foreign_workloads()
    model_dir = _private(inputs["model_dir"], directory=True)
    identity = _private(inputs["identity_manifest"])
    patch = _private(inputs["patch_file"])
    tokenizer = _private(inputs["tokenizer_manifest"])
    seed_receipt = _private(inputs["seed_receipt"])
    freshness.verify_receipt(seed_receipt)
    old = {"adapter_dir": str(_private(inputs["old_adapter_dir"], directory=True)),
           "candidate_path": str(_private(inputs["old_candidate_path"])),
           "selection_path": str(_private(inputs["old_selection_path"])),
           "winner_verified_path": str(_private(inputs["old_winner_verified_path"]))}
    new = {"adapter_dir": str(_private(inputs["new_adapter_dir"], directory=True)),
           "candidate_path": str(_private(inputs["new_candidate_path"])),
           "run_manifest_path": str(_private(inputs["new_run_manifest_path"])),
           "result_path": str(_private(inputs["new_result_path"])),
           "winner_verified_path": str(_private(inputs["new_winner_verified_path"]))}
    _, old_sha = inference.game_inference._verify_adapter(
        old, inference.game_inference.BASE_IDENTITY_SHA256)
    require(old_sha == profile.OLD_ADAPTER_SHA256,
            "Old selected adapter changed before binding")
    _, new_sha = inference._candidate(
        new, inference.game_inference.BASE_IDENTITY_SHA256)
    require(new_sha != old_sha, "New adapter equals the old checkpoint")
    target = _target(inputs["output_dir"])
    now = datetime.now(timezone.utc)
    expires = now + timedelta(seconds=profile.LEASE_SECONDS)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.mkdir(exist_ok=False)
    leases, meta = target / "_leases", target / "_meta"
    leases.mkdir()
    meta.mkdir()
    sealed = []
    try:
        for case in profile.cases():
            name = case["filename"]
            lease_path = leases / name
            lease = {"schema": qualify.LEASE_SCHEMA,
                     "owner": inference.LEASE_OWNER,
                     "profile_id": profile.PROFILE_ID,
                     "case_id": case["case_id"],
                     "model_dir": str(model_dir),
                     "protocol_sha256": profile.PROTOCOL_SHA256,
                     "issued_utc": now.isoformat(),
                     "expires_utc": expires.isoformat()}
            _write(lease_path, lease)
            qualify.check_lease(lease_path, model_dir,
                                owner=inference.LEASE_OWNER)
            adapter = (None if case["arm"] == "qwen4_base" else
                       old if case["arm"] == "qwen4_r5_adapter" else new)
            binding = {"schema": inference.BINDING_SCHEMA,
                       "profile_id": profile.PROFILE_ID,
                       "condition": "replica_identity_icl",
                       "case_id": case["case_id"], "arm": case["arm"],
                       "protocol_sha256": profile.PROTOCOL_SHA256,
                       "system_instruction_sha256": profile.SYSTEM_SHA256,
                       "generation": dict(inference.game_inference.GENERATION),
                       "model_dir": str(model_dir),
                       "identity_manifest": str(identity),
                       "patch_file": str(patch),
                       "tokenizer_manifest": str(tokenizer),
                       "lease_file": str(lease_path),
                       "seed_freshness_receipt_path": str(seed_receipt),
                       "seed_freshness_receipt_sha256":
                           qualify.sha256(seed_receipt),
                       "adapter": adapter}
            binding_path = target / name
            _write(binding_path, binding)
            verified = inference.validate_binding(binding)
            require(verified.case_id == case["case_id"]
                    and verified.arm == case["arm"]
                    and verified.adapter_sha256 ==
                        (None if adapter is None else old_sha if adapter is old
                         else new_sha),
                    "Sealed held-out binding identity differs")
            sealed.append({"case_id": case["case_id"],
                           "arm": case["arm"], "seed": case["seed"],
                           "ordinal": case["ordinal"],
                           "binding_file": name,
                           "binding_file_sha256": qualify.sha256(binding_path),
                           "binding_content_sha256": verified.binding_sha256,
                           "lease_file": f"_leases/{name}",
                           "lease_sha256": qualify.sha256(lease_path),
                           "adapter_sha256": verified.adapter_sha256})
        manifest = {"schema": SCHEMA,
                    "status": "sealed_nine_case_bindings",
                    "profile_id": profile.PROFILE_ID,
                    "protocol_sha256": profile.PROTOCOL_SHA256,
                    "scenario_sha256": protocol["heldout"]["scenario_sha256"],
                    "source_manifest_sha256":
                        protocol["heldout"]["source_manifest_sha256"],
                    "seed_freshness_receipt_path": str(seed_receipt),
                    "seed_freshness_receipt_sha256":
                        qualify.sha256(seed_receipt),
                    "model_identity_sha256":
                        inference.game_inference.BASE_IDENTITY_SHA256,
                    "old_adapter_sha256": old_sha,
                    "new_adapter_sha256": new_sha,
                    "new_candidate_sha256":
                        qualify.sha256(Path(new["candidate_path"])),
                    "new_run_manifest_sha256":
                        qualify.sha256(Path(new["run_manifest_path"])),
                    "new_result_sha256":
                        qualify.sha256(Path(new["result_path"])),
                    "new_winner_verified_sha256":
                        qualify.sha256(Path(new["winner_verified_path"])),
                    "created_utc": now.isoformat(),
                    "expires_utc": expires.isoformat(),
                    "lease_seconds": profile.LEASE_SECONDS,
                    "bindings": sealed, "no_model_load": True}
        _write(meta / "MANIFEST.json", manifest)
        return {"status": "sealed", "directory": str(target),
                "manifest_sha256": qualify.sha256(meta / "MANIFEST.json"),
                "bindings": len(sealed), "expires_utc": expires.isoformat()}
    except Exception as exc:
        _write(meta / "BUILD_FAILED.json", {"schema": SCHEMA,
            "status": "failed_unsealed", "error_type": type(exc).__name__,
            "completed_bindings": len(sealed)})
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "build"))
    for name in REQUIRED:
        parser.add_argument("--" + name.replace("_", "-"), type=Path)
    args = parser.parse_args()
    try:
        if args.mode == "plan":
            result = plan()
        else:
            result = build({name: getattr(args, name) for name in REQUIRED})
        print(json.dumps(result, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__}),
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
