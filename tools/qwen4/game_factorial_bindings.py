"""Seal twelve private, fresh-lease bindings for the R5 Qwen4 2-by-2 Game.

Planning is read only. Building runs only on the Mac Mini after winner reload,
with a new protocol SHA and explicit condition-specific system hash. No model
is loaded or Research4 source imported by this module.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
from typing import Any

import game_factorial_protocol as factorial
import game_factorial_seed_freshness as freshness
import game_inference as inference
import qualify


SCHEMA = "research5.qwen4-game-factorial-binding-batch.v1"
PLAN_SCHEMA = "research5.qwen4-game-factorial-binding-plan.v1"
ROOT = qualify.STUDY_LOCAL / "game/factorial_bindings"
CASE_WALL_SECONDS = 5400
ISOLATION_ALLOWANCE_SECONDS = 3 * 900
SCHEDULING_MARGIN_SECONDS = 2 * 3600
LEASE_SECONDS = (12 * CASE_WALL_SECONDS + ISOLATION_ALLOWANCE_SECONDS
                 + SCHEDULING_MARGIN_SECONDS)
REQUIRED = (
    "model_dir", "identity_manifest", "patch_file", "tokenizer_manifest",
    "adapter_dir", "candidate_path", "selection_path", "winner_verified_path",
    "seed_freshness_receipt", "output_dir",
)


class FactorialBindingError(ValueError):
    pass


def require(ok: bool, message: str) -> None:
    if not ok:
        raise FactorialBindingError(message)


def within_private(value: Any, *, label: str, directory: bool = False) -> Path:
    require(isinstance(value, (str, Path)), f"Missing R5 factorial input: {label}")
    path = qualify.within_local(Path(value))
    if directory:
        require(path.is_dir(), f"Expected factorial directory: {label}")
    else:
        qualify.regular_file(path)
    return path


def target_directory(value: Any) -> Path:
    require(isinstance(value, (str, Path)), "Missing fresh factorial output directory")
    target = qualify.within_local(Path(value), must_exist=False)
    root = ROOT.resolve(strict=False)
    require(target.parent == root and target != root and not target.exists(),
            "Factorial batch must be a fresh direct child of R5 private root")
    return target


def write_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()


def plan_bindings(inputs: dict[str, Any] | None = None) -> dict:
    factorial.load()
    inputs = inputs or {}
    return {"schema": PLAN_SCHEMA, "status": "read_only_no_model_load",
            "profile_id": factorial.PROFILE_ID,
            "protocol_sha256": factorial.PROTOCOL_SHA256,
            "cases": factorial.order(),
            "missing_inputs": [name for name in REQUIRED if inputs.get(name) is None],
            "lease_seconds": LEASE_SECONDS,
            "writes": False}


def build_bindings(inputs: dict[str, Any], *, now: datetime | None = None,
                   validate=inference.validate_binding) -> dict:
    plan, parent, systems = factorial.load()
    for name in REQUIRED:
        require(inputs.get(name) is not None, f"Missing factorial build input: {name}")
    model_dir = within_private(inputs["model_dir"], label="model_dir", directory=True)
    identity = within_private(inputs["identity_manifest"], label="identity_manifest")
    patch = within_private(inputs["patch_file"], label="patch_file")
    tokenizer = within_private(inputs["tokenizer_manifest"], label="tokenizer_manifest")
    seed_receipt = within_private(inputs["seed_freshness_receipt"],
                                  label="seed_freshness_receipt")
    seed_proof = freshness.verify_mini_receipt(seed_receipt, recheck=True)
    seed_receipt_sha = qualify.sha256(seed_receipt)
    adapter = {"adapter_dir": str(within_private(inputs["adapter_dir"],
                                                label="adapter_dir", directory=True)),
               "candidate_path": str(within_private(inputs["candidate_path"],
                                                   label="candidate_path")),
               "selection_path": str(within_private(inputs["selection_path"],
                                                   label="selection_path")),
               "winner_verified_path": str(within_private(inputs["winner_verified_path"],
                                                          label="winner_verified_path"))}
    require(qualify.sha256(identity) == inference.BASE_IDENTITY_SHA256,
            "Factorial Qwen4 base identity differs")
    inference._verify_adapter(adapter, inference.BASE_IDENTITY_SHA256)
    target = target_directory(inputs["output_dir"])
    qualify.host_check()
    qualify.check_foreign_workloads()
    now = now or datetime.now(timezone.utc)
    require(isinstance(now, datetime) and now.tzinfo is not None,
            "Timezone-aware factorial binding issue time required")
    now = now.astimezone(timezone.utc)
    expires = now + timedelta(seconds=LEASE_SECONDS)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.mkdir(exist_ok=False)
    leases = target / "_leases"
    meta = target / "_meta"
    leases.mkdir()
    meta.mkdir()
    sealed = []
    try:
        for case in factorial.order():
            name = case["filename"]
            lease_path = leases / name
            lease = {"schema": qualify.LEASE_SCHEMA,
                     "owner": "qwen4-game-factorial",
                     "profile_id": factorial.PROFILE_ID,
                     "condition": case["condition"],
                     "case_id": case["case_id"],
                     "model_dir": str(model_dir),
                     "protocol_sha256": factorial.PROTOCOL_SHA256,
                     "issued_utc": now.isoformat(),
                     "expires_utc": expires.isoformat()}
            write_json(lease_path, lease)
            qualify.check_lease(lease_path, model_dir, owner="qwen4-game-factorial")
            binding = {"schema": inference.FACTORIAL_SCHEMA,
                       "profile_id": factorial.PROFILE_ID,
                       "condition": case["condition"],
                       "system_instruction_sha256":
                           factorial.SYSTEM_SHA256[case["condition"]],
                       "case_id": case["case_id"], "arm": case["arm"],
                       "protocol_sha256": factorial.PROTOCOL_SHA256,
                       "generation": dict(inference.GENERATION),
                       "model_dir": str(model_dir),
                       "identity_manifest": str(identity),
                       "patch_file": str(patch),
                       "tokenizer_manifest": str(tokenizer),
                       "lease_file": str(lease_path),
                       "seed_freshness_receipt_path": str(seed_receipt),
                       "seed_freshness_receipt_sha256": seed_receipt_sha,
                       "adapter": adapter if case["arm"] == "qwen4_r5_adapter" else None}
            binding_path = target / name
            write_json(binding_path, binding)
            checked = validate(binding)
            require(checked.case_id == case["case_id"]
                    and checked.arm == case["arm"]
                    and checked.condition == case["condition"]
                    and checked.profile_id == factorial.PROFILE_ID,
                    "Sealed factorial binding identity differs")
            sealed.append({"case_id": case["case_id"], "arm": case["arm"],
                           "condition": case["condition"], "seed": case["seed"],
                           "binding_path": name,
                           "binding_file_sha256": qualify.sha256(binding_path),
                           "binding_content_sha256": checked.binding_sha256,
                           "lease_path": f"_leases/{name}",
                           "lease_sha256": qualify.sha256(lease_path)})
        manifest = {"schema": SCHEMA, "status": "sealed_twelve_case_bindings",
                    "profile_id": factorial.PROFILE_ID,
                    "protocol_sha256": factorial.PROTOCOL_SHA256,
                    "parent_protocol_sha256": factorial.PARENT_SHA256,
                    "seed_freshness_receipt_path": str(seed_receipt),
                    "seed_freshness_receipt_sha256": seed_receipt_sha,
                    "windows_r4_seed_receipt_sha256":
                        seed_proof["windows_r4_receipt_sha256"],
                    "created_utc": now.isoformat(), "expires_utc": expires.isoformat(),
                    "lease_seconds": LEASE_SECONDS,
                    "isolation_allowance_seconds": ISOLATION_ALLOWANCE_SECONDS,
                    "scheduling_margin_seconds": SCHEDULING_MARGIN_SECONDS,
                    "prelaunch_scheduling_margin_seconds": 3600,
                    "postlaunch_scheduling_margin_seconds": 3600,
                    "bindings": sealed, "no_model_load": True}
        write_json(meta / "MANIFEST.json", manifest)
        return {"status": "sealed", "directory": str(target),
                "manifest_sha256": qualify.sha256(meta / "MANIFEST.json"),
                "bindings": len(sealed), "expires_utc": expires.isoformat()}
    except Exception as exc:
        write_json(meta / "BUILD_FAILED.json", {"schema": SCHEMA,
            "status": "failed_unsealed", "error_type": type(exc).__name__,
            "completed_bindings": len(sealed)})
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "build"))
    for name in REQUIRED:
        parser.add_argument("--" + name.replace("_", "-"), type=Path)
    args = parser.parse_args(argv)
    inputs = {name: getattr(args, name) for name in REQUIRED}
    try:
        result = (plan_bindings(inputs) if args.mode == "plan"
                  else build_bindings(inputs))
        print(json.dumps(result, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__}),
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
