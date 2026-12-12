"""Plan or seal the fixed six-case private Qwen4 Game bindings.

`plan` is read-only and runnable before an HPO winner exists. `build` runs on
the qualified Mini only, immediately before the isolation/cohort sequence.
It loads no model, imports no Research4 source, and writes only ignored R5
`.local` binding/lease evidence. A failed partial batch is never sealed.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
from typing import Any

import yaml

import game_inference as inference
import qualify


SCHEMA = "research5.qwen4-game-binding-batch.v1"
PLAN_SCHEMA = "research5.qwen4-game-binding-plan.v1"
BINDING_ROOT = qualify.STUDY_LOCAL / "game/bindings"
CASE_WALL_SECONDS = 5400
ISOLATION_ALLOWANCE_SECONDS = 3 * 900
SCHEDULING_MARGIN_SECONDS = 2 * 3600
LEASE_SECONDS = 6 * CASE_WALL_SECONDS + ISOLATION_ALLOWANCE_SECONDS + SCHEDULING_MARGIN_SECONDS
ARMS = ("qwen4_base", "qwen4_r5_adapter")
SEEDS = (2026120601, 2026120602, 2026120603)
REQUIRED_BUILD_INPUTS = (
    "model_dir", "identity_manifest", "patch_file", "tokenizer_manifest",
    "adapter_dir", "candidate_path", "selection_path", "winner_verified_path",
    "output_dir",
)


class BindingBuildError(ValueError):
    """The six private case bindings cannot be sealed under this evidence."""


def _required(condition: bool, reason: str) -> None:
    if not condition:
        raise BindingBuildError(reason)


def _protocol_cases() -> list[dict]:
    path = qualify.regular_file(inference.PROTOCOL_PATH)
    _required(qualify.sha256(path) == inference.PROTOCOL_SHA256,
              "Tracked R5 Game protocol bytes differ")
    plan = yaml.safe_load(path.read_text(encoding="utf-8"))
    _required(isinstance(plan, dict) and
              plan.get("schema") == "research5.qwen4-matched-company-game.v1" and
              plan.get("world", {}).get("wall_time_limit_seconds_per_case") == CASE_WALL_SECONDS,
              "R5 Game case wall budget or schema differs")
    schedule = plan.get("cohort", {}).get("fixed_execution_order")
    _required(isinstance(schedule, list) and len(schedule) == 3,
              "R5 Game fixed cohort order differs")
    cases = []
    for row in schedule:
        seed, arms = row.get("seed"), row.get("arms")
        _required(type(seed) is int and seed in SEEDS and
                  isinstance(arms, list) and set(arms) == set(ARMS) and len(arms) == 2,
                  "R5 Game seed or arm order differs")
        for arm in arms:
            case_id = f"company_world_long_horizon_v1/high_reward/hours48/{arm}/{seed}"
            cases.append({"ordinal": len(cases) + 1, "seed": seed, "arm": arm,
                          "case_id": case_id, "filename": f"{seed}_{arm}.json"})
    _required(len(cases) == 6 and len({row["case_id"] for row in cases}) == 6 and
              [row["seed"] for row in cases] == [SEEDS[0], SEEDS[0], SEEDS[1],
                                                  SEEDS[1], SEEDS[2], SEEDS[2]],
              "R5 Game cohort is not the fixed six-case schedule")
    generation = plan.get("generation")
    _required(isinstance(generation, dict) and all(
        type(generation.get(key)) is type(value) and generation.get(key) == value
        for key, value in inference.GENERATION.items()),
        "R5 Game generation settings differ from inference binding")
    return cases


def plan_bindings(inputs: dict[str, Any] | None = None) -> dict:
    """Inspect the frozen cohort and named missing gates without writing."""
    inputs = inputs or {}
    missing = []
    conflicts = []
    for name in REQUIRED_BUILD_INPUTS:
        value = inputs.get(name)
        if value is None:
            missing.append(name)
        elif name == "output_dir":
            if Path(value).exists():
                conflicts.append("output_dir_already_exists")
        elif not Path(value).exists():
            missing.append(name)
    cases = _protocol_cases()
    return {"schema": PLAN_SCHEMA, "status": "read_only_plan",
            "protocol_sha256": inference.PROTOCOL_SHA256,
            "cases": cases, "required_build_inputs": list(REQUIRED_BUILD_INPUTS),
            "missing_gates": missing, "conflicts": conflicts,
            "winner_required": True,
            "lease_seconds": LEASE_SECONDS,
            "isolation_allowance_seconds": ISOLATION_ALLOWANCE_SECONDS,
            "scheduling_margin_seconds": SCHEDULING_MARGIN_SECONDS,
            "no_model_load": True, "writes": False}


def _private_path(value: Any, *, label: str, directory: bool = False) -> Path:
    if not isinstance(value, (str, Path)):
        raise BindingBuildError(f"Missing required R5 input: {label}")
    try:
        path = qualify.within_local(Path(value))
    except FileNotFoundError as exc:
        raise BindingBuildError(f"Missing required R5 input: {label}") from exc
    if directory:
        _required(path.is_dir(), f"Expected existing R5 directory: {path.name}")
    else:
        qualify.regular_file(path)
    return path


def _output_dir(path: Path) -> Path:
    target = qualify.within_local(path, must_exist=False)
    root = BINDING_ROOT.resolve(strict=False)
    _required(target != root and target.parent == root,
              "Use one fresh direct child of R5 .local game/bindings")
    _required(not target.exists(), "Refusing to overwrite an existing Game binding batch")
    return target


def _write_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()


def build_bindings(inputs: dict[str, Any], *, now: datetime | None = None,
                   validate=inference.validate_binding) -> dict:
    """Create six sealed bindings with case-specific, finite local leases."""
    cases = _protocol_cases()
    for name in REQUIRED_BUILD_INPUTS:
        _required(inputs.get(name) is not None, f"Missing build input: {name}")
    model_dir = _private_path(inputs["model_dir"], label="model_dir", directory=True)
    identity = _private_path(inputs["identity_manifest"], label="identity_manifest")
    patch = _private_path(inputs["patch_file"], label="patch_file")
    tokenizer = _private_path(inputs["tokenizer_manifest"], label="tokenizer_manifest")
    adapter = {"adapter_dir": str(_private_path(inputs["adapter_dir"],
                                              label="adapter_dir", directory=True)),
               "candidate_path": str(_private_path(inputs["candidate_path"],
                                                   label="candidate_path")),
               "selection_path": str(_private_path(inputs["selection_path"],
                                                   label="selection_path")),
               "winner_verified_path": str(_private_path(inputs["winner_verified_path"],
                                                          label="winner_verified_path"))}
    _required(qualify.sha256(identity) == inference.BASE_IDENTITY_SHA256,
              "Pinned Qwen4 base identity differs")
    # This preflight rejects a missing/tampered winner before any output dir exists.
    inference._verify_adapter(adapter, inference.BASE_IDENTITY_SHA256)
    target = _output_dir(Path(inputs["output_dir"]))
    qualify.host_check()
    qualify.check_foreign_workloads()
    if now is None:
        now = datetime.now(timezone.utc)
    _required(isinstance(now, datetime) and now.tzinfo is not None,
              "A timezone-aware creation time is required")
    now = now.astimezone(timezone.utc)
    expires = now + timedelta(seconds=LEASE_SECONDS)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.mkdir(exist_ok=False)
    leases_dir = target / "_leases"
    metadata_dir = target / "_meta"
    leases_dir.mkdir()
    metadata_dir.mkdir()
    sealed_rows = []
    try:
        for case in cases:
            name = case["filename"]
            lease_path = leases_dir / name
            lease = {"schema": qualify.LEASE_SCHEMA, "owner": "qwen4-game",
                     "model_dir": str(model_dir), "case_id": case["case_id"],
                     "protocol_sha256": inference.PROTOCOL_SHA256,
                     "issued_utc": now.isoformat(),
                     "expires_utc": expires.isoformat()}
            _write_json(lease_path, lease)
            qualify.check_lease(lease_path, model_dir, owner="qwen4-game")
            binding = {"schema": inference.SCHEMA,
                       "case_id": case["case_id"], "arm": case["arm"],
                       "protocol_sha256": inference.PROTOCOL_SHA256,
                       "generation": dict(inference.GENERATION),
                       "model_dir": str(model_dir),
                       "identity_manifest": str(identity),
                       "patch_file": str(patch),
                       "tokenizer_manifest": str(tokenizer),
                       "lease_file": str(lease_path),
                       "adapter": adapter if case["arm"] == "qwen4_r5_adapter" else None}
            binding_path = target / name
            _write_json(binding_path, binding)
            verified = validate(binding)
            _required(verified.case_id == case["case_id"] and verified.arm == case["arm"],
                      "Validated Game binding differs from fixed case")
            sealed_rows.append({
                "case_id": case["case_id"], "arm": case["arm"], "seed": case["seed"],
                "binding_path": name,
                "binding_file_sha256": qualify.sha256(binding_path),
                "binding_content_sha256": verified.binding_sha256,
                "lease_path": f"_leases/{name}",
                "lease_sha256": qualify.sha256(lease_path),
            })
        manifest = {"schema": SCHEMA, "status": "sealed_six_case_bindings",
                    "protocol_sha256": inference.PROTOCOL_SHA256,
                    "created_utc": now.isoformat(),
                    "expires_utc": expires.isoformat(),
                    "lease_seconds": LEASE_SECONDS,
                    "isolation_allowance_seconds": ISOLATION_ALLOWANCE_SECONDS,
                    "scheduling_margin_seconds": SCHEDULING_MARGIN_SECONDS,
                    "bindings": sealed_rows,
                    "no_model_load": True}
        _write_json(metadata_dir / "MANIFEST.json", manifest)
        return {"status": "sealed", "directory": str(target),
                "manifest_sha256": qualify.sha256(metadata_dir / "MANIFEST.json"),
                "bindings": len(sealed_rows), "expires_utc": expires.isoformat()}
    except Exception as exc:
        # Preserve partial ignored evidence; no sealed manifest means cohort refuses it.
        _write_json(metadata_dir / "BUILD_FAILED.json", {
            "schema": SCHEMA, "status": "failed_unsealed",
            "error_type": type(exc).__name__, "created_utc": now.isoformat(),
            "completed_bindings": len(sealed_rows)})
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "build"))
    for name in REQUIRED_BUILD_INPUTS:
        parser.add_argument("--" + name.replace("_", "-"), type=Path)
    args = parser.parse_args(argv)
    inputs = {name: getattr(args, name) for name in REQUIRED_BUILD_INPUTS}
    try:
        if args.mode == "plan":
            result = plan_bindings(inputs)
        else:
            result = build_bindings(inputs)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__,
                          "reason": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
