"""Serial nine-case Research5 Game-operations held-out launcher.

Plan mode makes no model call. Execute mode requires a fresh sealed binding
batch, source parity, seed witness and four-PID isolation receipt. Each Game
case runs in a fresh child with exact PID/UID/PPID and telemetry-only guard.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sys

import game_case
import game_memory_watchdog as watchdog
import game_ops_compact_v1_eval_bindings as bindings
import game_ops_compact_v1_eval_inference as inference
import game_ops_compact_v1_eval_owner as owner
import game_ops_compact_v1_eval_protocol as profile
import game_ops_compact_v1_eval_seed_freshness as freshness
import game_source_parity
import qualify


SCHEMA = "research5.qwen4-game-ops-compact-v1-heldout-cohort-attempt.v1"
WORKER = Path(__file__).resolve().parent / "game_ops_compact_v1_worker/game_factorial_case.py"
VERIFIED_STOP_SIGNALS = frozenset({
    "terminated_verified_child", "killed_verified_child", "already_exited",
})


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _append(path: Path, value: dict) -> None:
    with path.open("ab") as stream:
        stream.write(game_case.json_bytes(value))
        stream.flush()
        os.fsync(stream.fileno())


def validate_batch(folder: Path, *,
                   require_future_lease: bool = True) -> tuple[dict, dict[str, Path]]:
    private = game_case.LOCAL_ROOT.resolve(strict=True)
    directory = folder.resolve(strict=True)
    cases = profile.cases()
    names = {case["filename"] for case in cases}
    require(directory.is_dir() and directory.is_relative_to(private)
            and not folder.is_symlink()
            and {item.name for item in directory.iterdir()} ==
                names | {"_leases", "_meta"},
            "Held-out batch inventory or private path differs")
    leases = directory / "_leases"
    meta = directory / "_meta"
    manifest_path = meta / "MANIFEST.json"
    require(leases.is_dir() and meta.is_dir()
            and not leases.is_symlink() and not meta.is_symlink()
            and {item.name for item in leases.iterdir()} == names
            and {item.name for item in meta.iterdir()} == {"MANIFEST.json"},
            "Held-out batch support inventory differs")
    manifest = json.loads(manifest_path.read_bytes())
    created = datetime.fromisoformat(str(manifest.get("created_utc", "")))
    expires = datetime.fromisoformat(str(manifest.get("expires_utc", "")))
    now = datetime.now(timezone.utc)
    require(manifest.get("schema") == bindings.SCHEMA
            and manifest.get("status") == "sealed_nine_case_bindings"
            and manifest.get("profile_id") == profile.PROFILE_ID
            and manifest.get("protocol_sha256") == profile.PROTOCOL_SHA256
            and manifest.get("model_identity_sha256") ==
                inference.game_inference.BASE_IDENTITY_SHA256
            and manifest.get("old_adapter_sha256") == profile.OLD_ADAPTER_SHA256
            and isinstance(manifest.get("new_adapter_sha256"), str)
            and manifest["new_adapter_sha256"] != profile.OLD_ADAPTER_SHA256
            and manifest.get("lease_seconds") == profile.LEASE_SECONDS
            and manifest.get("no_model_load") is True
            and isinstance(manifest.get("bindings"), list)
            and len(manifest["bindings"]) == 9
            and created.tzinfo is not None and expires.tzinfo is not None
            and created <= now
            and (not require_future_lease or expires >= now +
                 timedelta(seconds=9*profile.CASE_WALL_SECONDS+3600))
            and abs((expires-created).total_seconds()-profile.LEASE_SECONDS) <= 1,
            "Held-out binding batch metadata or lease horizon differs")
    seed_path = Path(manifest["seed_freshness_receipt_path"])
    require(seed_path.is_file() and not seed_path.is_symlink()
            and seed_path.resolve().is_relative_to(private)
            and qualify.sha256(seed_path) ==
                manifest["seed_freshness_receipt_sha256"],
            "Held-out seed witness changed")
    freshness.verify_receipt(seed_path,
        require_current_head=require_future_lease)
    paths = {}
    for case, row in zip(cases, manifest["bindings"], strict=True):
        path = directory / case["filename"]
        lease = leases / case["filename"]
        require(path.is_file() and lease.is_file()
                and not path.is_symlink() and not lease.is_symlink()
                and row.get("case_id") == case["case_id"]
                and row.get("ordinal") == case["ordinal"]
                and row.get("seed") == case["seed"]
                and row.get("arm") == case["arm"]
                and row.get("binding_file") == case["filename"]
                and row.get("binding_file_sha256") == qualify.sha256(path)
                and row.get("lease_file") == f"_leases/{case['filename']}"
                and row.get("lease_sha256") == qualify.sha256(lease),
                "Held-out binding or lease inventory/hash differs")
        binding = json.loads(path.read_bytes())
        verified = inference.validate_binding(
            binding, require_live_lease=require_future_lease)
        require(verified.case_id == case["case_id"]
                and verified.arm == case["arm"]
                and verified.binding_sha256 == row["binding_content_sha256"]
                and verified.adapter_sha256 == row["adapter_sha256"]
                and Path(binding["lease_file"]).resolve() == lease.resolve(),
                "Held-out verified binding differs from sealed row")
        lease_data = json.loads(lease.read_bytes())
        require(lease_data.get("issued_utc") == manifest["created_utc"]
                and lease_data.get("expires_utc") == manifest["expires_utc"],
                "Held-out case lease issue/expiry differs")
        paths[case["case_id"]] = path
    return manifest, paths


def _preflight() -> dict:
    state = watchdog.mac_preflight_factorial()
    owner.check_competing_model_workloads()
    return state


def _idle_after(case: dict, root: Path) -> dict:
    directory = root / "_idle_checks"
    require(directory.resolve(strict=False).is_relative_to(
                game_case.LOCAL_ROOT.resolve(strict=True)),
            "Held-out idle evidence escaped private Research5")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{case['ordinal']:02d}_{case['filename']}"
    try:
        state = _preflight()
        value = {"schema": "research5.qwen4-game-ops-compact-v1-idle-check.v1",
                 "status": "ready", "case_id": case["case_id"],
                 "free_percent_observed": state.get("free_percent"),
                 "swap_used_mb_observed": state.get("swap_used_mb")}
    except Exception as exc:
        value = {"schema": "research5.qwen4-game-ops-compact-v1-idle-check.v1",
                 "status": "fatal_idle_error", "case_id": case["case_id"],
                 "error_type": type(exc).__name__}
    with path.open("xb") as stream:
        stream.write(game_case.json_bytes(value))
    return {"status": value["status"], "path": str(path),
            "sha256": qualify.sha256(path)}


def _case_gate(path: Path, case: dict) -> None:
    profile.load()
    game_case.imported_source_hashes()
    binding = json.loads(path.read_bytes())
    verified = inference.validate_binding(binding)
    lease = json.loads(Path(binding["lease_file"]).read_bytes())
    expiry = datetime.fromisoformat(lease["expires_utc"])
    require(verified.case_id == case["case_id"]
            and expiry >= datetime.now(timezone.utc) +
                timedelta(seconds=profile.CASE_WALL_SECONDS),
            "Held-out per-case binding/lease gate differs")


def _closed_child(result: dict, path: Path, root: Path) -> bool:
    receipt_path = Path(str(result.get("watchdog_receipt_path", "")))
    if not (receipt_path.is_file() and not receipt_path.is_symlink()
            and receipt_path.parent.resolve() == (root / "_watchdog").resolve()
            and receipt_path.name == path.stem + ".watchdog.json"
            and qualify.sha256(receipt_path) == result.get("watchdog_receipt_sha256")):
        return False
    receipt = json.loads(receipt_path.read_bytes())
    return (receipt.get("status") == result.get("status")
            and receipt.get("worker_script") == str(WORKER.resolve())
            and receipt.get("binding_path") == str(path.resolve())
            and receipt.get("policy_profile") == "factorial"
            and receipt.get("memory_policy") == "none_telemetry_only"
            and receipt.get("startup_identity_verified") is True
            and type(receipt.get("child_pid")) is int
            and receipt.get("child_exit_code") == result.get("exit_code")
            and type(result.get("exit_code")) is int
            and receipt.get("signal_status") == result.get("watchdog_signal_status")
            and (receipt.get("status") == "child_exited"
                 or receipt.get("status") == "parent_wall_timeout"
                    and receipt.get("signal_status") in VERIFIED_STOP_SIGNALS))


def execute(binding_dir: Path, isolation_receipt: Path,
            source_parity_receipt: Path) -> dict:
    import game_ops_compact_v1_eval_isolation as isolation
    plan, _, _ = profile.load()
    game_case.imported_source_hashes()
    parity = game_source_parity.verify_saved_receipt(source_parity_receipt)
    manifest, paths = validate_batch(binding_dir)
    isolation_proof = isolation.verify_saved_receipt(
        isolation_receipt, binding_dir=binding_dir)
    seed_path = Path(manifest["seed_freshness_receipt_path"])
    freshness.verify_receipt(seed_path)
    root = game_case.ROOT / plan["outputs"]["private_root"]
    require(root.resolve(strict=False).is_relative_to(
                game_case.LOCAL_ROOT.resolve(strict=True))
            and not root.is_symlink(),
            "Held-out cohort evidence escaped private Research5")
    root.mkdir(parents=True, exist_ok=True)
    attempt_path = root / "COHORT_ATTEMPT.json"
    events_path = root / "COHORT_EVENTS.jsonl"
    cases = profile.cases()
    require(not attempt_path.exists() and not events_path.exists()
            and all(not (root / str(case["seed"]) / case["arm"]).exists()
                    for case in cases),
            "Held-out Game already has evidence; no retry or replacement")
    with owner.claim():
        _preflight()
        attempt = {"schema": SCHEMA, "status": "started",
                   "profile_id": profile.PROFILE_ID,
                   "protocol_sha256": profile.PROTOCOL_SHA256,
                   "source_parity_receipt_sha256":
                       qualify.sha256(source_parity_receipt),
                   "source_parity_snapshot_sha256":
                       parity["copied_snapshot_sha256"],
                   "isolation_receipt_sha256":
                       qualify.sha256(isolation_receipt),
                   "isolation_status": isolation_proof["status"],
                   "binding_manifest_sha256": qualify.sha256(
                       binding_dir / "_meta/MANIFEST.json"),
                   "seed_freshness_receipt_sha256": qualify.sha256(seed_path),
                   "old_adapter_sha256": manifest["old_adapter_sha256"],
                   "new_adapter_sha256": manifest["new_adapter_sha256"],
                   "order": cases,
                   "started_utc": datetime.now(timezone.utc).isoformat(),
                   "parent_pid": os.getpid()}
        with attempt_path.open("xb") as output:
            output.write(game_case.json_bytes(attempt))
        with events_path.open("xb"):
            pass
        attempted = closed_zero = 0
        for case in cases:
            path = paths[case["case_id"]]
            try:
                _case_gate(path, case)
                _preflight()
                result = watchdog.launch_guarded_case(
                    path, seconds=profile.CASE_WALL_SECONDS,
                    script=WORKER, memory_dir=root / "_watchdog",
                    policy_profile="factorial")
                require(isinstance(result, dict)
                        and isinstance(result.get("status"), str),
                        "Held-out watchdog returned no child result")
            except Exception as exc:
                attempt["status"] = "stopped_after_incomplete_gate"
                attempt["failed_case_id"] = case["case_id"]
                attempt["gate_error_type"] = type(exc).__name__
                break
            attempted += 1
            row = {"ordinal": case["ordinal"], "case_id": case["case_id"],
                   "arm": case["arm"], "seed": case["seed"], **result}
            if not _closed_child(result, path, root):
                row["cohort_gate_status"] = "unverified_child_identity_or_exit"
                _append(events_path, row)
                attempt["status"] = "stopped_after_unverified_child"
                attempt["failed_case_id"] = case["case_id"]
                break
            idle = _idle_after(case, root)
            row["idle_check"] = idle
            if idle["status"] != "ready":
                row["cohort_gate_status"] = "fatal_idle_error"
            _append(events_path, row)
            if row.get("cohort_gate_status"):
                attempt["status"] = "stopped_after_idle_gate"
                attempt["failed_case_id"] = case["case_id"]
                break
            if result["status"] == "child_exited" and result["exit_code"] == 0:
                closed_zero += 1
        else:
            attempt["status"] = "nine_cells_attempted"
        attempt["attempted_cases"] = attempted
        attempt["worker_exited_zero"] = closed_zero
        attempt["unattempted_cases"] = 9-attempted
        attempt["finished_utc"] = datetime.now(timezone.utc).isoformat()
        with (root / "COHORT_CLOSEOUT.json").open("xb") as output:
            output.write(game_case.json_bytes(attempt))
        return attempt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--bindings-dir", type=Path)
    parser.add_argument("--isolation-receipt", type=Path)
    parser.add_argument("--source-parity-receipt", type=Path)
    args = parser.parse_args()
    try:
        if not args.execute:
            profile.load()
            print(json.dumps({"schema": SCHEMA,
                "status": "plan_only_no_model_call",
                "order": profile.cases(),
                "wall_seconds_per_case": profile.CASE_WALL_SECONDS}, indent=2))
            return 0
        require(all((args.bindings_dir, args.isolation_receipt,
                     args.source_parity_receipt)),
                "Execution requires binding, isolation and source receipts")
        result = execute(args.bindings_dir, args.isolation_receipt,
                         args.source_parity_receipt)
        print(json.dumps({"status": result["status"],
                          "attempted_cases": result["attempted_cases"]}))
        return 0 if result["status"] == "nine_cells_attempted" else 2
    except Exception as exc:
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__}),
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
