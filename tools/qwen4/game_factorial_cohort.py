"""Serial twelve-cell Research5 Qwen4 replica-identity Game launcher.

Plan mode makes no model call. Execution requires new profile bindings,
selected-adapter/winner reload, source parity, fresh isolation, sufficient
leases and a Mac Mini parent memory watchdog for every child. No old neutral
case or receipt is overwritten.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sys

import game_case
import game_cohort
import game_factorial_case
import game_factorial_model_owner as owner
import game_factorial_protocol as factorial
import game_factorial_seed_freshness as freshness
import game_inference
import game_memory_watchdog
import game_source_parity
import qualify


SCHEMA = "research5.qwen4-game-factorial-cohort-attempt.v1"
MANIFEST_SCHEMA = "research5.qwen4-game-factorial-binding-batch.v1"
LEASE_SECONDS = 74700
MIN_REMAINING_SECONDS = 12 * 5400 + 3600
VERIFIED_STOP_SIGNALS = frozenset({
    "terminated_verified_child", "killed_verified_child", "already_exited",
})


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def validate_bindings(folder: Path, cases: list[dict]) -> dict[str, Path]:
    private = game_case.LOCAL_ROOT.resolve(strict=True)
    directory = folder.resolve(strict=True)
    require(directory.is_dir() and directory.is_relative_to(private)
            and not folder.is_symlink(),
            "Factorial binding batch must be private Research5 evidence")
    expected = {case["filename"] for case in cases}
    require({path.name for path in directory.iterdir()} == expected | {"_leases", "_meta"}
            and (directory / "_leases").is_dir()
            and (directory / "_meta").is_dir()
            and not (directory / "_leases").is_symlink()
            and not (directory / "_meta").is_symlink(),
            "Factorial binding batch has unexpected files")
    manifest_path = directory / "_meta/MANIFEST.json"
    require(manifest_path.is_file() and not manifest_path.is_symlink()
            and {path.name for path in (directory / "_meta").iterdir()}
                == {"MANIFEST.json"}
            and {path.name for path in (directory / "_leases").iterdir()}
                == expected,
            "Factorial binding manifest or lease inventory differs")
    manifest = json.loads(manifest_path.read_bytes())
    require(manifest.get("schema") == MANIFEST_SCHEMA
            and manifest.get("status") == "sealed_twelve_case_bindings"
            and manifest.get("profile_id") == factorial.PROFILE_ID
            and manifest.get("protocol_sha256") == factorial.PROTOCOL_SHA256
            and manifest.get("parent_protocol_sha256") == factorial.PARENT_SHA256
            and manifest.get("no_model_load") is True
            and manifest.get("lease_seconds") == LEASE_SECONDS
            and manifest.get("isolation_allowance_seconds") == 2700
            and manifest.get("scheduling_margin_seconds") == 7200
            and manifest.get("prelaunch_scheduling_margin_seconds") == 3600
            and manifest.get("postlaunch_scheduling_margin_seconds") == 3600
            and isinstance(manifest.get("seed_freshness_receipt_path"), str)
            and isinstance(manifest.get("seed_freshness_receipt_sha256"), str)
            and isinstance(manifest.get("windows_r4_seed_receipt_sha256"), str)
            and isinstance(manifest.get("bindings"), list)
            and len(manifest["bindings"]) == 12,
            "Factorial binding batch profile, count or lease formula differs")
    seed_receipt = Path(manifest["seed_freshness_receipt_path"])
    require(seed_receipt.is_file() and not seed_receipt.is_symlink()
            and seed_receipt.resolve().is_relative_to(private)
            and game_case.sha(seed_receipt.read_bytes()) ==
                manifest["seed_freshness_receipt_sha256"],
            "Factorial batch seed freshness receipt bytes differ")
    seed_proof = freshness.verify_mini_receipt(seed_receipt, recheck=False)
    require(seed_proof["windows_r4_receipt_sha256"] ==
            manifest["windows_r4_seed_receipt_sha256"],
            "Factorial Windows R4 freshness witness differs")
    now = datetime.now(timezone.utc)
    created = datetime.fromisoformat(str(manifest.get("created_utc", "")))
    expires = datetime.fromisoformat(str(manifest.get("expires_utc", "")))
    require(created.tzinfo is not None and expires.tzinfo is not None
            and created <= now and expires >= now + timedelta(seconds=MIN_REMAINING_SECONDS)
            and abs((expires-created).total_seconds()-LEASE_SECONDS) <= 1,
            "Factorial binding batch cannot cover twelve bounded cases")
    result = {}
    selected_adapter = None
    for index, case in enumerate(cases):
        path = directory / case["filename"]
        lease = directory / "_leases" / case["filename"]
        require(path.is_file() and lease.is_file()
                and not path.is_symlink() and not lease.is_symlink(),
                "Factorial case binding or lease is not a regular file")
        raw, lease_raw = path.read_bytes(), lease.read_bytes()
        binding, lease_data = json.loads(raw), json.loads(lease_raw)
        lease_expiry = datetime.fromisoformat(str(lease_data.get("expires_utc", "")))
        require(lease_data.get("schema") == qualify.LEASE_SCHEMA
                and lease_data.get("owner") == "qwen4-game-factorial"
                and lease_data.get("profile_id") == factorial.PROFILE_ID
                and lease_data.get("condition") == case["condition"]
                and lease_data.get("case_id") == case["case_id"]
                and lease_data.get("protocol_sha256") == factorial.PROTOCOL_SHA256
                and lease_data.get("issued_utc") == manifest["created_utc"]
                and lease_data.get("expires_utc") == manifest["expires_utc"]
                and lease_expiry.tzinfo is not None
                and lease_expiry >= now + timedelta(seconds=MIN_REMAINING_SECONDS)
                and Path(str(binding.get("lease_file", ""))).resolve() == lease.resolve()
                and Path(str(binding.get("model_dir", ""))).resolve() ==
                    Path(str(lease_data.get("model_dir", ""))).resolve(),
                "Factorial case lease identity or expiry differs")
        verified = game_inference.validate_binding(binding)
        require(verified.case_id == case["case_id"]
                and verified.arm == case["arm"]
                and verified.condition == case["condition"]
                and verified.profile_id == factorial.PROFILE_ID
                and verified.protocol_sha256 == factorial.PROTOCOL_SHA256
                and verified.system_instruction_sha256 ==
                    factorial.SYSTEM_SHA256[case["condition"]]
                and verified.seed_freshness_receipt_path == seed_receipt.resolve()
                and verified.seed_freshness_receipt_sha256 ==
                    manifest["seed_freshness_receipt_sha256"],
                "Factorial model binding does not match its condition")
        row = manifest["bindings"][index]
        require(row.get("case_id") == case["case_id"]
                and row.get("arm") == case["arm"]
                and row.get("condition") == case["condition"]
                and row.get("seed") == case["seed"]
                and row.get("binding_path") == case["filename"]
                and row.get("binding_file_sha256") == game_case.sha(raw)
                and row.get("binding_content_sha256") == verified.binding_sha256
                and row.get("lease_path") == "_leases/"+case["filename"]
                and row.get("lease_sha256") == game_case.sha(lease_raw),
                "Factorial batch manifest hashes differ")
        require(binding.get("seed_freshness_receipt_path") == str(seed_receipt.resolve())
                and binding.get("seed_freshness_receipt_sha256") ==
                    manifest["seed_freshness_receipt_sha256"],
                "Factorial binding seed freshness identity differs")
        if case["arm"] == "qwen4_r5_adapter":
            selected_adapter = verified.adapter_sha256 if selected_adapter is None else selected_adapter
            require(verified.adapter_sha256 == selected_adapter,
                    "Factorial tuned cases use different adapters")
        else:
            require(verified.adapter_sha256 is None,
                    "Factorial base case unexpectedly has an adapter")
        result[case["case_id"]] = path
    return result


def pre_case_gate(path: Path, case: dict) -> None:
    """Catch protocol, source, binding or lease drift before this model case."""
    factorial.load()
    game_case.imported_source_hashes()
    binding = json.loads(path.read_bytes())
    checked = game_inference.validate_binding(binding)
    require(checked.case_id == case["case_id"]
            and checked.condition == case["condition"]
            and checked.arm == case["arm"]
            and checked.profile_id == factorial.PROFILE_ID,
            "Factorial per-case binding changed")
    lease_path = Path(binding["lease_file"])
    lease = json.loads(lease_path.read_bytes())
    expiry = datetime.fromisoformat(str(lease.get("expires_utc", "")))
    require(expiry.tzinfo is not None
            and expiry >= datetime.now(timezone.utc) + timedelta(seconds=5400)
            and lease.get("owner") == "qwen4-game-factorial"
            and lease.get("case_id") == case["case_id"],
            "Factorial case lease cannot cover its full wall limit")


def verified_exited_case(result: dict, *, binding: Path,
                         raw_root: Path) -> bool:
    """A wall-stopped or OS-failed cell may be skipped only after exact exit."""
    status = result.get("status")
    wall = status == "parent_wall_timeout"
    nonzero = status == "child_exited" and type(result.get("exit_code")) is int
    if not (wall or nonzero) or type(result.get("exit_code")) is not int:
        return False
    if wall and result.get("watchdog_signal_status") not in VERIFIED_STOP_SIGNALS:
        return False
    if nonzero and result.get("watchdog_signal_status") is not None:
        return False
    path = Path(str(result.get("watchdog_receipt_path", "")))
    expected_root = (raw_root / "_watchdog").resolve(strict=False)
    if (path.is_symlink() or not path.is_file()
            or path.resolve(strict=True).parent != expected_root
            or path.name != binding.stem + ".watchdog.json"
            or game_case.sha(path.read_bytes()) != result.get("watchdog_receipt_sha256")):
        return False
    receipt = json.loads(path.read_bytes())
    if not (receipt.get("schema") == game_memory_watchdog.RECEIPT_SCHEMA
            and receipt.get("status") == result["status"]
            and receipt.get("signal_status") == result["watchdog_signal_status"]
            and receipt.get("child_exit_code") == result["exit_code"]
            and receipt.get("stop_reason") == result.get("watchdog_stop_reason")
            and receipt.get("worker_kind") == "factorial_game_case"
            and receipt.get("policy_profile") == "factorial"
            and receipt.get("memory_policy") == "none_telemetry_only"
            and receipt.get("policy_sha256") is None
            and receipt.get("startup_identity_verified") is True
            and receipt.get("worker_script") ==
                str(Path(game_factorial_case.__file__).resolve())
            and receipt.get("binding_path") == str(binding.resolve())
            and type(receipt.get("child_pid")) is int
            and receipt["child_pid"] > 0
            and receipt.get("source_sha256") == game_memory_watchdog.sha(
                Path(game_memory_watchdog.__file__))):
        return False
    prefix = path.with_suffix("")
    for suffix, field in (("samples.jsonl", "samples_sha256"),
                          ("stdout.log", "stdout_sha256"),
                          ("stderr.log", "stderr_sha256")):
        evidence = prefix.with_suffix("." + suffix)
        expected = receipt.get(field)
        if expected is None:
            if evidence.exists():
                return False
        elif (not evidence.is_file() or evidence.is_symlink()
              or game_case.sha(evidence.read_bytes()) != expected):
            return False
    return True


def idle_after_exit(case: dict, root: Path, *,
                    preflight=game_memory_watchdog.mac_preflight_factorial) -> dict:
    """Check host/foreign/R5-model idleness once; memory is telemetry only."""
    directory = root / "_idle_checks"
    require(directory.resolve(strict=False).is_relative_to(
                game_case.LOCAL_ROOT.resolve(strict=True)) and not directory.is_symlink(),
            "Factorial idle-check evidence escaped ignored R5 local")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (f"{case['ordinal']:02d}_{case['seed']}_"
                        f"{case['condition']}_{case['arm']}.json")
    try:
        state = preflight()
        require(isinstance(state, dict), "Factorial idle preflight returned no state")
        record = {"schema": "research5.qwen4-factorial-idle-check.v1",
                  "status": "ready", "case_id": case["case_id"],
                  "free_percent_observed": state.get("free_percent"),
                  "swap_used_mb_observed": state.get("swap_used_mb"),
                  "telemetry_error_type": state.get("telemetry_error_type")}
    except Exception as exc:
        record = {"schema": "research5.qwen4-factorial-idle-check.v1",
                  "status": "fatal_idle_error", "case_id": case["case_id"],
                  "error_type": type(exc).__name__}
    with path.open("xb") as output:
        output.write(game_case.json_bytes(record))
    return {"status": record["status"],
            "receipt_path": str(path),
            "receipt_sha256": game_case.sha(path.read_bytes())}


def _execute_claimed(binding_folder: Path, source_parity_receipt: Path,
                     isolation_receipt: Path, *, launch=game_cohort.launch_case,
                     preflight=game_memory_watchdog.mac_preflight_factorial,
                     gate=pre_case_gate, idle=idle_after_exit,
                     verify_exit=verified_exited_case) -> dict:
    plan, parent, systems = factorial.load()
    game_case.imported_source_hashes()
    parity = game_source_parity.verify_saved_receipt(source_parity_receipt)
    cases = factorial.order()
    paths = validate_bindings(binding_folder, cases)
    first = factorial.SEEDS[0]
    base = paths[factorial.case_id(first, "neutral", "qwen4_base")]
    tuned = paths[factorial.case_id(first, "neutral", "qwen4_r5_adapter")]
    import game_factorial_isolation
    isolation = game_factorial_isolation.verify_saved_receipt(base, tuned,
                                                              isolation_receipt)
    batch_manifest = binding_folder / "_meta/MANIFEST.json"
    batch_data = json.loads(batch_manifest.read_bytes())
    seed_receipt = Path(batch_data["seed_freshness_receipt_path"])
    freshness.verify_mini_receipt(seed_receipt, recheck=True,
        current_batch=binding_folder,
        current_batch_manifest_sha256=game_case.sha(batch_manifest.read_bytes()),
        current_isolation=isolation_receipt.parent,
        current_isolation_receipt_sha256=game_case.sha(
            isolation_receipt.read_bytes()))
    preflight()
    root = game_case.ROOT / plan["outputs"]["raw_root"]
    require(root.resolve(strict=False).is_relative_to(
                game_case.LOCAL_ROOT.resolve(strict=True)) and not root.is_symlink(),
            "Factorial case output escapes ignored Research5")
    root.mkdir(parents=True, exist_ok=True)
    attempt_path = root / "COHORT_ATTEMPT.json"
    events_path = root / "COHORT_EVENTS.jsonl"
    require(not attempt_path.exists() and not events_path.exists()
            and all(not (root / str(case["seed"]) / case["condition"] /
                         case["arm"]).exists() for case in cases),
            "Factorial Game already has evidence; no automatic retry")
    attempt = {"schema": SCHEMA, "status": "started",
               "profile_id": factorial.PROFILE_ID,
               "protocol_sha256": factorial.PROTOCOL_SHA256,
               "parent_protocol_sha256": factorial.PARENT_SHA256,
               "source_parity_receipt_sha256": game_case.sha(
                   source_parity_receipt.resolve(strict=True).read_bytes()),
               "source_parity_snapshot_sha256": parity["copied_snapshot_sha256"],
               "isolation_receipt_sha256": game_case.sha(
                   isolation_receipt.resolve(strict=True).read_bytes()),
               "selected_adapter_sha256": isolation["adapter_sha256"],
               "binding_batch_manifest_path": str((
                   binding_folder / "_meta/MANIFEST.json").resolve(strict=True)),
               "binding_batch_manifest_sha256": game_case.sha((
                   binding_folder / "_meta/MANIFEST.json").read_bytes()),
               "seed_freshness_receipt_path": str(seed_receipt.resolve(strict=True)),
               "seed_freshness_receipt_sha256": game_case.sha(
                   seed_receipt.read_bytes()),
               "windows_r4_seed_receipt_sha256":
                   batch_data["windows_r4_seed_receipt_sha256"],
               "order": cases,
               "systems_sha256": dict(factorial.SYSTEM_SHA256),
               "started_utc": datetime.now(timezone.utc).isoformat(),
               "parent_pid": os.getpid()}
    with attempt_path.open("xb") as output:
        output.write(game_case.json_bytes(attempt))
    with events_path.open("xb"):
        pass
    attempted = worker_exited_zero = verified_stops = nonzero_exits = 0
    for case in cases:
        binding_path = paths[case["case_id"]]
        try:
            gate(binding_path, case)
            result = launch(binding_path, seconds=5400,
                worker=Path(game_factorial_case.__file__),
                memory_dir=root / "_watchdog",
                policy_profile="factorial")
            require(isinstance(result, dict) and isinstance(result.get("status"), str),
                    "Factorial child returned no parent result")
        except Exception as exc:
            attempt["status"] = "stopped_after_incomplete_gate"
            attempt["stopped_before_case_id"] = case["case_id"]
            attempt["gate_error_type"] = type(exc).__name__
            break
        attempted += 1
        row = {"schema": "research5.qwen4-factorial-cohort-case-event.v1",
               "ordinal": case["ordinal"], "case_id": case["case_id"],
               "condition": case["condition"], "arm": case["arm"],
               "seed": case["seed"], **result}
        try:
            confirmed_exit = verify_exit(result, binding=binding_path,
                                         raw_root=root)
        except Exception as exc:
            confirmed_exit = False
            row["verification_error_type"] = type(exc).__name__
        if not confirmed_exit:
            row["cohort_gate_status"] = "child_identity_or_exit_unverified"
            game_cohort._append(events_path, row)
            attempt["status"] = "stopped_after_incomplete_gate"
            attempt["stopped_after_case_id"] = case["case_id"]
            attempt["gate_error_type"] = "UnverifiedChildExit"
            break
        if result["status"] == "child_exited" and result.get("exit_code") == 0:
            directory = (root / str(case["seed"]) / case["condition"] /
                         case["arm"])
            closeout = directory / "CLOSEOUT.json"
            manifest_file = directory / "MANIFEST.json"
            private_events = directory / "EVENTS.jsonl"
            try:
                closeout_data = json.loads(closeout.read_bytes())
                manifest_data = json.loads(manifest_file.read_bytes())
                good_closeout = (not closeout.is_symlink()
                    and not manifest_file.is_symlink()
                    and not private_events.is_symlink()
                    and closeout_data.get("schema") == game_factorial_case.CASE_SCHEMA
                    and closeout_data.get("status") == "closed"
                    and closeout_data.get("profile_id") == factorial.PROFILE_ID
                    and closeout_data.get("condition") == case["condition"]
                    and closeout_data.get("case_id") == case["case_id"]
                    and closeout_data.get("event_sha256") ==
                        game_case.sha(private_events.read_bytes())
                    and manifest_data.get("schema") == game_factorial_case.CASE_SCHEMA
                    and manifest_data.get("case_id") == case["case_id"]
                    and manifest_data.get("protocol_sha256") == factorial.PROTOCOL_SHA256
                    and manifest_data.get("system_instruction_sha256") ==
                        factorial.SYSTEM_SHA256[case["condition"]])
            except (OSError, ValueError, TypeError):
                good_closeout = False
            if not good_closeout:
                row["cohort_gate_status"] = "missing_case_closeout_after_zero_exit"
                game_cohort._append(events_path, row)
                attempt["status"] = "stopped_after_incomplete_gate"
                attempt["stopped_after_case_id"] = case["case_id"]
                attempt["gate_error_type"] = "MissingCaseCloseout"
                break
            worker_exited_zero += 1
            game_cohort._append(events_path, row)
            continue
        if (result["status"] == "parent_wall_timeout"
                or result["status"] == "child_exited"
                and type(result.get("exit_code")) is int
                and result["exit_code"] != 0):
            if result["status"] == "child_exited":
                failure_path = (root / str(case["seed"]) / case["condition"] /
                                case["arm"] / "FAILURE.json")
                if result["exit_code"] in {130, -2} or failure_path.exists():
                    row["cohort_gate_status"] = (
                        "manual_interrupt" if result["exit_code"] in {130, -2}
                        else "worker_reported_python_failure")
                    game_cohort._append(events_path, row)
                    attempt["status"] = "stopped_after_incomplete_gate"
                    attempt["stopped_after_case_id"] = case["case_id"]
                    attempt["gate_error_type"] = row["cohort_gate_status"]
                    break
            if result["status"] == "parent_wall_timeout":
                verified_stops += 1
            else:
                nonzero_exits += 1
            if case["ordinal"] < len(cases):
                try:
                    row["idle_check"] = idle(case, root)
                except Exception as exc:
                    row["idle_check"] = {"status": "fatal_idle_error",
                                         "error_type": type(exc).__name__}
                game_cohort._append(events_path, row)
                if row["idle_check"].get("status") == "ready":
                    continue
                attempt["status"] = "stopped_after_incomplete_gate"
                attempt["stopped_after_case_id"] = case["case_id"]
                attempt["gate_error_type"] = row["idle_check"].get("status")
                break
            game_cohort._append(events_path, row)
            continue
        game_cohort._append(events_path, row)
        attempt["status"] = "stopped_after_incomplete_gate"
        attempt["stopped_after_case_id"] = case["case_id"]
        attempt["gate_error_type"] = "ChildOrWatchdogFailure"
        break
    else:
        attempt["status"] = "twelve_cells_attempted"
    attempt["attempted_cells"] = attempted
    attempt["worker_exited_zero"] = worker_exited_zero
    attempt["verified_parent_stops"] = verified_stops
    attempt["nonzero_worker_exits"] = nonzero_exits
    attempt["unattempted_cells"] = len(cases) - attempted
    attempt["finished_utc"] = datetime.now(timezone.utc).isoformat()
    with (root / "COHORT_CLOSEOUT.json").open("xb") as output:
        output.write(game_case.json_bytes(attempt))
    return attempt


def execute(binding_folder: Path, source_parity_receipt: Path,
            isolation_receipt: Path, *, launch=game_cohort.launch_case,
            preflight=game_memory_watchdog.mac_preflight_factorial,
            gate=pre_case_gate, idle=idle_after_exit,
            verify_exit=verified_exited_case) -> dict:
    with owner.claim("factorial_cohort"):
        return _execute_claimed(binding_folder, source_parity_receipt,
            isolation_receipt, launch=launch, preflight=preflight,
            gate=gate, idle=idle, verify_exit=verify_exit)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bindings-dir", type=Path)
    parser.add_argument("--source-parity-receipt", type=Path)
    parser.add_argument("--isolation-receipt", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    try:
        factorial.load()
        if not args.execute:
            print(json.dumps({"schema": SCHEMA, "status": "plan_only_no_model_call",
                              "protocol_sha256": factorial.PROTOCOL_SHA256,
                              "cases": factorial.order()}, indent=2))
            return 0
        require(all((args.bindings_dir, args.source_parity_receipt,
                     args.isolation_receipt)),
                "Factorial execution needs bindings and both source/model receipts")
        result = execute(args.bindings_dir, args.source_parity_receipt,
                         args.isolation_receipt)
        print(json.dumps({"status": result["status"],
                          "attempted_cells": result["attempted_cells"],
                          "worker_exited_zero": result["worker_exited_zero"],
                          "verified_parent_stops": result["verified_parent_stops"],
                          "nonzero_worker_exits": result["nonzero_worker_exits"]}))
        return 0 if result["status"] == "twelve_cells_attempted" else 2
    except Exception as exc:
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__}),
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
