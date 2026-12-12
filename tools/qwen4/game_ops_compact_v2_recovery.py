"""Append-only R5 recovery for expired *historical* Game replay leases.

The frozen evaluator remains byte-fixed. A receipt proves each completed case
ran within its original lease interval and binds its unchanged evidence. Only
the parent evaluator's `_read_audit` call for receipt-listed cases may use that
case-time proof. Fresh bindings, live workers, and model access retain the
original current-time lease gate in their separate processes.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import game_ops_compact_v2_eval as frozen_eval
import qualify


SCHEMA = "research5.qwen4-compact-v2-historical-lease-recovery.v1"
CASE_SCHEMA = "research5.qwen4-compact-v2-case-time-lease.v1"
STATUS = "sealed_case_time_replay_only"
ROOT = frozen_eval.ROOT
PRIVATE = frozen_eval.PRIVATE / "historical_lease_recovery"
EPOCHS = frozen_eval.EPOCHS


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def sha(path: Path) -> str:
    return qualify.sha256(path)


def regular(path: Path) -> Path:
    return frozen_eval.private(path)


def read(path: Path) -> dict:
    return frozen_eval.read_json(regular(path))


def utc(value: Any) -> datetime:
    require(isinstance(value, str), "Case-time lease timestamp is missing")
    moment = datetime.fromisoformat(value)
    require(moment.tzinfo is not None, "Case-time lease timestamp has no timezone")
    return moment.astimezone(timezone.utc)


def case_time(lease: dict, guard: dict, manifest: dict | None,
              closeout: dict | None) -> dict:
    """A historical case must have started and finished within its old lease."""
    issued, expires = utc(lease.get("issued_utc")), utc(lease.get("expires_utc"))
    watchdog_start = utc(guard.get("started_utc"))
    case_start = utc(manifest.get("started_utc")) if manifest else watchdog_start
    case_end = utc(closeout.get("finished_utc")) if closeout else utc(
        guard.get("finished_utc"))
    watchdog_end = utc(guard.get("finished_utc"))
    require(issued < watchdog_start <= case_start <= case_end <= watchdog_end < expires,
            "Historical Game case was not entirely inside its issued lease")
    return {"lease_issued_utc": issued.isoformat(),
            "watchdog_started_utc": watchdog_start.isoformat(),
            "case_started_utc": case_start.isoformat(),
            "case_finished_utc": case_end.isoformat(),
            "watchdog_finished_utc": watchdog_end.isoformat(),
            "lease_expires_utc": expires.isoformat()}


def case_receipt_path(phase: str, arm: str, seed: int) -> Path:
    return PRIVATE / "cases" / phase / arm / f"{seed}_{arm}.json"


def head() -> str:
    environment = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    result = subprocess.run(["git", "--no-optional-locks", "-C", str(ROOT),
                             "rev-parse", "HEAD"], capture_output=True,
                            timeout=30, check=True, env=environment)
    return result.stdout.decode().strip()


def source_commit_is_ancestor(recorded: Any) -> bool:
    """Provenance survives later append-only result commits on this R5 branch."""
    if (not isinstance(recorded, str) or
            re.fullmatch(r"[0-9a-f]{40}", recorded) is None):
        return False
    environment = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    object_type = subprocess.run(
        ["git", "--no-optional-locks", "-C", str(ROOT),
         "cat-file", "-t", recorded], capture_output=True,
        timeout=30, check=False, env=environment)
    if object_type.returncode != 0 or object_type.stdout.strip() != b"commit":
        return False
    lineage = subprocess.run(
        ["git", "--no-optional-locks", "-C", str(ROOT),
         "merge-base", "--is-ancestor", recorded, "HEAD"],
        capture_output=True, timeout=30, check=False, env=environment)
    return lineage.returncode == 0


@lru_cache(maxsize=16)
def committed_blob_sha(recorded: str, relative: str) -> str | None:
    """Read the immutable Git blob at the recorded R5 source commit."""
    path = Path(relative)
    if (path.is_absolute() or ".." in path.parts or
            ":" in relative or "\\" in relative):
        return None
    environment = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    result = subprocess.run(
        ["git", "--no-optional-locks", "-C", str(ROOT),
         "show", f"{recorded}:{relative}"], capture_output=True,
        timeout=30, check=False, env=environment)
    return frozen_eval.digest(result.stdout) if result.returncode == 0 else None


def source_commit_binds_files(recorded: Any,
                              files_sha256: dict[str, str]) -> bool:
    if not source_commit_is_ancestor(recorded):
        return False
    return all((ROOT / relative).is_file()
               and not (ROOT / relative).is_symlink()
               and sha(ROOT / relative) == expected
               and committed_blob_sha(recorded, relative) == expected
               for relative, expected in files_sha256.items())


def source_files(value: dict) -> dict[str, str]:
    return {
        Path(__file__).resolve().relative_to(ROOT.resolve()).as_posix():
            value["wrapper_sha256"],
        Path(frozen_eval.__file__).resolve().relative_to(
            ROOT.resolve()).as_posix(): value["original_evaluator_sha256"],
    }


def _summary(phase: str, arm: str, seeds: tuple[int, ...]) -> tuple[Path, dict]:
    path = regular(frozen_eval.phase_dir(phase, arm) / "SUMMARY.json")
    row = read(path)
    require(row.get("schema") == frozen_eval.SUMMARY_SCHEMA
            and row.get("profile_id") == frozen_eval.PROFILE_ID
            and row.get("profile_sha256") == frozen_eval.profile()[1]
            and row.get("phase") == phase and row.get("arm") == arm
            and row.get("seeds") == list(seeds)
            and row.get("planned_cases") == len(seeds)
            and row.get("attempted_cases") == len(seeds)
            and row.get("audited_complete", -1) +
                row.get("incomplete_unknown", -1) == len(seeds)
            and set(row.get("case_audit_path_by_seed", {})) ==
                set(map(str, seeds))
            and set(row.get("case_audit_sha256", {})) ==
                set(map(str, seeds)),
            "Historical Game summary identity or denominator differs")
    return path, row


def _case_evidence(phase: str, arm: str, seed: int) -> dict:
    """Bind one strict-run case, including an optional technical-incomplete prefix."""
    folder = frozen_eval.phase_dir(phase, arm)
    stem = f"{seed}_{arm}"
    expected = frozen_eval.case_id(phase, seed, arm)
    paths = {
        "binding": regular(folder / "bindings" / f"{stem}.json"),
        "lease": regular(folder / "leases" / f"{stem}.json"),
        "audit": regular(folder / "audits" / f"{stem}.json"),
        "controller": regular(folder / "controllers" / f"{stem}.json"),
        "guard": regular(folder / "_watchdog" / f"{stem}.watchdog.json"),
    }
    for name, filename in (("manifest", "MANIFEST.json"),
                           ("closeout", "CLOSEOUT.json"),
                           ("events", "EVENTS.jsonl")):
        optional = folder / "cases" / stem / filename
        if optional.exists():
            paths[name] = regular(optional)
    binding, lease = read(paths["binding"]), read(paths["lease"])
    audit, controller = read(paths["audit"]), read(paths["controller"])
    guard = read(paths["guard"])
    manifest = read(paths["manifest"]) if "manifest" in paths else None
    closeout = read(paths["closeout"]) if "closeout" in paths else None
    frozen_row, frozen_sha, world, _ = frozen_eval.frozen()
    require(binding.get("schema") == frozen_eval.BINDING_SCHEMA
            and binding.get("profile_id") == frozen_eval.PROFILE_ID
            and binding.get("phase") == phase
            and binding.get("arm") == arm
            and binding.get("seed") == seed
            and binding.get("case_id") == expected
            and binding.get("protocol_sha256") == frozen_row["profile_sha256"]
            and binding.get("frozen_receipt_sha256") == frozen_sha
            and binding.get("model_dir") == frozen_row["model_dir"]
            and Path(binding.get("lease_file", "")).resolve() == paths["lease"]
            and binding.get("lease_sha256") == sha(paths["lease"]),
            "Historical binding and immutable lease bytes differ")
    require(lease.get("schema") == qualify.LEASE_SCHEMA
            and lease.get("owner") == frozen_eval.LEASE_OWNER
            and lease.get("profile_id") == frozen_eval.PROFILE_ID
            and lease.get("case_id") == expected
            and lease.get("model_dir") == frozen_row["model_dir"]
            and lease.get("protocol_sha256") == frozen_row["profile_sha256"],
            "Historical lease owner/model/case/profile/protocol differs")
    complete_replay = (audit.get("integrity_status") == "verified"
                       and audit.get("replay_passed") is True)
    verified_incomplete = (audit.get("integrity_status") ==
                           "watchdog_verified_no_complete_worker"
                           and audit.get("evidence_status") == "incomplete"
                           and audit.get("replay_passed") is False
                           and audit.get("survival_hours") is None)
    require(audit.get("schema") == frozen_eval.AUDIT_SCHEMA
            and (complete_replay or verified_incomplete)
            and audit.get("phase") == phase
            and audit.get("seed") == seed
            and audit.get("arm") == arm
            and audit.get("case_id") == expected
            and audit.get("binding_sha256") ==
                frozen_eval.game_inference._binding_hash(binding)
            and audit.get("watchdog_receipt_sha256") == sha(paths["guard"])
            and (audit.get("event_sha256") == sha(paths["events"])
                 if "events" in paths and complete_replay else
                 audit.get("event_sha256") is None if "events" not in paths else
                 True),
            "Historical replay audit or case hashes differ")
    result = controller.get("watchdog_result")
    require(controller.get("case_id") == expected
            and controller.get("binding_sha256") == sha(paths["binding"])
            and isinstance(result, dict)
            and result.get("status") in {"child_exited", "parent_wall_timeout"}
            and result.get("watchdog_receipt_sha256") == sha(paths["guard"])
            and Path(str(result.get("watchdog_receipt_path", ""))).resolve() ==
                paths["guard"]
            and guard.get("schema") == frozen_eval.watchdog.RECEIPT_SCHEMA
            and guard.get("status") == result["status"]
            and guard.get("child_exit_code") == result.get("exit_code")
            and guard.get("startup_identity_verified") is True
            and type(guard.get("child_pid")) is int
            and guard["child_pid"] > 0
            and guard.get("worker_script") == str(frozen_eval.WORKER.resolve())
            and Path(str(guard.get("binding_path", ""))).resolve() ==
                paths["binding"]
            and guard.get("policy_profile") == "factorial"
            and guard.get("memory_policy") == "none_telemetry_only"
            and guard.get("source_sha256") == sha(Path(frozen_eval.watchdog.__file__))
            and (result["status"] != "parent_wall_timeout" or
                 guard.get("signal_status") in {
                    "terminated_verified_child", "killed_verified_child",
                    "already_exited"})
            and (manifest is None or
                 manifest.get("schema") == frozen_eval.CASE_SCHEMA
                 and manifest.get("case_id") == expected
                 and manifest.get("worker_pid") == guard["child_pid"]
                 and manifest.get("world") == world)
            and (closeout is None or
                 closeout.get("schema") == frozen_eval.CASE_SCHEMA
                 and closeout.get("status") == "closed"
                 and closeout.get("case_id") == expected
                 and "events" in paths
                 and closeout.get("event_sha256") == sha(paths["events"])),
            "Historical watchdog/case closeout identity differs")
    require(not complete_replay or
            (manifest is not None and closeout is not None
             and "events" in paths and result["status"] == "child_exited"
             and result.get("exit_code") == 0),
            "Replay-audited completed case lacks full immutable evidence")
    timestamps = case_time(lease, guard, manifest, closeout)
    return {"phase": phase, "arm": arm, "seed": seed,
            "case_id": expected,
            "paths_sha256": {name: {"path": str(path), "sha256": sha(path)}
                             for name, path in paths.items()},
            "timestamps": timestamps,
            "original_evidence_status": audit.get("evidence_status"),
            "original_integrity_status": audit["integrity_status"],
            "adapter_sha256": binding.get("adapter", {}).get("adapter_sha256")
                if binding.get("adapter") else None,
            "frozen_receipt_sha256": frozen_sha}


def seal_case(phase: str, arm: str, seed: int) -> dict:
    """Append one case-time proof immediately after its strict run returns."""
    target = case_receipt_path(phase, arm, seed)
    require(not target.exists() and not target.is_symlink(),
            "Case-time recovery receipt already exists")
    frozen_row, frozen_sha, _, _ = frozen_eval.frozen()
    value = {"schema": CASE_SCHEMA, "status": STATUS,
             "source_commit": head(),
             "original_evaluator_sha256": sha(Path(frozen_eval.__file__)),
             "wrapper_sha256": sha(Path(__file__)),
             "frozen_receipt_sha256": frozen_sha,
             "profile_sha256": frozen_row["profile_sha256"],
             "case": _case_evidence(phase, arm, seed),
             "model_calls_for_sealing": 0,
             "created_utc": datetime.now(timezone.utc).isoformat()}
    frozen_eval.write_once(target, value)
    return {"receipt": str(target), "sha256": sha(target),
            "case_id": value["case"]["case_id"]}


def verify_case_receipt(path: Path) -> dict:
    target = regular(path)
    value = read(target)
    case = value.get("case")
    require(isinstance(case, dict) and
            target == case_receipt_path(case.get("phase"), case.get("arm"),
                                        case.get("seed")).resolve(strict=True),
            "Case-time recovery receipt path differs")
    frozen_row, frozen_sha, _, _ = frozen_eval.frozen()
    require(value.get("schema") == CASE_SCHEMA
            and value.get("status") == STATUS
            and source_commit_binds_files(value.get("source_commit"),
                                          source_files(value))
            and value.get("original_evaluator_sha256") ==
                sha(Path(frozen_eval.__file__)) ==
                frozen_row["evaluator_sha256"]
            and value.get("wrapper_sha256") == sha(Path(__file__))
            and value.get("frozen_receipt_sha256") == frozen_sha
            and value.get("profile_sha256") == frozen_row["profile_sha256"]
            and value.get("model_calls_for_sealing") == 0
            and case == _case_evidence(case["phase"], case["arm"],
                                      case["seed"]),
            "Case-time recovery source/lease/evidence bytes changed")
    return value


def _case(phase: str, arm: str, seed: int, summary: dict) -> dict:
    target = case_receipt_path(phase, arm, seed)
    sealed = verify_case_receipt(target)
    case = sealed["case"]
    require(summary["case_audit_path_by_seed"][str(seed)] ==
                case["paths_sha256"]["audit"]["path"]
            and summary["case_audit_sha256"][str(seed)] ==
                case["paths_sha256"]["audit"]["sha256"],
            "Case-time receipt differs from immutable phase summary")
    return {**case, "case_receipt_path": str(target.resolve(strict=True)),
            "case_receipt_sha256": sha(target)}


def _groups(through_epoch: int, include_final: bool) -> list[tuple[str, str,
                                                                tuple[int, ...]]]:
    require(type(through_epoch) is int and through_epoch in EPOCHS,
            "Recovery history must end at a completed monitor epoch")
    groups = [("monitor", "qwen4_base", frozen_eval.MONITOR_SEEDS)]
    groups.extend(("monitor", f"qwen4_r5_epoch{epoch:02d}",
                   frozen_eval.MONITOR_SEEDS)
                  for epoch in EPOCHS if epoch <= through_epoch)
    if include_final:
        require(through_epoch == EPOCHS[-1],
                "Final historical replay requires all monitor epochs")
        selection = read(frozen_eval.PRIVATE / "SELECTION.json")
        epoch = selection.get("selected_epoch")
        require(epoch in EPOCHS, "No frozen selected epoch for final history")
        groups.extend((("final", "qwen4_base", frozen_eval.FINAL_SEEDS),
                       ("final", f"qwen4_r5_epoch{epoch:02d}",
                        frozen_eval.FINAL_SEEDS)))
    return groups


def receipt_path(through_epoch: int, include_final: bool) -> Path:
    return PRIVATE / ("through_final" if include_final else
                      f"through_epoch{through_epoch:02d}") / "RECEIPT.json"


def _previous(through_epoch: int, include_final: bool) -> Path | None:
    if include_final:
        return receipt_path(EPOCHS[-1], False)
    if through_epoch > EPOCHS[0]:
        return receipt_path(through_epoch - 1, False)
    return None


def build_receipt(through_epoch: int, include_final: bool) -> dict:
    freeze_row, frozen_sha, _, _ = frozen_eval.frozen()
    previous = _previous(through_epoch, include_final)
    if previous is not None:
        verify_receipt(previous)
    groups = []
    for phase, arm, seeds in _groups(through_epoch, include_final):
        summary_path, summary = _summary(phase, arm, seeds)
        cases = [_case(phase, arm, seed, summary) for seed in seeds]
        groups.append({"phase": phase, "arm": arm,
                       "summary_path": str(summary_path),
                       "summary_sha256": sha(summary_path),
                       "cases": cases})
    return {"schema": SCHEMA, "status": STATUS,
            "through_epoch": through_epoch, "include_final": include_final,
            "source_commit": head(),
            "original_evaluator_path": str(Path(frozen_eval.__file__).resolve()),
            "original_evaluator_sha256": sha(Path(frozen_eval.__file__)),
            "wrapper_path": str(Path(__file__).resolve()),
            "wrapper_sha256": sha(Path(__file__)),
            "frozen_receipt_path": str(frozen_eval.PRIVATE / "FROZEN.json"),
            "frozen_receipt_sha256": frozen_sha,
            "profile_sha256": freeze_row["profile_sha256"],
            "source_inventory_sha256": freeze_row["source_inventory_sha256"],
            "previous_receipt_sha256": sha(previous) if previous else None,
            "groups": groups,
            "model_calls_for_recovery_receipt": 0,
            "historical_lease_scope": "parent_read_audit_only_case_time",
            "created_utc": datetime.now(timezone.utc).isoformat()}


def seal_history(through_epoch: int, include_final: bool) -> dict:
    target = receipt_path(through_epoch, include_final)
    require(not target.exists() and not target.is_symlink(),
            "Recovery receipt already exists; no overwrite")
    # Prior cases predate this wrapper; current cases are sealed directly after
    # strict _run_cell returns. Both paths write each case receipt only once.
    for phase, arm, seeds in _groups(through_epoch, include_final):
        _summary(phase, arm, seeds)
        for seed in seeds:
            case_path = case_receipt_path(phase, arm, seed)
            if case_path.exists():
                verify_case_receipt(case_path)
            else:
                seal_case(phase, arm, seed)
    value = build_receipt(through_epoch, include_final)
    frozen_eval.write_once(target, value)
    return {"status": STATUS, "receipt": str(target),
            "sha256": sha(target), "through_epoch": through_epoch,
            "include_final": include_final,
            "historical_cases": sum(len(group["cases"])
                                    for group in value["groups"])}


def verify_receipt(path: Path) -> dict:
    target = regular(path)
    value = read(target)
    through_epoch = value.get("through_epoch")
    include_final = value.get("include_final")
    require(type(include_final) is bool
            and type(through_epoch) is int and through_epoch in EPOCHS
            and target == receipt_path(through_epoch, include_final).resolve(),
            "Recovery receipt path or scope differs")
    previous = _previous(through_epoch, include_final)
    if previous is not None:
        verify_receipt(previous)
    freeze_row, frozen_sha, _, _ = frozen_eval.frozen()
    require(value.get("schema") == SCHEMA
            and value.get("status") == STATUS
            and source_commit_binds_files(value.get("source_commit"),
                                          source_files(value))
            and value.get("original_evaluator_path") ==
                str(Path(frozen_eval.__file__).resolve())
            and value.get("original_evaluator_sha256") ==
                sha(Path(frozen_eval.__file__)) ==
                freeze_row["evaluator_sha256"]
            and value.get("wrapper_path") == str(Path(__file__).resolve())
            and value.get("wrapper_sha256") == sha(Path(__file__))
            and value.get("frozen_receipt_path") ==
                str(frozen_eval.PRIVATE / "FROZEN.json")
            and value.get("frozen_receipt_sha256") == frozen_sha
            and value.get("profile_sha256") == freeze_row["profile_sha256"]
            and value.get("source_inventory_sha256") ==
                freeze_row["source_inventory_sha256"]
            and value.get("previous_receipt_sha256") ==
                (sha(previous) if previous else None)
            and value.get("model_calls_for_recovery_receipt") == 0
            and value.get("historical_lease_scope") ==
                "parent_read_audit_only_case_time",
            "Versioned recovery source/lineage/frozen binding differs")
    expected = build_receipt_without_clock(through_epoch, include_final)
    require(value.get("groups") == expected,
            "Historical Game case/lease/guard/audit bytes changed")
    return value


def build_receipt_without_clock(through_epoch: int,
                                include_final: bool) -> list[dict]:
    groups = []
    for phase, arm, seeds in _groups(through_epoch, include_final):
        summary_path, summary = _summary(phase, arm, seeds)
        groups.append({"phase": phase, "arm": arm,
                       "summary_path": str(summary_path),
                       "summary_sha256": sha(summary_path),
                       "cases": [_case(phase, arm, seed, summary)
                                 for seed in seeds]})
    return groups


@contextmanager
def historical_case_lease(record: dict):
    """Swap the lease clock only around one archived `_read_audit` call."""
    target = Path(record["paths_sha256"]["lease"]["path"]).resolve(strict=True)
    expected_sha = record["paths_sha256"]["lease"]["sha256"]
    lease = read(target)
    original_check = qualify.check_lease

    def at_case_time(path: Path, model_dir: Path,
                     owner: str = "qwen4-qualification") -> dict:
        actual = Path(path).resolve(strict=True)
        if actual != target:
            return original_check(path, model_dir, owner=owner)
        require(owner == frozen_eval.LEASE_OWNER
                and sha(target) == expected_sha
                and Path(str(lease["model_dir"])).resolve(strict=True) ==
                    Path(model_dir).resolve(strict=True)
                and lease.get("schema") == qualify.LEASE_SCHEMA
                and lease.get("owner") == owner
                and lease.get("case_id") == record["case_id"]
                and lease.get("profile_id") == frozen_eval.PROFILE_ID
                and lease.get("protocol_sha256") == frozen_eval.profile()[1]
                and utc(lease["issued_utc"]) <
                    utc(record["timestamps"]["watchdog_started_utc"])
                and utc(record["timestamps"]["watchdog_finished_utc"]) <
                    utc(lease["expires_utc"]),
                "Archived lease does not authorize this exact case-time replay")
        return {"owner": owner, "expires_utc": lease["expires_utc"],
                "lease_sha256": expected_sha}

    qualify.check_lease = at_case_time
    try:
        yield
    finally:
        unchanged = qualify.check_lease is at_case_time
        qualify.check_lease = original_check
        require(unchanged, "Historical replay lease hook was unexpectedly changed")


@contextmanager
def parent_replay_scope(receipt: dict):
    """Fresh cell creation remains strict; only listed old read-audits differ."""
    original_read = frozen_eval._read_audit
    original_run = frozen_eval._run_cell
    lookup = {(case["phase"], case["seed"], case["arm"]): case
              for group in receipt["groups"] for case in group["cases"]}
    require(len(lookup) == sum(len(group["cases"])
                               for group in receipt["groups"]),
            "Historical recovery receipt has duplicate cases")

    def replay(phase: str, seed: int, arm: str):
        case = lookup.get((phase, seed, arm))
        if case is None:
            case_path = case_receipt_path(phase, arm, seed)
            if case_path.exists():
                case = verify_case_receipt(case_path)["case"]
            else:
                return original_read(phase, seed, arm)
        with historical_case_lease(case):
            return original_read(phase, seed, arm)

    def run_new(phase: str, seed: int, arm: str,
                run_dir: Path | None, selection_sha: str | None):
        require(not case_receipt_path(phase, arm, seed).exists(),
                "New Game case already has a recovery receipt")
        # The frozen evaluator performs all current-time lease checks and the
        # worker uses a fresh interpreter with the original strict validator.
        result = original_run(phase, seed, arm, run_dir, selection_sha)
        seal_case(phase, arm, seed)
        return result

    require(frozen_eval._read_audit is original_read,
            "Frozen evaluator read-audit entry point changed")
    require(frozen_eval._run_cell is original_run,
            "Frozen evaluator strict new-case entry point changed")
    frozen_eval._read_audit = replay
    frozen_eval._run_cell = run_new
    try:
        yield
    finally:
        unchanged = (frozen_eval._read_audit is replay
                     and frozen_eval._run_cell is run_new)
        frozen_eval._read_audit = original_read
        frozen_eval._run_cell = original_run
        require(unchanged, "Historical replay hook was unexpectedly changed")


def preflight_history(receipt_path_arg: Path) -> dict:
    receipt = verify_receipt(receipt_path_arg)
    with parent_replay_scope(receipt):
        summaries = [frozen_eval._checked_summary(
            group["phase"], group["arm"],
            frozen_eval.MONITOR_SEEDS if group["phase"] == "monitor"
            else frozen_eval.FINAL_SEEDS)
            for group in receipt["groups"]]
    require(len(summaries) == len(receipt["groups"]),
            "Historical Game summary replay count differs")
    return {"status": "historical_replay_verified",
            "receipt_sha256": sha(receipt_path_arg),
            "summary_count": len(summaries),
            "case_count": sum(len(group["cases"])
                              for group in receipt["groups"]),
            "model_calls": 0}


def execute(mode: str, *, receipt_path_arg: Path,
            run_dir: Path | None, epoch: int | None,
            r4_repo: Path) -> dict:
    receipt = verify_receipt(receipt_path_arg)
    through = receipt["through_epoch"]
    include_final = receipt["include_final"]
    require(sys.platform == "darwin", "Recovery Game execution is Mini only")
    if mode == "run-monitor":
        require(run_dir is not None and epoch in EPOCHS
                and epoch == through + 1 and not include_final,
                "Monitor recovery needs history through the prior epoch")
    elif mode == "select":
        require(run_dir is not None and through == EPOCHS[-1]
                and not include_final and epoch is None,
                "Selection recovery needs all monitor history")
    elif mode == "run-final":
        require(run_dir is not None and through == EPOCHS[-1]
                and not include_final and epoch is None,
                "Fresh final Game recovery needs all monitor history")
    else:
        require(mode == "export" and through == EPOCHS[-1]
                and include_final and run_dir is None and epoch is None,
                "Sanitized export recovery needs final case-time history")
    with parent_replay_scope(receipt):
        if mode == "run-monitor":
            return frozen_eval.run_monitor(epoch, run_dir)
        if mode == "select":
            return frozen_eval.select(run_dir)
        if mode == "run-final":
            return frozen_eval.run_final(run_dir, r4_repo)
        return frozen_eval.export_sanitized()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("seal-history", "verify-history",
                                         "preflight-history",
                                         "run-monitor", "select", "run-final",
                                         "export"))
    parser.add_argument("--through-epoch", type=int)
    parser.add_argument("--include-final", action="store_true")
    parser.add_argument("--history-receipt", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--epoch", type=int)
    parser.add_argument("--research4-repo", type=Path,
                        default=ROOT.parent / "Research4")
    args = parser.parse_args(argv)
    try:
        if args.mode == "seal-history":
            require(args.through_epoch in EPOCHS and
                    args.history_receipt is None and args.run_dir is None and
                    args.epoch is None,
                    "Seal-history needs only through-epoch and final flag")
            result = seal_history(args.through_epoch, args.include_final)
        elif args.mode == "verify-history":
            require(args.history_receipt is not None,
                    "Verify-history needs exact receipt path")
            receipt = verify_receipt(args.history_receipt)
            result = {"status": "verified", "receipt":
                str(args.history_receipt), "sha256": sha(args.history_receipt),
                "through_epoch": receipt["through_epoch"],
                "include_final": receipt["include_final"]}
        elif args.mode == "preflight-history":
            require(args.history_receipt is not None,
                    "Preflight-history needs exact receipt path")
            result = preflight_history(args.history_receipt)
        else:
            require(args.history_receipt is not None,
                    "Recovery run needs an append-only history receipt")
            result = execute(args.mode, receipt_path_arg=args.history_receipt,
                             run_dir=args.run_dir, epoch=args.epoch,
                             r4_repo=args.research4_repo)
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__,
                          "error": str(exc)[:300]}, sort_keys=True),
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
