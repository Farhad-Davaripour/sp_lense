"""Exact-child wall controller for Research5 Game-operations SFT.

Only the named trainer child may be signalled. Free memory and swap are
recorded, never used as launch or stop thresholds. The child itself claims
the shared Research5 model-owner lock before loading Qwen4.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
from typing import Callable

import game_memory_watchdog
import game_ops_v2_train as sft
import qualify


SCHEMA = "research5.qwen4-game-operations-parent-controller.v2"
SAMPLE_SCHEMA = "research5.qwen4-game-operations-parent-sample.v2"
ROOT = qualify.ROOT
TRAINER = ROOT / "tools/qwen4/game_ops_v2_train.py"
EVIDENCE_ROOT = sft.PRIVATE / "controller_attempts"
WALL = {"proof": 5400, "pilot": 5400, "train": 86400, "verify": 5400}


def require(ok: bool, message: str) -> None:
    if not ok:
        raise qualify.GateError(message)


def sha(path: Path) -> str:
    return qualify.sha256(path)


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def append(path: Path, row: dict) -> None:
    with path.open("ab") as stream:
        stream.write(sft.canonical(row))
        stream.flush()
        os.fsync(stream.fileno())


def command_for(mode: str, worker_args: list[str]) -> list[str]:
    require(mode in WALL and isinstance(worker_args, list)
            and len(worker_args) >= 3 and worker_args[0] == mode
            and worker_args.count("--sft-protocol-sha256") == 1
            and worker_args.count("--runtime-repair-sha256") == 1,
            "Controller needs one exact proof/pilot/train/verify trainer argv")
    index = worker_args.index("--sft-protocol-sha256")
    repair_index = worker_args.index("--runtime-repair-sha256")
    require(index + 1 < len(worker_args)
            and worker_args[index + 1] == sft.SFT_PROTOCOL_SHA256
            and repair_index + 1 < len(worker_args)
            and worker_args[repair_index + 1] == sft.RUNTIME_REPAIR_SHA256
            and "--output-dir" in worker_args,
            "Trainer argv does not bind the frozen SFT protocol/output")
    if "--long-graph-only" in worker_args:
        require(mode == "proof"
                and worker_args.count("--long-graph-protocol-sha256") == 1
                and worker_args.count("--graph-branch") == 1,
                "Long-graph argv lacks its fixed proof branch/protocol")
        graph_index = worker_args.index("--long-graph-protocol-sha256")
        branch_index = worker_args.index("--graph-branch")
        require(graph_index + 1 < len(worker_args)
                and worker_args[graph_index + 1] == sft.LONG_GRAPH_SHA256
                and branch_index + 1 < len(worker_args)
                and worker_args[branch_index + 1] in
                    {"primary_chunk_full", "fallback_chunk_suffix_fp32"},
                "Long-graph branch or protocol SHA differs")
    return [sys.executable, "-B", str(TRAINER.resolve(strict=True)),
            *worker_args]


def ps_identity_line(pid: int) -> str:
    result = subprocess.run(["ps", "-ww", "-o", "uid=,ppid=,command=",
                             "-p", str(pid)], text=True, capture_output=True,
                            timeout=5, check=False)
    return result.stdout.strip() if result.returncode == 0 else ""


def verified_child(child, command: list[str], *,
                   ps_line: Callable[[int], str] = ps_identity_line,
                   uid: Callable[[], int] | None = None,
                   parent_pid: Callable[[], int] = os.getpid) -> bool:
    """Check one live direct child PID/UID/PPID and its complete argv."""
    if child.poll() is not None or type(child.pid) is not int or child.pid <= 0:
        return False
    fields = ps_line(child.pid).split(None, 2)
    if len(fields) != 3:
        return False
    try:
        observed_uid, observed_ppid = int(fields[0]), int(fields[1])
        argv = shlex.split(fields[2])
    except (ValueError, IndexError):
        return False
    uid = uid or os.getuid
    if (observed_uid != uid() or observed_ppid != parent_pid()
            or len(argv) != len(command) or argv[1:] != command[1:]):
        return False
    try:
        return (Path(argv[0]).resolve(strict=True) ==
                Path(command[0]).resolve(strict=True)
                and child.poll() is None)
    except OSError:
        return False


def stop_verified(child, command: list[str], *,
                  verify: Callable = verified_child) -> str:
    if child.poll() is not None:
        return "already_exited"
    if not verify(child, command):
        return "identity_unverified_no_signal"
    try:
        child.terminate()
    except ProcessLookupError:
        return "already_exited"
    try:
        child.wait(timeout=8)
        return "terminated_verified_child"
    except subprocess.TimeoutExpired:
        if not verify(child, command):
            return "identity_unverified_after_term_no_kill"
        child.kill()
        child.wait(timeout=5)
        return "killed_verified_child"


def owner_seen(child_pid: int, mode: str) -> bool:
    path = sft.MODEL_LOCK
    if not path.is_file() or path.is_symlink():
        return False
    try:
        value = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return False
    return (value.get("schema") == sft.OWNER_SCHEMA
            and value.get("role") == mode
            and value.get("protocol_sha256") == sft.SFT_PROTOCOL_SHA256
            and value.get("pid") == child_pid
            and value.get("uid") == os.getuid()
            and isinstance(value.get("nonce"), str)
            and len(value["nonce"]) == 32)


def check_no_competing_models() -> None:
    qualify.check_foreign_workloads()
    game_memory_watchdog.check_r5_model_workloads()
    require(not sft.OLD_FACTORIAL_LOCK.exists() and not sft.EVAL_LOCK.exists(),
            "An old R5 Game model owner appeared during SFT")


def checked_evidence(path: Path) -> Path:
    target = qualify.within_local(path, must_exist=False)
    require(target.parent == EVIDENCE_ROOT.resolve(strict=False)
            and sft.ATTEMPT.fullmatch(target.name) is not None
            and not target.exists() and not target.is_symlink(),
            "Controller evidence must be a fresh private R5 attempt")
    EVIDENCE_ROOT.mkdir(parents=True, exist_ok=True)
    target.mkdir(exist_ok=False)
    return target


def launch(mode: str, worker_args: list[str], evidence: Path, *,
           process_factory=subprocess.Popen,
           verify: Callable = verified_child,
           stop: Callable = stop_verified,
           competing_check: Callable[[], None] = check_no_competing_models,
           sample: Callable = sft.system_telemetry,
           clock: Callable[[], float] = time.monotonic,
           sleep: Callable[[float], None] = time.sleep) -> dict:
    sft.load_protocol(sft.SFT_PROTOCOL_SHA256)
    command = command_for(mode, worker_args)
    trainer_sha = sha(TRAINER)
    controller_sha = sha(Path(__file__))
    folder = checked_evidence(evidence)
    paths = {"samples": folder / "SAMPLES.jsonl",
             "stdout": folder / "STDOUT.log",
             "stderr": folder / "STDERR.log",
             "receipt": folder / "RECEIPT.json"}
    started = clock()
    began = utc()
    child = None
    verified_once = False
    startup_verified = False
    lock_seen = False
    signal_status = stop_reason = None
    status = "preflight_refused"
    exit_code = None
    count = 0
    with paths["samples"].open("xb"):
        pass
    try:
        require(sys.platform == "darwin", "Controller requires the Mac Mini")
        before = sft.preflight()
        require(not sft.MODEL_LOCK.exists(),
                "Another or stale R5 model owner exists")
        append(paths["samples"], {"schema": SAMPLE_SCHEMA, "index": count,
            "utc": utc(), "wall_seconds": 0.0, "phase": "preflight",
            **before["memory_telemetry_only"]})
        count += 1
        environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
                       "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        with paths["stdout"].open("xb") as stdout, \
             paths["stderr"].open("xb") as stderr:
            child = process_factory(command, cwd=ROOT, env=environment,
                                    stdout=stdout, stderr=stderr)
            status = "child_exited"
            for _ in range(20):
                if child.poll() is not None:
                    break
                if verify(child, command):
                    verified_once = True
                    startup_verified = True
                    break
                sleep(0.1)
            while child.poll() is None:
                elapsed = max(0.0, clock() - started)
                if verify(child, command):
                    verified_once = True
                lock_seen = lock_seen or owner_seen(child.pid, mode)
                telemetry = sample()
                append(paths["samples"], {"schema": SAMPLE_SCHEMA,
                    "index": count, "utc": utc(), "wall_seconds": elapsed,
                    "phase": "running" if telemetry.get("free_percent") is not None
                        else "telemetry_unavailable", **telemetry})
                count += 1
                try:
                    competing_check()
                except Exception as exc:
                    stop_reason = "competing_model:" + type(exc).__name__
                    signal_status = stop(child, command, verify=verify)
                    status = ("competing_model_stop" if signal_status in
                              {"terminated_verified_child", "killed_verified_child",
                               "already_exited"} else "identity_unverified_no_signal")
                    if signal_status not in {"identity_unverified_no_signal",
                                             "identity_unverified_after_term_no_kill"}:
                        break
                if elapsed >= WALL[mode]:
                    stop_reason = f"wall_limit_{WALL[mode]}_seconds"
                    signal_status = stop(child, command, verify=verify)
                    status = ("parent_wall_timeout" if signal_status in
                              {"terminated_verified_child", "killed_verified_child",
                               "already_exited"} else "identity_unverified_no_signal")
                    if signal_status not in {"identity_unverified_no_signal",
                                             "identity_unverified_after_term_no_kill"}:
                        break
                sleep(1.0)
            # An unverified live PID is never signalled or abandoned. If its
            # identity later becomes exact, the same bounded stop is retried.
            while child.poll() is None:
                if verify(child, command):
                    verified_once = True
                    signal_status = stop(child, command, verify=verify)
                    if child.poll() is not None:
                        break
                sleep(1.0)
            exit_code = child.wait(timeout=1)
    except Exception as exc:
        stop_reason = stop_reason or "controller_error:" + type(exc).__name__
        status = "preflight_refused" if child is None else "parent_error"
        if child is not None and child.poll() is None:
            signal_status = stop(child, command, verify=verify)
            if signal_status.startswith("identity_unverified"):
                status = "identity_unverified_no_signal"
        if child is not None:
            while child.poll() is None:
                sleep(1.0)
            exit_code = child.wait(timeout=1)
    if child is not None and status == "child_exited":
        if not startup_verified:
            status = "child_exited_without_startup_identity"
        elif exit_code == 0 and not lock_seen:
            status = "child_exited_without_owner_witness"
        elif sha(TRAINER) != trainer_sha or sha(Path(__file__)) != controller_sha:
            status = "source_drift_after_run"
    receipt = {"schema": SCHEMA, "status": status,
               "mode": mode, "memory_policy": "telemetry_only_no_numeric_threshold",
               "sft_protocol_sha256": sft.SFT_PROTOCOL_SHA256,
               "source_manifest_sha256": sft.SOURCE_MANIFEST_SHA256,
               "trainer_sha256": trainer_sha,
               "controller_sha256": controller_sha,
               "trainer_sha256_at_close": sha(TRAINER),
               "controller_sha256_at_close": sha(Path(__file__)),
               "command_sha256": hashlib.sha256(sft.canonical(command)).hexdigest(),
               "worker_argv": worker_args,
               "parent_pid": os.getpid(),
               "child_pid": child.pid if child is not None else None,
               "child_uid": os.getuid() if child is not None else None,
               "startup_identity_verified": startup_verified,
               "identity_verified_at_any_time": verified_once,
               "child_owner_witnessed": lock_seen,
               "exit_code": exit_code, "stop_reason": stop_reason,
               "signal_status": signal_status,
               "started_utc": began, "finished_utc": utc(),
               "wall_seconds": max(0.0, clock() - started),
               "sample_count": count,
               "samples_sha256": sha(paths["samples"]),
               "stdout_sha256": sha(paths["stdout"])
                    if paths["stdout"].exists() else None,
               "stderr_sha256": sha(paths["stderr"])
                    if paths["stderr"].exists() else None}
    qualify.write_once(paths["receipt"], receipt)
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", required=True, type=Path)
    parser.add_argument("--mode", choices=WALL, required=True)
    parser.add_argument("worker_args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    worker_args = args.worker_args[1:] if args.worker_args[:1] == ["--"] else args.worker_args
    try:
        receipt = launch(args.mode, worker_args, args.evidence_dir)
        print(json.dumps({"status": receipt["status"],
                          "child_exit_code": receipt["exit_code"],
                          "receipt": str(args.evidence_dir / "RECEIPT.json")}))
        return 0 if (receipt["status"] == "child_exited"
                     and receipt["exit_code"] == 0) else 2
    except Exception as exc:
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__}),
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
