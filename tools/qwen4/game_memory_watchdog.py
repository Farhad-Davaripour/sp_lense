"""Mac Mini parent guard for exactly one Research5 Qwen4 Game case child.

Only this parent's verified ``game_case.py`` child may be signalled. Every
sample and stop decision is retained under ignored Research5 ``.local``.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shlex
import subprocess
import sys
import time
from typing import Callable

import yaml

import qualify


ROOT = qualify.ROOT
PRIVATE_ROOT = ROOT / ".local/qwen4-35b-a3b"
POLICY_PATH = ROOT / "protocol/qwen4_game_memory_guard_v1.yaml"
SAMPLE_SCHEMA = "research5.qwen4-game-parent-memory-sample.v1"
RECEIPT_SCHEMA = "research5.qwen4-game-parent-memory-watchdog.v1"
PRECHECK_FREE = 80
HARD_FREE = 25
HARD_SWAP_GROWTH_MB = 512.0
SOFT_FREE = 27
SOFT_SECONDS = 10.0
SAMPLE_INTERVAL = 1.0
CASE_WALL_SECONDS = 5400
ISOLATION_WALL_SECONDS = 900
ISOLATION_ROLES = frozenset(("base_first", "adapter", "base_second"))
HPO_MARKERS = (
    str(ROOT / "tools/qwen4/train.py"),
    str(ROOT / "tools/qwen4/qualify.py"),
    str(ROOT / "tools/qwen4/game_isolation.py"),
    str(ROOT / "tools/qwen4/game_factorial_isolation.py"),
    str(ROOT / "tools/qwen4/game_case.py"),
    str(ROOT / "tools/qwen4/game_factorial_case.py"),
    "/tools/qwen4/train.py", "/tools/qwen4/qualify.py",
    "/tools/qwen4/game_isolation.py", "/tools/qwen4/game_factorial_isolation.py",
    "/tools/qwen4/game_case.py",
    "/tools/qwen4/game_factorial_case.py",
    "tools.qwen4.train", "tools.qwen4.qualify",
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def policy_path(profile: str = "neutral") -> Path:
    if profile == "neutral":
        return POLICY_PATH
    raise ValueError("No numeric memory policy exists for the factorial Game")


def policy(profile: str = "neutral") -> dict:
    path = policy_path(profile)
    value = yaml.safe_load(path.read_bytes())
    if (value.get("schema") != "research5.qwen4-game-parent-memory-guard.v1"
            or value.get("status") != "frozen_before_Game_calls"
            or value.get("preflight", {}).get("minimum_system_free_percent") != PRECHECK_FREE
            or value.get("sampling", {}).get("interval_seconds") != SAMPLE_INTERVAL
            or value.get("limits", {}).get("hard_free_percent_below") != HARD_FREE
            or value["limits"].get("hard_swap_growth_mb_at_least") != HARD_SWAP_GROWTH_MB
            or value["limits"].get("soft_free_percent_below") != SOFT_FREE
            or value["limits"].get("soft_duration_seconds") != SOFT_SECONDS
            or value["limits"].get("case_wall_seconds") != CASE_WALL_SECONDS
            or value["limits"].get("isolation_wall_seconds") != ISOLATION_WALL_SECONDS):
        raise ValueError("Research5 Game memory policy differs from reviewed limits")
    return value


def _command(*args: str) -> str:
    return subprocess.check_output(args, text=True, timeout=8).strip()


def system_sample() -> dict:
    free_text = _command("memory_pressure", "-Q")
    swap_text = _command("sysctl", "-n", "vm.swapusage")
    free = re.search(r"System-wide (?:memory )?free percentage:\s*(\d+)%", free_text)
    swap = re.search(r"used\s*=\s*([0-9.]+)M", swap_text)
    if not free or not swap:
        raise RuntimeError("Cannot parse Mac free memory or swap usage")
    percent, used = int(free.group(1)), float(swap.group(1))
    if not 0 <= percent <= 100 or used < 0 or not used < float("inf"):
        raise RuntimeError("Invalid Mac free memory or swap reading")
    return validated_sample({"free_percent": percent, "swap_used_mb": used})


def validated_sample(value: dict) -> dict:
    if (not isinstance(value, dict)
            or type(value.get("free_percent")) is not int
            or not 0 <= value["free_percent"] <= 100
            or type(value.get("swap_used_mb")) not in (int, float)
            or not math.isfinite(value["swap_used_mb"])
            or value["swap_used_mb"] < 0):
        raise ValueError("Invalid Mac free memory or swap sample")
    return {"free_percent": value["free_percent"],
            "swap_used_mb": float(value["swap_used_mb"])}


def check_r5_model_workloads() -> None:
    result = subprocess.run(["ps", "-axo", "uid=,pid=,command="],
                            text=True, capture_output=True, timeout=10,
                            check=True)
    for line in result.stdout.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) != 3:
            continue
        try:
            uid, pid = int(parts[0]), int(parts[1])
        except ValueError:
            continue
        if uid == os.getuid() and pid != os.getpid() and any(
                marker in parts[2] for marker in HPO_MARKERS):
            raise RuntimeError("Concurrent Research5 HPO or model diagnostic process")


def mac_preflight(*, minimum_free: int = PRECHECK_FREE) -> dict:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise RuntimeError("Qwen4 Game memory guard requires Apple silicon Mac Mini")
    host = qualify.host_check()
    qualify.check_foreign_workloads()
    check_r5_model_workloads()
    before = system_sample()
    if before["free_percent"] < minimum_free:
        raise RuntimeError(f"Mac free memory is below the {minimum_free}% Game launch threshold")
    return {**before, "host": host}


def mac_preflight_factorial() -> dict:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise RuntimeError("Factorial Game requires Apple silicon Mac Mini")
    host = qualify.host_check()
    qualify.check_foreign_workloads()
    check_r5_model_workloads()
    try:
        telemetry = system_sample()
    except Exception as exc:
        telemetry = {"free_percent": None, "swap_used_mb": None,
                     "telemetry_error_type": type(exc).__name__}
    return {**telemetry, "host": host}


@dataclass
class MemoryPolicyState:
    baseline_swap_mb: float
    soft_started_at: float | None = None

    def decision(self, *, free_percent: int, swap_used_mb: float,
                 now: float) -> str | None:
        if type(free_percent) is not int or not 0 <= free_percent <= 100:
            raise ValueError("Invalid free percentage")
        if not isinstance(swap_used_mb, (int, float)) or not 0 <= swap_used_mb < float("inf"):
            raise ValueError("Invalid swap measurement")
        if free_percent < HARD_FREE:
            return "hard_free_below_25_percent"
        if swap_used_mb - self.baseline_swap_mb >= HARD_SWAP_GROWTH_MB:
            return "hard_swap_growth_at_least_512_mb"
        if free_percent < SOFT_FREE:
            if self.soft_started_at is None:
                self.soft_started_at = now
            if now - self.soft_started_at >= SOFT_SECONDS:
                return "soft_free_below_27_percent_for_10_seconds"
        else:
            self.soft_started_at = None
        return None


def ps_identity_line(pid: int) -> str:
    result = subprocess.run(["ps", "-ww", "-o", "uid=,ppid=,command=",
                             "-p", str(pid)], text=True, capture_output=True,
                            timeout=5, check=False)
    return result.stdout.strip() if result.returncode == 0 else ""


def verified_r5_child(child, *, script: Path, binding: Path,
                      isolation_role: str | None = None,
                      isolation_output: Path | None = None,
                      attempt_id: str | None = None,
                      ps_line: Callable[[int], str] = ps_identity_line,
                      uid: Callable[[], int] | None = None,
                      parent_pid: Callable[[], int] = os.getpid) -> bool:
    """Require live direct child PID, UID, PPID and exact worker argv."""
    if child.poll() is not None or type(child.pid) is not int or child.pid <= 0:
        return False
    fields = ps_line(child.pid).split(None, 2)
    if len(fields) != 3:
        return False
    try:
        process_uid, process_parent = int(fields[0]), int(fields[1])
        argv = shlex.split(fields[2])
    except (ValueError, IndexError):
        return False
    uid = uid or os.getuid
    if isolation_role is None:
        if script.name not in {"game_case.py", "game_factorial_case.py"} or \
                isolation_output is not None or attempt_id is not None:
            return False
        expected = [sys.executable, "-B", str(script.resolve(strict=True)),
                    "--binding", str(binding.resolve(strict=True))]
        path_positions = {0, 2, 4}
        output_position = None
    else:
        if (script.name not in {"game_isolation.py", "game_factorial_isolation.py"}
                or isolation_role not in ISOLATION_ROLES
                or isolation_output is None
                or not isinstance(attempt_id, str)
                or not re.fullmatch(r"attempt_[0-9]{4}", attempt_id)):
            return False
        expected = [sys.executable, "-B", str(script.resolve(strict=True)),
                    "--child", isolation_role,
                    "--binding", str(binding.resolve(strict=True)),
                    "--output", str(isolation_output.resolve(strict=False)),
                    "--attempt-id", attempt_id]
        path_positions = {0, 2, 6, 8}
        output_position = 8
    if process_uid != uid() or process_parent != parent_pid() or len(argv) != len(expected):
        return False
    try:
        return (all((Path(actual).resolve(strict=(index != output_position)) ==
                     Path(planned).resolve(strict=(index != output_position)))
                    if index in path_positions else actual == planned
                    for index, (actual, planned) in enumerate(zip(argv, expected)))
                and child.poll() is None)
    except OSError:
        return False


def stop_verified_child(child, *, script: Path, binding: Path,
                        isolation_role: str | None = None,
                        isolation_output: Path | None = None,
                        attempt_id: str | None = None,
                        verify: Callable = verified_r5_child) -> str:
    """Never signal an unverified or possibly reused PID."""
    if child.poll() is not None:
        return "already_exited"
    identity = {"script": script, "binding": binding,
                "isolation_role": isolation_role,
                "isolation_output": isolation_output,
                "attempt_id": attempt_id}
    if not verify(child, **identity):
        return "identity_unverified_no_signal"
    try:
        child.terminate()
    except ProcessLookupError:
        return "already_exited"
    try:
        child.wait(timeout=8)
        return "terminated_verified_child"
    except subprocess.TimeoutExpired:
        if not verify(child, **identity):
            return "identity_unverified_after_terminate_no_kill"
        child.kill()
        child.wait(timeout=5)
        return "killed_verified_child"


def _append(path: Path, value: dict) -> None:
    with path.open("ab") as stream:
        stream.write((json.dumps(value, sort_keys=True, separators=(",", ":"),
                                 ensure_ascii=False, allow_nan=False) + "\n").encode())
        stream.flush()
        os.fsync(stream.fileno())


def launch_guarded_case(binding: Path, *, seconds: int, script: Path,
                        memory_dir: Path,
                        policy_profile: str = "neutral",
                        isolation_role: str | None = None,
                        isolation_output: Path | None = None,
                        attempt_id: str | None = None,
                        preflight: Callable[[], dict] | None = None,
                        sample: Callable[[], dict] = system_sample,
                        process_factory: Callable = subprocess.Popen,
                        clock: Callable[[], float] = time.monotonic,
                        sleep: Callable[[float], None] = time.sleep,
                        stop_child: Callable = stop_verified_child,
                        verify_child: Callable = verified_r5_child,
                        private_root: Path = PRIVATE_ROOT) -> dict:
    """Keep sampling until one exact child exits or the reviewed guard stops it."""
    if policy_profile == "neutral":
        policy()
        minimum_required = PRECHECK_FREE
    elif policy_profile == "factorial":
        minimum_required = None
    else:
        raise ValueError("Unknown Game worker profile")
    if preflight is None:
        preflight = (mac_preflight if policy_profile == "neutral"
                     else mac_preflight_factorial)
    if isolation_role is None:
        if (type(seconds) is not int or seconds != CASE_WALL_SECONDS
                or script.name != ("game_case.py" if policy_profile == "neutral"
                                   else "game_factorial_case.py")
                or isolation_output is not None or attempt_id is not None):
            raise ValueError("Game case worker differs from frozen 5400-second command")
    else:
        if (type(seconds) is not int or seconds != ISOLATION_WALL_SECONDS
                or script.name != ("game_isolation.py" if policy_profile == "neutral"
                                   else "game_factorial_isolation.py")
                or isolation_role not in ISOLATION_ROLES
                or isolation_output is None
                or not isinstance(attempt_id, str)
                or not re.fullmatch(r"attempt_[0-9]{4}", attempt_id)):
            raise ValueError("Isolation worker differs from frozen 900-second command")
    script = script.resolve(strict=True)
    binding = binding.resolve(strict=True)
    if isolation_output is not None:
        isolation_output = isolation_output.resolve(strict=False)
    private = private_root.resolve(strict=True)
    if not binding.is_relative_to(private):
        raise ValueError("Game worker binding escapes ignored Research5 local root")
    if isolation_role is not None and (
            isolation_output.exists() or isolation_output.is_symlink()
            or not isolation_output.parent.is_relative_to(private)
            or isolation_output.parent.name != attempt_id
            or isolation_output.name != isolation_role + ".json"
            or memory_dir.resolve(strict=False) !=
               (isolation_output.parent / "_watchdog").resolve(strict=False)):
        raise ValueError("Isolation output or watchdog location differs")
    target = memory_dir.resolve(strict=False)
    if not target.is_relative_to(private) or memory_dir.is_symlink():
        raise ValueError("Game watchdog evidence must remain in ignored Research5 local")
    memory_dir.mkdir(parents=True, exist_ok=True)
    name = (f"isolation_{isolation_role}_{binding.stem}"
            if isolation_role is not None else binding.stem)
    paths = {key: memory_dir / f"{name}.{suffix}" for key, suffix in (
        ("samples", "samples.jsonl"), ("receipt", "watchdog.json"),
        ("stdout", "stdout.log"), ("stderr", "stderr.log"))}
    if any(path.exists() or path.is_symlink() for path in paths.values()):
        raise FileExistsError("Game case already has watchdog evidence")
    with paths["samples"].open("xb"):
        pass
    before = None
    child = None
    startup_verified = None
    started = clock()
    started_utc = utc()
    stop_reason = signal_status = None
    status = "preflight_refused"
    code = None
    minimum_free = 100
    maximum_swap_growth = 0.0
    count = 0
    try:
        prechecked = preflight()
        if not isinstance(prechecked, dict):
            raise RuntimeError("Game host and workload preflight is missing")
        if policy_profile == "neutral":
            before = {**prechecked, **validated_sample(prechecked)}
            if before["free_percent"] < minimum_required:
                raise RuntimeError(f"Game preflight lacks {minimum_required}% free or swap reading")
            baseline = before["swap_used_mb"]
            state = MemoryPolicyState(baseline)
            minimum_free = before["free_percent"]
        else:
            before = dict(prechecked)
            try:
                measured = validated_sample(prechecked)
            except ValueError:
                measured = {"free_percent": None, "swap_used_mb": None}
            baseline = measured["swap_used_mb"]
            minimum_free = measured["free_percent"]
            state = None
        _append(paths["samples"], {"schema": SAMPLE_SCHEMA, "index": count,
               "utc": utc(), "wall_seconds": 0.0, "free_percent": minimum_free,
               "swap_used_mb": baseline, "swap_growth_mb": 0.0 if baseline is not None else None,
               "phase": "preflight",
               "telemetry_error_type": before.get("telemetry_error_type")})
        count += 1
        command = [sys.executable, "-B", str(script)]
        if isolation_role is not None:
            command.extend(("--child", isolation_role))
        command.extend(("--binding", str(binding)))
        if isolation_role is not None:
            command.extend(("--output", str(isolation_output),
                            "--attempt-id", attempt_id))
        environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
                       "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        with paths["stdout"].open("xb") as stdout, paths["stderr"].open("xb") as stderr:
            child = process_factory(command, cwd=ROOT, env=environment,
                                    stdout=stdout, stderr=stderr)
            status = "child_exited"
            if policy_profile == "factorial":
                startup_verified = False
                for _ in range(10):
                    if child.poll() is not None:
                        break
                    if verify_child(child, script=script, binding=binding,
                            isolation_role=isolation_role,
                            isolation_output=isolation_output,
                            attempt_id=attempt_id):
                        startup_verified = True
                        break
                    sleep(0.1)
                if not startup_verified:
                    stop_reason = "factorial_child_startup_identity_unverified"
                    status = ("child_exited_unverified" if child.poll() is not None
                              else "parent_identity_unverified")
            while child.poll() is None and status == "child_exited":
                now = clock()
                if now - started >= seconds:
                    stop_reason = f"case_wall_limit_{seconds}_seconds"
                    status = "parent_wall_timeout"
                else:
                    try:
                        current = validated_sample(sample())
                        free = current["free_percent"]
                        swap_used = current["swap_used_mb"]
                        minimum_free = (free if minimum_free is None else
                                        min(minimum_free, free))
                        growth = (swap_used - baseline if baseline is not None
                                  else None)
                        if growth is not None:
                            maximum_swap_growth = max(maximum_swap_growth, growth)
                        _append(paths["samples"], {"schema": SAMPLE_SCHEMA,
                               "index": count, "utc": utc(),
                               "wall_seconds": max(0.0, now - started),
                               "free_percent": free, "swap_used_mb": swap_used,
                               "swap_growth_mb": growth,
                               "phase": "running"})
                        count += 1
                        if policy_profile == "neutral":
                            stop_reason = state.decision(free_percent=free,
                                                         swap_used_mb=swap_used,
                                                         now=now)
                            if stop_reason:
                                status = "parent_memory_stop"
                    except Exception as exc:
                        if policy_profile == "neutral":
                            stop_reason = "memory_sample_error:" + type(exc).__name__
                            status = "parent_watchdog_error"
                        else:
                            _append(paths["samples"], {"schema": SAMPLE_SCHEMA,
                                "index": count, "utc": utc(),
                                "wall_seconds": max(0.0, now - started),
                                "free_percent": None, "swap_used_mb": None,
                                "swap_growth_mb": None, "phase": "telemetry_unavailable",
                                "telemetry_error_type": type(exc).__name__})
                            count += 1
                if stop_reason:
                    signal_status = stop_child(child, script=script, binding=binding,
                        isolation_role=isolation_role,
                        isolation_output=isolation_output, attempt_id=attempt_id)
                    if signal_status.startswith("identity_unverified"):
                        status = "parent_identity_unverified"
                    break
                sleep(SAMPLE_INTERVAL)
            if child.poll() is not None:
                code = child.wait(timeout=1)
            elif status == "child_exited":
                # A process that vanished between poll calls is still closed.
                code = child.wait(timeout=1)
        if status == "child_exited" and code is None:
            status, stop_reason = "parent_watchdog_error", "missing_child_exit_code"
    except Exception as exc:
        stop_reason = stop_reason or "preflight_or_watchdog_error:" + type(exc).__name__
        status = "preflight_refused" if child is None else "parent_watchdog_error"
        if child is not None and child.poll() is None:
            signal_status = stop_child(child, script=script, binding=binding,
                isolation_role=isolation_role,
                isolation_output=isolation_output, attempt_id=attempt_id)
            if signal_status.startswith("identity_unverified"):
                status = "parent_identity_unverified"
    # Never return or release the factorial controller's owner lock while its
    # direct child is live. A PID that cannot be verified is never signalled;
    # this loop waits for its exit or for a later exact identity match.
    if policy_profile == "factorial" and child is not None and child.poll() is None:
        status = "parent_identity_unverified"
        stop_reason = stop_reason or "factorial_live_child_identity_unverified"
        while child.poll() is None:
            try:
                if verify_child(child, script=script, binding=binding,
                        isolation_role=isolation_role,
                        isolation_output=isolation_output,
                        attempt_id=attempt_id):
                    signal_status = stop_child(child, script=script,
                        binding=binding, isolation_role=isolation_role,
                        isolation_output=isolation_output, attempt_id=attempt_id)
            except BaseException:
                # Preserve the owner while the child is still alive.
                pass
            if child.poll() is None:
                try:
                    sleep(1.0)
                except BaseException:
                    pass
        code = child.wait(timeout=1)
    receipt = {"schema": RECEIPT_SCHEMA, "status": status,
               "stop_reason": stop_reason, "signal_status": signal_status,
               "worker_script": str(script), "binding_path": str(binding),
               "worker_kind": ("isolation_probe" if isolation_role else
                               "factorial_game_case" if script.name ==
                                   "game_factorial_case.py" else "game_case"),
               "isolation_role": isolation_role, "isolation_output":
                   str(isolation_output) if isolation_output else None,
               "isolation_attempt_id": attempt_id,
               "child_pid": child.pid if child is not None else None,
               "startup_identity_verified": startup_verified,
               "child_exit_code": code,
               "policy_profile": policy_profile,
               "memory_policy": "neutral_reviewed_limits" if policy_profile ==
                   "neutral" else "none_telemetry_only",
               "policy_sha256": sha(POLICY_PATH) if policy_profile ==
                   "neutral" else None,
               "source_sha256": sha(Path(__file__)),
               "started_utc": started_utc, "finished_utc": utc(),
               "wall_seconds": max(0.0, clock() - started),
               "baseline_free_percent": before.get("free_percent") if before else None,
               "baseline_swap_mb": before.get("swap_used_mb") if before else None,
               "minimum_free_percent": minimum_free if before else None,
               "maximum_swap_growth_mb": maximum_swap_growth,
               "sample_count": count,
               "samples_sha256": sha(paths["samples"]),
               "stdout_sha256": sha(paths["stdout"]) if paths["stdout"].exists() else None,
               "stderr_sha256": sha(paths["stderr"]) if paths["stderr"].exists() else None}
    with paths["receipt"].open("xb") as destination:
        destination.write((json.dumps(receipt, sort_keys=True, separators=(",", ":"),
                                      ensure_ascii=False, allow_nan=False) + "\n").encode())
    return {"status": status, "exit_code": code,
            "wall_seconds": receipt["wall_seconds"],
            "watchdog_stop_reason": stop_reason,
            "watchdog_signal_status": signal_status,
            "memory_sample_count": count,
            "watchdog_receipt_sha256": sha(paths["receipt"]),
            "watchdog_receipt_path": str(paths["receipt"])}


def launch_guarded_isolation(binding: Path, *, role: str, output: Path,
                             attempt_id: str, script: Path,
                             memory_dir: Path,
                             policy_profile: str = "neutral") -> dict:
    """Use the same parent guard for one of three fresh isolation PIDs."""
    return launch_guarded_case(binding, seconds=ISOLATION_WALL_SECONDS,
        script=script, memory_dir=memory_dir, isolation_role=role,
        isolation_output=output, attempt_id=attempt_id,
        policy_profile=policy_profile)
