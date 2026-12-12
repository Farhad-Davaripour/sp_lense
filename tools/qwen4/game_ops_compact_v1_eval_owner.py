"""Exclusive model owner for the separate Research5 held-out Game cohort."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys

import game_ops_compact_v1_eval_protocol as profile
import game_memory_watchdog
import qualify


SCHEMA = "research5.qwen4-game-operations-model-owner.v2"
PATH = qualify.STUDY_LOCAL / "game_ops_v2/MODEL_OWNER.lock"
OLD_FACTORIAL_OWNER = qualify.STUDY_LOCAL / "game/factorial_model_owner.lock"


def _uid() -> int:
    uid = getattr(os, "getuid", lambda: None)()
    if type(uid) is not int or uid < 0:
        raise RuntimeError("Held-out model ownership requires a Unix UID")
    return uid


def _read() -> dict:
    if not PATH.is_file() or PATH.is_symlink():
        raise RuntimeError("Held-out model-owner lock is missing or unsafe")
    value = json.loads(PATH.read_bytes())
    if (set(value) != {"schema", "role", "protocol_sha256", "pid", "uid",
                      "nonce", "created_utc"}
            or value.get("schema") != SCHEMA
            or value.get("protocol_sha256") != profile.PROTOCOL_SHA256
            or value.get("role") != "evaluation"
            or type(value.get("pid")) is not int or value["pid"] <= 0
            or type(value.get("uid")) is not int or value["uid"] < 0
            or not isinstance(value.get("nonce"), str)
            or len(value["nonce"]) != 32):
        raise RuntimeError("Held-out model-owner identity differs")
    return value


def verify_child() -> dict:
    value = _read()
    if (Path(sys.argv[0]).name not in {"game_factorial_case.py",
                                         "game_factorial_isolation.py"}
            or "game_ops_compact_v1_worker" not in Path(sys.argv[0]).parts
            or value["pid"] != os.getppid()
            or value["uid"] != _uid()):
        raise RuntimeError("Held-out worker lacks its exact live parent owner")
    return {"parent_pid": value["pid"],
            "owner_nonce_sha256_prefix": value["nonce"][:8]}


def check_competing_model_workloads() -> None:
    """Read locks and the current same-user model process list; no memory cap."""
    if OLD_FACTORIAL_OWNER.exists():
        raise RuntimeError("Another Research5 model owner lock exists")
    game_memory_watchdog.check_r5_model_workloads()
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
        if uid != _uid() or pid == os.getpid():
            continue
        command = parts[2]
        executable = command.split(None, 1)[0].casefold()
        if "python" not in Path(executable).name:
            continue
        # This profile's own controller is allowed while it is doing a
        # pre-case idle check. A second worker or controller is not.
        if ("game_ops_compact_v1_worker" in command or
                "game_ops_v2_worker" in command or
                "game_ops_v2_train.py" in command or
                "game_ops_compact_v1_train.py" in command or
                "game_ops_compact_v1_controller.py" in command or
                "game_ops_v2_eval_cohort.py" in command or
                "game_ops_v2_eval_isolation.py" in command or
                "game_ops_compact_v1_eval_cohort.py" in command or
                "game_ops_compact_v1_eval_isolation.py" in command):
            raise RuntimeError("Concurrent Research5 held-out model process")


def _live_children(parent_pid: int) -> list[int]:
    if sys.platform != "darwin":
        return []
    result = subprocess.run(["ps", "-axo", "uid=,pid=,ppid=,command="],
                            text=True, capture_output=True, timeout=10,
                            check=True)
    found = []
    for line in result.stdout.splitlines():
        fields = line.strip().split(None, 3)
        if len(fields) != 4:
            continue
        try:
            uid, pid, ppid = map(int, fields[:3])
        except ValueError:
            continue
        if uid == _uid() and ppid == parent_pid and "python" in fields[3].casefold():
            found.append(pid)
    return found


@contextmanager
def claim():
    profile.load()
    private = qualify.STUDY_LOCAL.resolve(strict=True)
    if (not PATH.resolve(strict=False).is_relative_to(private)
            or PATH.is_symlink() or PATH.exists()
            or OLD_FACTORIAL_OWNER.exists()):
        raise RuntimeError("Held-out model owner path or competing lock is unsafe")
    qualify.check_foreign_workloads()
    check_competing_model_workloads()
    PATH.parent.mkdir(parents=True, exist_ok=True)
    value = {"schema": SCHEMA,
             "protocol_sha256": profile.PROTOCOL_SHA256, "role": "evaluation",
             "pid": os.getpid(), "uid": _uid(),
             "nonce": secrets.token_hex(16),
             "created_utc": datetime.now(timezone.utc).isoformat()}
    raw = (json.dumps(value, sort_keys=True, separators=(",", ":"),
                      allow_nan=False) + "\n").encode()
    with PATH.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        if PATH.read_bytes() != raw or _read() != value:
            raise RuntimeError("Held-out model-owner lock changed after claim")
        yield value
    finally:
        if _live_children(value["pid"]):
            raise RuntimeError("Live held-out model child; owner lock retained")
        if (PATH.is_file() and not PATH.is_symlink()
                and PATH.read_bytes() == raw and _read() == value
                and os.getpid() == value["pid"]):
            PATH.unlink()
        else:
            raise RuntimeError("Held-out owner lock changed; manual review required")
