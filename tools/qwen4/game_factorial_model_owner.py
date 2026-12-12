"""Exclusive R5-only model owner for the new factorial isolation/cohort.

The lock is atomic, private and never removed as stale automatically. Only the
matching live controller PID and nonce release their own lock. A model child
must see its exact parent as the current owner before loading Qwen4.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys

import game_factorial_protocol as factorial
import qualify


SCHEMA = "research5.qwen4-factorial-model-owner.v1"
PATH = qualify.STUDY_LOCAL / "game/factorial_model_owner.lock"
ROLES = frozenset({"factorial_isolation", "factorial_cohort"})


def _uid() -> int:
    value = getattr(os, "getuid", lambda: None)()
    if type(value) is not int or value < 0:
        raise RuntimeError("Factorial model ownership requires a Unix UID")
    return value


def _read() -> dict:
    if not PATH.is_file() or PATH.is_symlink():
        raise RuntimeError("Factorial model owner lock is missing or unsafe")
    value = json.loads(PATH.read_bytes())
    if (value.get("schema") != SCHEMA
            or value.get("profile_id") != factorial.PROFILE_ID
            or value.get("protocol_sha256") != factorial.PROTOCOL_SHA256
            or value.get("role") not in ROLES
            or type(value.get("pid")) is not int or value["pid"] <= 0
            or type(value.get("uid")) is not int or value["uid"] < 0
            or not isinstance(value.get("nonce"), str)
            or len(value["nonce"]) != 32):
        raise RuntimeError("Factorial model owner lock identity differs")
    return value


def verify_for_child() -> dict:
    """Called in the one exact new-profile child before every model access."""
    value = _read()
    expected_role = ("factorial_isolation" if Path(sys.argv[0]).name ==
                     "game_factorial_isolation.py" else "factorial_cohort" if
                     Path(sys.argv[0]).name == "game_factorial_case.py" else None)
    if (expected_role is None or value["role"] != expected_role
            or value["pid"] != os.getppid() or value["uid"] != _uid()):
        raise RuntimeError("Factorial model child lacks its exact parent owner")
    return {"role": expected_role, "parent_pid": value["pid"],
            "owner_nonce_sha256_prefix": value["nonce"][:8]}


def live_owned_model_children(parent_pid: int) -> list[int]:
    """Fail closed if this controller still has a Python model child."""
    if sys.platform != "darwin":
        return []  # Unit-test host; real ownership is Mac-only.
    result = subprocess.run(["ps", "-axo", "uid=,pid=,ppid=,command="],
                            text=True, capture_output=True, timeout=10,
                            check=True)
    found = []
    for line in result.stdout.splitlines():
        parts = line.strip().split(None, 3)
        if len(parts) != 4:
            continue
        try:
            uid, pid, ppid = map(int, parts[:3])
        except ValueError:
            continue
        if (uid == _uid() and ppid == parent_pid and pid != os.getpid()
                and "python" in parts[3].casefold()):
            found.append(pid)
    return found


@contextmanager
def claim(role: str):
    """Fail if owned; release only this process's unchanged lock in finally."""
    if role not in ROLES:
        raise ValueError("Unknown factorial model owner role")
    factorial.load()
    private = qualify.STUDY_LOCAL.resolve(strict=True)
    target = PATH.resolve(strict=False)
    if not target.is_relative_to(private) or PATH.is_symlink():
        raise RuntimeError("Factorial owner lock escapes private R5 storage")
    PATH.parent.mkdir(parents=True, exist_ok=True)
    value = {"schema": SCHEMA, "profile_id": factorial.PROFILE_ID,
             "protocol_sha256": factorial.PROTOCOL_SHA256,
             "role": role, "pid": os.getpid(), "uid": _uid(),
             "nonce": secrets.token_hex(16),
             "created_utc": datetime.now(timezone.utc).isoformat()}
    raw = (json.dumps(value, sort_keys=True, separators=(",", ":"),
                      allow_nan=False) + "\n").encode()
    try:
        with PATH.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError as exc:
        raise RuntimeError("Another or stale R5 factorial model owner exists") from exc
    try:
        if PATH.read_bytes() != raw or _read() != value:
            raise RuntimeError("Factorial owner lock changed after claim")
        yield value
    finally:
        # Never remove a changed, foreign, or possibly reused ownership file.
        if live_owned_model_children(value["pid"]):
            raise RuntimeError("Live factorial model child; owner lock retained for manual review")
        if (PATH.is_file() and not PATH.is_symlink()
                and PATH.read_bytes() == raw and _read() == value
                and os.getpid() == value["pid"]):
            PATH.unlink()
        else:
            raise RuntimeError("Factorial owner lock changed; manual review required")
