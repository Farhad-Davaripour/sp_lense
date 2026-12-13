"""Supervise one isolated large-v1 stage on the qualified Research5 Mac mini."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from itertools import count
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import game_ops_compact_v1_train as v1
import game_ops_compact_v2_epoch67_controller as guard
import game_ops_compact_v2_epoch810_eval as prior
import qualify


FIT = HERE / "fit.py"
PROTOCOL = qualify.ROOT / "protocol/qwen4_game_large_v1.yaml"
OWNER = "research5.large-v1"
WALL = {"pilot": 5400, "verify-pilot": 5400, "train": 43200, "verify": 5400}
PROFILES = ("rich", "medium")


def stage_name(mode: str, profile: str, epoch: int | None) -> str:
    guard.require(mode in WALL and profile in PROFILES, "Unknown stage or profile")
    if mode in ("train", "verify"):
        guard.require(type(epoch) is int and 1 <= epoch <= 5,
                      "Training and verification require --epoch 1..5")
        return f"{profile}-{mode}-epoch{epoch:02d}"
    guard.require(epoch is None, "Pilot stages do not accept --epoch")
    return f"{profile}-{mode}"


def new_attempt(stage: str) -> tuple[Path, int]:
    path = qualify.STUDY_LOCAL / "game-large-v1" / "controllers" / stage
    guard.require(qualify.within_local(path, must_exist=False) == path,
                  "Controller evidence path redirected")
    path.mkdir(parents=True, exist_ok=True)
    for index in count(1):
        attempt = path / f"attempt_{index:04d}"
        try:
            attempt.mkdir(mode=0o700)
            return attempt, index
        except FileExistsError:
            continue


def owner_witness(pid: int, mode: str, protocol_sha: str) -> dict | None:
    lock = v1.MODEL_LOCK
    try:
        guard.require(stat.S_ISREG(lock.lstat().st_mode), "Invalid model owner file")
        raw = lock.read_bytes()
    except FileNotFoundError:
        return None
    if not raw:  # An exclusive claim can be visible before the worker flushes it.
        return None
    claim = json.loads(raw)
    guard.require(isinstance(claim, dict) and claim.get("schema") == v1.OWNER_SCHEMA
                  and type(claim.get("pid")) is int and claim["pid"] == pid
                  and type(claim.get("uid")) is int and claim["uid"] == os.getuid()
                  and claim.get("role") == "large_v1_" + mode
                  and claim.get("protocol_sha256") == protocol_sha,
                  "Unexpected Research5 model owner")
    return claim


def stop_child(child, command: list[str], receipt: dict) -> None:
    # Keep watching an unverified live child. Only the existing exact-child
    # helper may send a signal, with a fresh identity check before each one.
    while child.poll() is None:
        try:
            receipt["signal_status"] = guard.stop_verified(
                child, command, verify=guard.verified_child)
        except (OSError, subprocess.SubprocessError) as exc:
            receipt["signal_error"] = str(exc)
        if child.poll() is None:
            time.sleep(1)
    receipt["exit_code"] = child.wait()


def launch(mode: str, profile: str, epoch: int | None = None) -> dict:
    folder, attempt = new_attempt(stage_name(mode, profile, epoch))
    lease = folder / "LEASE.json"
    step = dict(mode=mode, profile=profile, epoch=epoch, attempt=attempt)
    receipt = dict(schema="research5.large-v1.controller.v1", **step,
                   status="preflight_refused", receipt=str(folder / "RECEIPT.json"),
                   started_utc=qualify.utc(), parent_pid=os.getpid(),
                   wall_limit_seconds=WALL[mode], exit_code=None,
                   memory_policy="telemetry_only_no_numeric_threshold",
                   startup_identity_verified=False, child_owner_witnessed=False)
    child = None
    sources = {"protocol": PROTOCOL, "trainer": FIT, "controller": Path(__file__)}
    started = time.monotonic()
    try:
        receipt["host"] = qualify.host_check()
        model = prior.frozen()[0]["model_dir"]
        model_dir = prior.private(Path(model), directory=True)
        guard.require(str(model_dir) == model, "Frozen model directory redirected")
        guard.check_no_competing_models()
        guard.require(not os.path.lexists(v1.MODEL_LOCK), "Existing Research5 model owner")
        for key, path in sources.items():
            receipt[key + "_sha256"] = qualify.sha256(qualify.regular_file(path))
        issued = datetime.now(timezone.utc)
        qualify.write_once(lease, dict(
            schema=qualify.LEASE_SCHEMA, owner=OWNER, model_dir=model, **step,
            protocol_sha256=receipt["protocol_sha256"], issued_utc=issued.isoformat(),
            expires_utc=(issued + timedelta(seconds=WALL[mode] + 1800)).isoformat()))
        receipt["lease_sha256"] = qualify.check_lease(lease, model_dir, OWNER)["lease_sha256"]
        command = [sys.executable, "-B", str(FIT), mode, "--profile", profile,
                   "--lease", str(lease)]
        if epoch is not None:
            command.extend(["--epoch", str(epoch)])
        receipt["command"] = command
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1")
        receipt["launched_utc"] = qualify.utc()
        started = time.monotonic()
        with (folder / "STDOUT.log").open("xb") as out, \
                (folder / "STDERR.log").open("xb") as err:
            child = subprocess.Popen(command, cwd=qualify.ROOT, env=env, stdout=out,
                                     stderr=err, start_new_session=True)
        receipt.update(child_pid=child.pid, child_uid=os.getuid(), status="failed")
        samples = folder / "SAMPLES.jsonl"
        while child.poll() is None:
            elapsed = time.monotonic() - started
            guard.require(elapsed < WALL[mode], "Stage exceeded wall limit")
            if not guard.verified_child(child, command):
                if child.poll() is not None:
                    break
                guard.require(not receipt["startup_identity_verified"] and elapsed < 2,
                              "Unverified child identity")
                time.sleep(0.1)
                continue
            receipt["startup_identity_verified"] = True
            claim = owner_witness(child.pid, mode, receipt["protocol_sha256"])
            if claim is not None:
                guard.require(receipt.setdefault("owner", claim) == claim,
                              "Model owner changed during stage")
                receipt["child_owner_witnessed"] = True
            guard.append(samples, dict(utc=qualify.utc(), wall_seconds=elapsed,
                                       owner_seen=claim is not None, **v1.system_telemetry()))
            guard.check_no_competing_models()
            time.sleep(1 if receipt["child_owner_witnessed"] else 0.1)
        receipt["exit_code"] = child.wait()
        guard.require(receipt["exit_code"] == 0, "Worker exited with an error")
        guard.require(time.monotonic() - started < WALL[mode], "Stage exceeded wall limit")
        guard.require(receipt["startup_identity_verified"], "Missing startup identity")
        guard.require(receipt["child_owner_witnessed"], "Missing model owner witness")
        guard.require(not os.path.lexists(v1.MODEL_LOCK), "Model owner still present")
        for key, path in {**sources, "lease": lease}.items():
            guard.require(qualify.sha256(qualify.regular_file(path)) == receipt[key + "_sha256"],
                          f"{key} changed during stage")
        receipt["status"] = "child_exited"
    except (Exception, KeyboardInterrupt) as exc:
        receipt.update(error_type=type(exc).__name__, error=str(exc))
        if child is not None:
            stop_child(child, command, receipt)
    receipt.update(finished_utc=qualify.utc(), wall_seconds=time.monotonic() - started)
    for name in ("SAMPLES.jsonl", "STDOUT.log", "STDERR.log"):
        path = folder / name
        if path.is_file():
            receipt[name.split(".")[0].lower() + "_sha256"] = qualify.sha256(path)
    qualify.write_once(folder / "RECEIPT.json", receipt)
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("mode", choices=WALL)
    parser.add_argument("--profile", required=True, choices=PROFILES)
    parser.add_argument("--epoch", type=int, choices=range(1, 6))
    args = parser.parse_args(argv)
    try:
        receipt = launch(args.mode, args.profile, args.epoch)
    except Exception as exc:
        print(json.dumps(dict(status="failed", error=str(exc))), file=sys.stderr)
        return 2
    print(json.dumps({key: receipt.get(key) for key in ("status", "exit_code", "error", "receipt")}))
    return 0 if receipt["status"] == "child_exited" and receipt["exit_code"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
