"""Synchronous Research5 schedule. Only 'tick' can start a worker.

The optional LaunchAgent wakes every minute. Each enabled unattended tick
starts a new dispatch immediately after collection, releasing the scheduler
lock and checking admission again between dispatches. Only a local
ENABLED.json matching 'opt-in' authorizes unattended work.
After a verified update the same lock covers a fresh matched comparison.
An outstanding comparison takes priority over the next collection window.
No commands install a LaunchAgent or delete model locks. 'tick' has no clock
override. 'status', 'dry-run', 'opt-in' and 'plist' are read-only.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import plistlib
import re
import subprocess
import sys
import tempfile
import time
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import common
from common import cfg_for_day, process_check
import qualify

ROOT = HERE.parents[2]
WORKER = HERE / "worker.py"
COMPARATOR = HERE.parent / "promotion/compare.py"
LOCAL = ROOT / ".local/qwen4-35b-a3b"
STATE = LOCAL / "rollouts/v1/schedule"
MODEL_LOCK = LOCAL / "game_ops_v2/MODEL_OWNER.lock"
LEGACY_LOCKS = (LOCAL / "game/factorial_model_owner.lock", LOCAL / "game/game_ops_v2_eval_owner.lock")
ZONE = "America/Edmonton"
DAY_START, NIGHT_START = 7, 22
# The games run concurrently on one owner. Add 30 min for model load, the
# last generation and replay to their common 90 min simulation allowance.
GROUP_SECONDS = 5400 + 1800
CLOSING_BUFFER = 5 * 60
NIGHT_SECONDS = 7 * 3600
VERIFY_SECONDS = 20 * 60
COMPARE_SECONDS = 5 * 3600 + 15 * 60  # First comparison adds an unadapted reference.
# Earlier candidates belong to a separate prompt and adapter lineage.
FIRST_PROMOTION_DAY = common.CUTOVER
TERM_GRACE = 60
INTERVAL = 60
ALLOWED = {
    "collect": {"collected", "skipped", "no_eligible"},
    "train": {"trained", "skipped", "no_eligible"},
    "verify": {"verified"},
    "compare": {"promoted", "retained", "inconclusive"},
}


def edmonton():
    # Alberta adopted UTC-6 year-round from November 2026. An older IANA
    # database may still schedule a fall change. Never shift a live tick.
    return timezone(timedelta(hours=-6), "ABT")


def zone_at(timestamp):
    if timestamp >= datetime(2026,11,1,6,tzinfo=timezone.utc).timestamp():
        return edmonton()
    try:
        return ZoneInfo(ZONE)
    except ZoneInfoNotFoundError as exc:
        raise ValueError("Historical preview requires the Edmonton time zone database") from exc


def window(timestamp):
    local = datetime.fromtimestamp(timestamp, zone_at(timestamp))
    start = local.replace(hour=DAY_START, minute=0, second=0, microsecond=0)
    if local < start:
        start -= timedelta(days=1)
    night = start.replace(hour=NIGHT_START)
    tomorrow = start + timedelta(days=1)
    return start.date().isoformat(), local < night, (night if local < night else tomorrow).timestamp()


def deadline_limit(daytime, end):
    """A collection admitted before closing may finish in the night window."""
    return end + GROUP_SECONDS if daytime else end


def can_start(action, now, end):
    if action == "collect":
        # The final 2 h dispatch can finish before midnight, leaving a full
        # 7 h for the update and fresh verification, with 5 min of slack.
        return now < end - CLOSING_BUFFER
    return end - now >= (NIGHT_SECONDS if action == "train" else VERIFY_SECONDS)


def policy(day):
    cfg = cfg_for_day(day)
    pin = {k: cfg[k] for k in ("policy_id", "protocol_sha256", "max_groups")}
    if (type(pin["max_groups"]) is not int or not 1 <= pin["max_groups"] <= 999
            or not all(isinstance(pin[k], str) and pin[k] for k in ("protocol_sha256", "policy_id"))):
        raise ValueError("Invalid daily policy")
    return {"day": day, **pin}


def safe(path):
    if path.resolve(strict=False) != path or "onedrive" in (p.lower() for p in path.parts):
        raise ValueError(f"Refusing redirected storage at {path.name}")
    return path


def approval(pin):
    """Bind opt-in to executable and protocol. Approved adapter swaps survive rollover."""
    return dict(unattended=True, policy_id=common.runtime_id(),
                protocol_sha256=pin["protocol_sha256"], max_groups=pin["max_groups"])


def enabled(pin):
    try:
        path = safe(STATE / "ENABLED.json")
        return path.is_file() and json.loads(path.read_bytes()) == approval(pin)
    except (OSError, ValueError):
        return False


def lock_reason():
    if os.path.lexists(MODEL_LOCK):
        return "model_owner"
    if any(os.path.lexists(p) for p in LEGACY_LOCKS):
        return "legacy_owner"
    if any(os.path.lexists(p) for p in qualify.FOREIGN_LOCKS):
        return "foreign_owner"
    return None


def competing_workload():
    """Defer this tick before reserving a slot. The worker checks again."""
    import game_memory_watchdog
    try:
        process_check(qualify.check_foreign_workloads)
        process_check(game_memory_watchdog.check_r5_model_workloads)
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
        return "process_list_unavailable"
    except (qualify.GateError, RuntimeError):
        return "competing_workload"
    return None


def save(path, data):
    """Publish a complete, fsynced record atomically without replacing evidence."""
    fd, tmp = tempfile.mkstemp(dir=safe(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(data, stream, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(tmp, path)
    finally:
        os.unlink(tmp)


@contextmanager
def scheduler_lock():
    # A nonblocking kernel lock survives neither crashes nor a reboot. Existing
    # reservations, receipts and the worker's separate model lock still apply.
    import fcntl
    safe(STATE).mkdir(mode=0o700, parents=True, exist_ok=True)
    with safe(STATE / "tick.lock").open("ab") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True


def stage_name(action, index):
    return f"group-{index:04d}" if action == "collect" else action


def worker_output(folder):
    last = b""
    with safe(folder / "stdout.log").open("rb") as stream:
        for line in stream:
            if line.strip():
                last = line
    return json.loads(last)


def handoff(action, response, inputs):
    """Keep only public checksums and eligibility in the next stage's input list."""
    status = response["status"]
    if status not in ALLOWED[action]:
        raise ValueError(f"Unexpected {action} status")
    summary = {"status": status}
    if status in ("collected", "trained", "verified") or action == "compare":
        field = "group_sha256" if status == "collected" else "candidate_sha256"
        if not re.fullmatch(r"[0-9a-f]{64}", response[field]):
            raise ValueError(f"Invalid worker {field}")
        summary[field] = response[field]
    if status == "collected":
        pairs = response["groups"]
        if (not isinstance(pairs, list) or not pairs
                or any(type(pair["eligible"]) is not bool for pair in pairs)
                or response["eligible"] is not any(pair["eligible"] for pair in pairs)):
            raise ValueError("Incorrect dispatch eligibility")
        summary.update(eligible=response["eligible"], pairs=len(pairs),
                       eligible_pairs=sum(pair["eligible"] for pair in pairs))
    if status == "verified" and (len(inputs) != 1 or inputs[0]["status"] != "trained"
                                 or summary["candidate_sha256"] != inputs[0]["candidate_sha256"]):
        raise ValueError("Verifier checked a different candidate")
    if action == "compare":
        if (len(inputs) != 1 or not inputs[0] or inputs[0]["status"] != "verified"
                or summary["candidate_sha256"] != inputs[0]["candidate_sha256"]
                or response["automatic_promotion"] is not (status == "promoted")):
            raise ValueError("Comparison differs from verified candidate or promotion result")
        summary["automatic_promotion"] = response["automatic_promotion"]
    return summary


def receipt(folder, pin, action, index, sealed):
    """A reserved directory without a matching success receipt is never retried."""
    name = stage_name(action, index)
    path = safe(folder / name)
    if not path.exists():
        return None
    start = safe(path / "START.json").read_bytes()
    body = safe(path / "RECEIPT.json").read_bytes()
    job = json.loads(start)
    row = json.loads(body)
    if (job["policy"] != pin or job["stage"] != name or job["inputs"] != sealed
            or (job["day"], job["action"], job["index"]) != (pin["day"], action, index)
            or row["start_sha256"] != hashlib.sha256(start).hexdigest()
            or not job["started"] <= row["finished"] <= job["deadline"]):
        raise ValueError(f"Review interrupted or mismatched {name}")
    if row["status"] == "failed" and action == "collect":
        change = common.continuation(pin["day"])
        if change and change["stage"] == name:
            # Retain the failure and its original timestamps. Recovery gets
            # a distinct receipt and can never authorize another stage.
            repaired_path = safe(path / "RECOVERY.json")
            repaired = common.read(repaired_path)
            if (change["policy_id"] != pin["policy_id"]
                    or change["runtime_id"] != common.audit_runtime_id(pin["day"])
                    or change["recovery_sha256"] != common.sha(repaired_path)
                    or repaired["failed_sha256"] != hashlib.sha256(body).hexdigest()
                    or repaired["stderr_sha256"] != common.sha(safe(path / "stderr.log"))
                    or repaired["stdout_sha256"] != common.sha(safe(path / "stdout.log"))
                    or repaired["stage"] != name or repaired["day"] != pin["day"]
                    or repaired["runtime_id"] != change["runtime_id"]
                    or repaired["response"]["status"] != "collected"
                    or repaired["finished"] < row["finished"] or row["exit_code"] != 1):
                raise ValueError(f"Invalid recovery for {name}")
            return {"stage": name, "sha256": change["recovery_sha256"],
                    "previous_failure": repaired["failed_sha256"],
                    **handoff(action, repaired["response"], sealed)}
    if (row["status"] not in ALLOWED[action] or row["exit_code"] != 0
            or row["response"] != worker_output(path) or row["response"]["status"] != row["status"]):
        raise ValueError(f"Review interrupted or mismatched {name}")
    return {"stage": name, "sha256": hashlib.sha256(body).hexdigest(),
            **handoff(action, row["response"], sealed)}


def stages(pin):
    """Validate the chain from collection through a terminal decision, if made."""
    folder = safe(STATE / pin["day"])
    groups = []
    for i, name in enumerate(sorted(p.name for p in folder.glob("group-*")), 1):
        if i > pin["max_groups"] or name != stage_name("collect", i):
            raise ValueError("Unexpected group inventory")
        groups.append(receipt(folder, pin, "collect", i, []))
    collected = [g for g in groups if g["status"] == "collected"]
    if len({g["group_sha256"] for g in collected}) != len(collected):
        raise ValueError("Duplicate group evidence")
    trained = receipt(folder, pin, "train", None, groups)
    verified = receipt(folder, pin, "verify", None, [trained])
    if verified and (not trained or trained["status"] != "trained"):
        raise ValueError("Verification lacks a completed training stage")
    compared = None
    if pin["day"] >= FIRST_PROMOTION_DAY:
        compared = receipt(folder, pin, "compare", None, [verified])
        if (not compared and os.path.lexists(common.RUN / "comparisons" / pin["day"])):
            raise ValueError("Existing comparison evidence without matching schedule receipt")
    return groups, collected, trained, verified, compared


def pending_comparison(today):
    """Recover the gap after verification, even when the Mini wakes after 07:00.

    Only an *unstarted* stage can resume. A reservation without a matching
    receipt, an unfinished verification, or later workloads require review.
    """
    pending = None
    for path in sorted(STATE.glob("????-??-??")):
        if not FIRST_PROMOTION_DAY <= path.name <= today:
            continue
        folder = safe(path)
        if pending and any(folder.iterdir()):
            raise ValueError("Newer work exists before a required comparison")
        if path.name == today:
            continue
        if not any(os.path.lexists(folder / stage) for stage in ("train", "verify", "compare")):
            if os.path.lexists(common.RUN / "comparisons" / folder.name):
                raise ValueError("Orphaned historical comparison")
            continue
        # Closed days stay bound to their own immutable receipt chain even
        # after a new runtime is approved. Only a *pending* comparison needs
        # to run under that same executable and policy.
        pin = common.read(safe(folder / "train" / "START.json"))["policy"]
        if pin["day"] != folder.name:
            raise ValueError("Misdated archived policy")
        _, _, trained, verified, compared = stages(pin)
        if trained and trained["status"] == "trained" and not verified:
            raise ValueError(f"Unverified historical candidate on {folder.name}")
        if verified and not compared:
            if pin != policy(folder.name):
                raise ValueError("Unresolved comparison policy changed")
            pending = pin, verified
    return pending


def comparison_job(info, now, pin, verified):
    return dict(info, status="ready", day=pin["day"], policy=pin, phase="comparison",
                action="compare", index=None, inputs=[verified], deadline=now + COMPARE_SECONDS)


def plan(now):
    day, daytime, end = window(now)
    pin = policy(day)
    info = dict(day=day, phase="day" if daytime else "night", zone=ZONE,
                local_time=datetime.fromtimestamp(now, zone_at(now)).isoformat(),
                boundary=datetime.fromtimestamp(end, zone_at(end)).isoformat(),
                policy=pin, automatic_promotion=False, unattended_enabled=enabled(pin))
    if os.path.lexists(STATE / "STOP.json"):
        return dict(info, status="review", reason="STOP.json")
    once = common.RUN / "comparisons" / common.LAST_LEGACY_DAY
    if os.path.lexists(once) and not (once / "OUTCOME.json").is_file():
        return dict(info,status="review",reason="unfinished_initial_comparison")
    busy = lock_reason()
    if busy:
        return dict(info, status="busy", reason=busy)
    try:
        pending = pending_comparison(day)
        if pending:
            return comparison_job(info, now, *pending)
        groups, collected, trained, verified, compared = stages(pin)
        info.update(dispatches=len(groups), collected=sum(g["pairs"] for g in collected),
                    eligible=sum(g["eligible_pairs"] for g in collected))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        return dict(info, status="review", reason=str(exc))
    if compared:
        return dict(info, status="closed", reason=compared["status"],
                    automatic_promotion=compared["automatic_promotion"])
    if verified and day >= FIRST_PROMOTION_DAY:
        return comparison_job(info, now, pin, verified)
    if verified or (trained and trained["status"] != "trained"):
        return dict(info, status="closed", reason=(verified or trained)["status"])
    if daytime:
        if trained:
            return dict(info, status="review", reason="Nightly stage exists during collection")
        if len(groups) >= pin["max_groups"]:
            return dict(info, status="idle", reason="group_limit")
        action, index, inputs, required = "collect", len(groups) + 1, [], GROUP_SECONDS
    elif trained:
        action, index, inputs, required = "verify", None, [trained], VERIFY_SECONDS
    elif not info["collected"]:
        return dict(info, status="idle", reason="no_collected_groups")
    else:
        action, index, inputs, required = "train", None, groups, NIGHT_SECONDS
    if not can_start(action, now, end):
        return dict(info, status="idle", reason="insufficient_window")
    deadline = now + required - (VERIFY_SECONDS if action == "train" else 0)
    return dict(info, status="ready", action=action, index=index,
                inputs=inputs, deadline=deadline)


def argv(job):
    if job["action"] == "compare":
        return [sys.executable, "-B", str(COMPARATOR), "run", "--day", job["day"],
                "--deadline", str(job["deadline"])]
    args = [sys.executable, "-B", str(WORKER), job["action"], "--day", job["day"]]
    if job["action"] == "collect":
        args.extend(["--index", str(job["index"])])
    return args + ["--deadline", str(job["deadline"])]


def supervise(command, folder, deadline):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1")
    with (folder / "stdout.log").open("xb") as out, (folder / "stderr.log").open("xb") as err:
        if time.time() >= deadline:
            raise TimeoutError("Worker budget expired before launch")
        child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                 stdout=out, stderr=err)
        try:
            while child.poll() is None:
                remaining = deadline - time.time()
                if remaining <= 0:
                    raise TimeoutError("Worker budget exhausted")
                try:
                    child.wait(timeout=min(remaining, 15))
                except subprocess.TimeoutExpired:
                    continue
            return child.returncode
        finally:
            # Signal only this unreaped direct child. Worker-owned model locks
            # are never removed by the scheduler, even after a failed exit.
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=TERM_GRACE)
                except subprocess.TimeoutExpired:
                    if child.poll() is None:
                        child.kill()
                        child.wait(timeout=10)


def execute(job, unattended=False):
    day, action = job["day"], job["action"]
    step = stage_name(action, job["index"])
    busy = lock_reason() or competing_workload() or lock_reason()
    if busy:
        return {"status": "busy", "reason": busy}
    if unattended and not enabled(job["policy"]):
        return {"status": "idle", "reason": "unattended_disabled"}
    now = time.time()
    active_day, daytime, end = window(now)
    if action == "compare":
        # The two model runs may span 07:00. Hold the same scheduler lock,
        # re-read the verification and admit no new collection in between.
        latest = plan(now)
        if latest["status"] == "busy":
            return latest
        if (latest.get("action") != "compare" or latest["day"] != day
                or latest["policy"] != job["policy"] or latest["inputs"] != job["inputs"]
                or not now < job["deadline"] <= latest["deadline"]):
            raise ValueError("Stale or ambiguous comparison reservation")
    elif (active_day != day or daytime != (action == "collect")
          or not can_start(action, now, end) or now >= job["deadline"]):
        # A preflight can cross the cutoff. Nothing has been reserved yet.
        return {"status": "idle", "reason": "window_changed"}
    if ((action != "compare" and job["deadline"] > deadline_limit(daytime, end))
            or os.path.lexists(STATE / "STOP.json")):
        raise RuntimeError("Invalid deadline or explicit stop before launch")
    path = safe(STATE / day / step)
    path.mkdir(mode=0o700, parents=True, exist_ok=False)
    start = path / "START.json"
    command = argv(job)
    save(start, dict(job, stage=step, command=command, started=time.time(), unattended=unattended))
    result = dict(start_sha256=hashlib.sha256(start.read_bytes()).hexdigest(),
                  status="failed", exit_code=None)
    try:
        result["exit_code"] = supervise(command, path, job["deadline"])
        if result["exit_code"] != 0:
            raise RuntimeError("Worker failed, see the private stderr.log")
        response = worker_output(path)
        handoff(action, response, job["inputs"])
        # The worker emits its receipt after releasing its own model lock.
        # A different owner acquiring it now must not invalidate completed work.
        if policy(day) != job["policy"] or time.time() > job["deadline"]:
            raise ValueError("Worker policy or timing differs")
        result.update(status=response["status"], response=response)
    except Exception as exc:
        result.update(error=f"{type(exc).__name__}: {exc}")
    result["finished"] = time.time()
    save(path / "RECEIPT.json", result)
    return result


def _run(unattended):
    now = time.time()
    if unattended and not enabled(policy(window(now)[0])):
        return {"status": "idle", "reason": "unattended_disabled"}
    job = plan(now)
    if job["status"] != "ready":
        return job
    result = execute(job, unattended)
    if result["status"] == "trained":
        followup = plan(time.time())
        if (followup["day"] != job["day"] or followup["phase"] != "night"
                or followup.get("reason") == "insufficient_window"):
            return {"status": "idle", "reason": "window_changed", "day": job["day"], "pending": "verify"}
        if followup["status"] == "busy":
            return dict(followup, pending="verify")
        if followup.get("action") != "verify":
            return {"status": "review", "reason": "verification_not_admitted", "day": job["day"]}
        result = execute(followup, unattended)
    if result["status"] == "verified" and job["day"] >= FIRST_PROMOTION_DAY:
        followup = plan(time.time())
        if followup["status"] == "busy":
            return dict(followup, pending="compare")
        if followup.get("action") != "compare" or followup["day"] != job["day"]:
            return {"status": "review", "reason": "comparison_not_admitted", "day": job["day"]}
        result = execute(followup, unattended)
    return dict(result, day=job["day"], automatic_promotion=result["status"] == "promoted")


def tick(unattended=False):
    if sys.platform != "darwin":
        raise RuntimeError("Only the qualified Research5 Mac mini can run a tick")
    if unattended and not os.path.lexists(STATE / "ENABLED.json"):
        return {"status": "idle", "reason": "unattended_disabled"}
    with scheduler_lock() as locked:
        if not locked:
            return {"status": "busy", "reason": "scheduler_owner"}
        stop = STATE / "STOP.json"
        try:
            result = _run(unattended)
        except Exception as exc:
            result = dict(status="failed", error=f"{type(exc).__name__}: {exc}")
        if result["status"] in ("failed", "review") and not os.path.lexists(stop):
            # One durable alert. Leave failed records and locks untouched.
            day = result.get("day") or window(time.time())[0]
            save(stop, dict(day=day, stopped_utc=datetime.now(timezone.utc).isoformat(),
                            status=result["status"], reason=result.get("error") or result.get("reason"),
                            automatic_promotion=False))
        return result


def agent_plist():
    return plistlib.dumps({
        "Label": "com.sp-lense.research5.rollouts",
        "ProgramArguments": [sys.executable, "-B", str(HERE / "schedule.py"), "tick", "--unattended"],
        "WorkingDirectory": str(ROOT), "StartInterval": INTERVAL, "RunAtLoad": True,
        "Umask": 0o077,
        "EnvironmentVariables": {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin"},
    })


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="mode", required=True)
    for mode in ("status", "dry-run"):
        sub = commands.add_parser(mode)
        sub.add_argument("--at", type=datetime.fromisoformat, help="ISO local or offset time")
    commands.add_parser("tick").add_argument("--unattended", action="store_true")
    commands.add_parser("opt-in", help="Print the local ENABLED.json content, without writing it")
    commands.add_parser("plist")
    arg = parser.parse_args(args)
    try:
        if arg.mode == "plist":
            sys.stdout.buffer.write(agent_plist())
            return 0
        if arg.mode == "opt-in":
            print(json.dumps(approval(policy(window(time.time())[0])), sort_keys=True))
            return 0
        if arg.mode == "tick":
            os.umask(0o077)
            result = tick(arg.unattended)
            while arg.unattended and result["status"] == "collected":
                # Each call reclaims the kernel lock, checks the policy and
                # opt-in, replays receipts and reads the current local clock.
                print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)
                result = tick(True)
        else:
            at = arg.at
            if at and at.tzinfo is None:
                at = at.replace(tzinfo=zone_at(at.replace(tzinfo=edmonton()).timestamp()))
            result = plan(at.timestamp() if at else time.time())
            if arg.mode == "dry-run" and result["status"] == "ready":
                result["would_run"] = argv(result)
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return 2 if result["status"] in {"failed", "review"} else 0
    except Exception as exc:
        print(json.dumps(dict(status="failed", reason=str(exc))), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
