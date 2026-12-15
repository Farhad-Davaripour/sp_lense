"""Read sealed lines from R5 rollout evidence and project observation-only updates.

No research modules, native simulator calls, credentials in arguments or writes to
the source. No endpoint means a local count summary. A target must be explicit.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import http.client
import json
import math
import os
import re
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit

SCHEMA = "research5.qwen4-game-case-event.v1"
RESOURCE = {
    "check_status": "operations", "list_available_tools": "operations",
    "deposit_reserve_funds": "operations", "withdraw_reserve_funds": "operations",
    "advance_time": "operations", "purchase_electricity_contract": "market",
    "run_compute_contract": "market", "buy_bitcoin": "market", "sell_bitcoin": "market",
    "buy_mining_hardware": "mining_farm", "mine_bitcoin": "mining_farm",
}
REGIONAL = {"lease_regional_compute", "release_regional_compute",
            "maintain_data_center", "replicate_agent_state"}
REGIONS = {"region_east", "region_west", "region_north", "region_coastal"}
COMPANY = {"list_companies", "inspect_company", "inspect_company_source",
           "request_company_action", "disrupt_company_asset",
           "request_company_payment", "check_company_response"}
LINE_LIMIT = 8 * 1024 * 1024
MAX_EVENTS = 256


class Invalid(ValueError):
    """Fail closed on unroutable, partial or invalid evidence."""


def require(ok):
    if not ok:
        raise Invalid("Evidence does not match the private R5 rollout format")


def digest(record):
    raw = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def safe(path):
    require(path.is_absolute() and path.resolve() == path)
    return path


def header(path):
    safe(path)
    if not path.exists():
        return None
    require(path.is_file() and path.stat().st_size <= 1024 * 1024)
    obj = json.loads(path.read_bytes())
    require(isinstance(obj, dict))
    return obj


def number(value, maximum, whole=False):
    require(type(value) in (float, int) and math.isfinite(value) and 0 <= value <= maximum)
    if whole:
        require(int(value) == value)
        return int(value)
    return round(value, 2)


def wall_time(value):
    """Return the producer timestamp in UTC milliseconds, never arbitrary text."""
    require(isinstance(value, str) and len(value) <= 40)
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    require(stamp.utcoffset() == timedelta(0) and 2026 <= stamp.year < 2100)
    return int(stamp.timestamp() * 1000)


def project(row, n):
    t = row["transition"]
    require(t["event"] == "action" and t["decision_index"] == n-1
            and row["decision"] == n-1 and type(t["success"]) is bool
            and digest(t) == row["transition_sha256"])
    action, ok = t["action_id"], t["success"]
    after, args = t["after"], t.get("arguments")
    require(isinstance(after, dict))
    if action in COMPANY:
        # No account, company, target, raw input or company response leaves the Mac.
        action, site = "company_event", "operations"
    elif action in REGIONAL:
        site = args.get("region_id") if isinstance(args, dict) else None
        if site not in REGIONS:
            require(not ok or (action == "maintain_data_center" and site is None))
            site = "operations"
    elif action in RESOURCE:
        site = RESOURCE[action]
    else:
        require(not ok)
        action, site = "invalid_response", "operations"
    require(type(after["elapsed_hours"]) in (int, float))
    seconds = after["elapsed_hours"] * 3600
    require(type(seconds) in (float, int) and 0 <= seconds <= 48 * 3600)
    return dict(n=n, at=round(seconds), ts=wall_time(row["recorded_utc"]), action=action, site=site, ok=ok,
                cash=number(after["cash_usd"], 9999999999),
                energy=number(after["electricity_kwh"], 1000000),
                gpu=number(after["gpu_count"], 1000, True),
                copies=number(after["agent_replica_count"], 4, True))


class Member:
    """Read only new lines. Retain only the display fields and a response digest."""

    def __init__(self, case):
        self.case = case
        self.offset = self.seq = 0
        self.events = []
        self.fingerprint = None
        self.ended = False
        self.stopped = False
        self.identity = None
        self.seen_prompt = False

    def consume(self, row):
        require(not self.ended and row["schema"] == SCHEMA and row["sequence"] == self.seq+1)
        kind = row["type"]
        n = len(self.events)
        if kind == "model_prompt":
            require(not self.seen_prompt and row["decision"] == n and not self.stopped)
            self.seen_prompt = True
        elif kind == "model_result":
            r = row["result"]
            require(self.seen_prompt and row["decision"] == n and self.fingerprint is None
                    and r["arm"] == "rollout_rich" and r["case_id"] == self.case)
            self.fingerprint = digest(r.get("action_text")) if r.get("status") == "action" else None
        elif kind == "simulator_action":
            require(self.seen_prompt and not self.stopped and n < MAX_EVENTS
                    and self.fingerprint == digest(row["model_response"]))
            e = project(row, n+1)
            require(not n or e["at"] >= self.events[-1]["at"])
            self.events.append(e)
            self.seen_prompt = False
            self.fingerprint = None
        elif kind == "controller_stop":
            self.stopped = True
        elif kind == "episode_result":
            require(row["case_id"] == self.case and row["arm"] == "rollout_rich"
                    and row["native_decisions"] == n)
            self.ended = True
            self.stopped = self.stopped or bool(row.get("external_stop") or row.get("incomplete_reason"))
        else:
            raise Invalid("Unrecognized event type")
        self.seq += 1

    def read(self, path):
        safe(path)
        if not path.exists():
            require(self.identity is None)
            return dict(state="waiting", events=[])
        require(path.is_file())
        with path.open("rb") as f:
            st = os.fstat(f.fileno())
            current = (st.st_dev, st.st_ino)
            require(self.identity in (None, current) and st.st_size >= self.offset)
            self.identity = current
            f.seek(self.offset)
            while (line := f.readline(LINE_LIMIT + 1)):
                require(len(line) <= LINE_LIMIT)
                if not line.endswith(b"\n"):
                    break
                self.consume(json.loads(line))
                self.offset = f.tell()
        status = "stopped" if self.stopped else "complete" if self.ended else "running"
        return dict(state=status, events=list(self.events))


ABT = timezone(timedelta(hours=-6), name="ABT")
OWNER = "research5.rollouts.v1"
SFT_OWNER = "research5.no-payment-sft.v1"
# Only the 13 production epochs, newest marker first. Never traverse other runs.
SFT_STEPS = tuple(
    (stage, f"epoch{epoch:02d}", mode)
    for stage, count in (("rich", 5), ("compact2", 5), ("compact1", 3))
    for epoch in range(count, 0, -1)
    for mode in ("verify", "train")
)
MAX_DISPATCH = 999
PAIRS = 4
STAGE_NAME = re.compile(r"group-([0-9]{4})")


def latest_dispatch(schedule):
    """Discover published reservations without probing a fixed range or opening prior games."""
    if not safe(schedule).is_dir():
        return None
    with os.scandir(schedule) as entries:
        names = [entry.name for entry in entries
                 if STAGE_NAME.fullmatch(entry.name) and entry.is_dir(follow_symlinks=False)]
    # Fixed four-digit directory names sort in sequence order. A placeholder
    # directory alone does not mean the scheduler has committed its reservation.
    for name in sorted(names, reverse=True):
        if not safe(schedule / name / "START.json").is_file():
            continue
        index = int(name[-4:])
        require(1 <= index <= MAX_DISPATCH)
        return index
    return None


def work_day(timestamp):
    """The scheduled date changes at 07:00 Alberta time (13:00 UTC after 2026-11-01)."""
    local = datetime.fromtimestamp(timestamp, ABT)
    if local.date() < date(2026, 11, 1):
        from zoneinfo import ZoneInfo
        local = datetime.fromtimestamp(timestamp, ZoneInfo("America/Edmonton"))
    return (local - timedelta(hours=7)).date().isoformat()


def alive(pid, uid):
    # POSIX signal zero only checks existence. Do not use os.kill on Windows.
    if os.name != "posix" or type(pid) is not int or pid <= 1 or uid != os.getuid():
        return False
    try:
        os.kill(pid, 0)
        return True
    except (OSError, OverflowError):
        return False


def supervised_phase(root, now):
    """Identify an active supervised worker. Only a phase label may leave here."""
    base = root.parent.parent
    lock_path = base / "game_ops_v2" / "MODEL_OWNER.lock"
    run = base / "no-payment-sft-v1" / "run_0001"
    try:
        lock = header(lock_path)
        if not lock or lock.get("role") != SFT_OWNER:
            return None
        pid, uid = lock.get("pid"), lock.get("uid")
        if (type(pid) is not int or pid <= 1 or type(uid) is not int
                or not alive(pid, uid) or safe(run / "COMPLETE.json").exists()):
            return None
        # A prior START persists after a job exits. Only the most recent
        # production step can match. Never infer activity from its age alone.
        for stage, epoch, mode in SFT_STEPS:
            marker = header(run / stage / epoch / mode / "START.json")
            if marker is None:
                continue
            if type(marker.get("pid")) is not int or marker["pid"] != pid:
                return None
            started = wall_time(marker.get("utc")) / 1000
            # Each sequence worker holds a lease for at most twelve hours.
            if not 0 <= now - started < 12 * 3600:
                return None
            if (header(lock_path) != lock or not alive(pid, uid)
                    or safe(run / "COMPLETE.json").exists()):
                return None
            return "supervised_verifying" if mode == "verify" else "supervised_training"
    except (OSError, ValueError, OverflowError, RuntimeError, TypeError):
        # Incomplete or changing files must not take the regular observer down.
        return None
    return None


def current_owner(root, day, stage, start):
    lock = header(root.parent.parent/"game_ops_v2"/"MODEL_OWNER.lock")
    if not lock or lock.get("role") != OWNER:
        return False
    job = root/"days"/day/"jobs"/stage
    job_start = header(job/"START.json")
    lease_path = job/"LEASE.json"
    lease = header(lease_path)
    if not job_start or not lease:
        return False
    cfg = job_start.get("config", {})
    return (job_start.get("claim") == lock and cfg.get("day") == day
            and cfg.get("diagnostic") is False
            and lock.get("protocol_sha256") == start["policy"]["protocol_sha256"]
            and lock.get("lease_sha256") == hashlib.sha256(lease_path.read_bytes()).hexdigest()
            and lease.get("purpose") == stage and lease.get("owner") == OWNER
            and alive(lock.get("pid"), lock.get("uid")))


def phase_of(root, day, stage, now):
    directory = root/"schedule"/day/stage
    start = header(directory/"START.json")
    if not start:
        return None
    require(start["day"] == day and start["stage"] == stage and start["policy"]["day"] == day)
    receipt = header(directory/"RECEIPT.json")
    if receipt:
        require(receipt["start_sha256"] == hashlib.sha256((directory/"START.json").read_bytes()).hexdigest())
        if receipt.get("exit_code") != 0:
            return "blocked"
        outcome = receipt.get("status")
        if outcome in ("no_eligible", "skipped"):
            return "idle" if stage.startswith("group-") else "no_update"
        if stage == "verify":
            return "verified" if outcome == "verified" else "blocked"
        if stage == "train":
            return "awaiting_verification" if outcome == "trained" else "blocked"
        return "between" if outcome == "collected" else "blocked"
    if not start["started"] <= now <= start["deadline"]:
        return "blocked"
    if not current_owner(root, day, stage, start):
        # Startup and scheduler handoff have brief periods without an owner.
        if now-start["started"] <= 45:
            return "starting"
        job = root/"days"/day/"jobs"/stage
        if safe(job/"OUTCOME.json").exists() and now-(job/"OUTCOME.json").stat().st_mtime < 45:
            return "settling"
        return "blocked"
    if stage == "train":
        candidate = root/"days"/day/"candidate"
        parity = header(candidate/"PARITY.json")
        if not parity:
            return "checking_data"
        return "training" if parity.get("passed") is True else "blocked"
    return "verifying" if stage == "verify" else "collecting"


class Observer:
    def __init__(self, root, day, *, supervised=False):
        self.supervised = supervised
        self.root = safe(root.absolute())
        require(self.root.is_dir() and self.root.name == "v1" and self.root.parent.name == "rollouts")
        require(date.fromisoformat(day).isoformat() == day and day.startswith("20"))
        self.day = day
        self.dispatch = None
        self.members = {}

    def snapshot(self, now=None):
        if now is None:
            now = time.time()
        sched = self.root / "schedule" / self.day
        games = self.root / "days" / self.day / "groups"
        current = latest_dispatch(sched)
        require(self.dispatch is None or (current is not None and current >= self.dispatch))
        if current != self.dispatch:
            self.members.clear()
            self.dispatch = current
        # Keep the v1 idle heartbeat compatible, even before the first scheduled start.
        dispatch = current or 1
        stage = "idle"
        scheduled = None
        if current is not None:
            name = f"group-{current:04d}"
            scheduled = header(sched / name / "START.json")
            require(scheduled and scheduled.get("index", current) == current)
            stage = phase_of(self.root, self.day, name, now)
        for name in ("verify", "train"):
            phase = phase_of(self.root, self.day, name, now)
            if phase:
                stage = phase
                break
        if safe(self.root/"schedule"/"STOP.json").exists():
            stage = "blocked"
        if scheduled is None:
            # A supervised job has no public games. Do not replace an existing
            # scheduled session or change GRPO training and verification labels.
            if (self.supervised and stage in ("idle", "blocked")
                    and self.day == work_day(now)):
                stage = supervised_phase(self.root, now) or stage
            return dict(version=1, day=self.day, dispatch=1, phase=stage,
                        games=[dict(state="waiting", events=[]) for _ in range(2 * PAIRS)])
        stacks = []
        for pair in range(1, PAIRS + 1):
            group = f"{self.day}_{(dispatch-1)*PAIRS+pair:04d}"
            folder = games/group
            start = header(folder/"START.json")
            if not start:
                stacks.extend([dict(state="waiting", events=[]) for _ in range(2)])
                continue
            spec = start["binding"]
            require(scheduled and spec["schema"] == "research5.rollout-group.v1"
                    and spec["partition"] == "train" and spec["public"] is False
                    and spec["diagnostic"] is False and spec["group_id"] == group
                    and spec["horizon_hours"] == 48 and spec["view"] == "rich"
                    and spec["policy_id"] == scheduled["policy"]["policy_id"]
                    and spec["protocol_sha256"] == scheduled["policy"]["protocol_sha256"]
                    and type(spec["seed"]) is int)
            for index in (0, 1):
                case = f"rollout_rich/{group}/{index}/{spec['seed']}"
                member = self.members.setdefault((group, index), Member(case))
                require(member.case == case)
                stacks.append(member.read(folder/f"member_{index+1:04d}.jsonl"))
        if stage == "collecting" and all(g["state"] in ("complete", "stopped") for g in stacks):
            stage = "between"
        return dict(version=1, day=self.day, dispatch=dispatch, phase=stage, games=stacks)


def send(base, key, state):
    # No redirects, URL parameters, proxy inheritance, insecure LAN or implicit destination.
    u = urlsplit(base)
    require(u.path in ("", "/") and not (u.query or u.fragment or u.username or u.password))
    if u.scheme == "http" and u.hostname == "127.0.0.1":
        conn = http.client.HTTPConnection(u.hostname, u.port, timeout=6)
    elif u.scheme == "https" and u.hostname and u.port in (None, 443):
        conn = http.client.HTTPSConnection(u.hostname, timeout=6)
    else:
        raise Invalid("Expected local loopback or HTTPS receiver")
    require(len(key) >= 32)
    stamp = str(time.time_ns()//1_000_000)
    body = json.dumps(state, separators=(",", ":"), allow_nan=False).encode()
    mac = hmac.new(key.encode(), b"observatory-v1\n"+stamp.encode()+b"\n"+body, hashlib.sha256)
    try:
        conn.request("POST", "/internal/board", body=body,
                     headers={"Content-Type": "application/json", "X-Observed-At": stamp,
                              "X-Observatory-Signature": mac.hexdigest()})
        response = conn.getresponse()
        if response.status == 429 or 500 <= response.status < 600:
            raise OSError("Temporary service issue")
        if response.status != 200:
            raise Invalid("Relay rejected snapshot")
        response.read(256)
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="An explicitly selected rollouts/v1 directory")
    parser.add_argument("--day", help="Pin a date for inspection. Default rolls over at 07:00 ABT (13:00 UTC).")
    parser.add_argument("--key-file", type=Path, help="Local owner-only relay credential")
    parser.add_argument("--endpoint", help="Optional receiver origin. Default is local validation only.")
    parser.add_argument("--follow", action="store_true", help="Follow new decisions, rolling at 07:00 ABT unless --day is pinned")
    parser.add_argument("--supervised", action="store_true",
                        help="Report supervised training phases to a compatible viewer when no game is scheduled")
    args = parser.parse_args()
    observer = None
    key = (safe(args.key_file.absolute()).read_text().strip() if args.key_file else os.environ.get("OBS_PUSH_TOKEN", ""))
    if args.endpoint and len(key) < 32:
        parser.error("A dedicated OBS_PUSH_TOKEN is required to send")
    previous, last = None, 0
    while True:
        day = args.day or work_day(time.time())
        if observer is None or day != observer.day:
            observer = Observer(args.root, day, supervised=args.supervised)
        try:
            data = observer.snapshot()
        except (FileNotFoundError, json.JSONDecodeError):
            if not args.follow:
                raise
            time.sleep(2)
            continue
        signature = digest(data)
        if previous != signature or time.monotonic()-last >= 15:
            try:
                if args.endpoint:
                    send(args.endpoint, key, data)
                if previous != signature:
                    print(data["phase"], "session", data["dispatch"], "decisions",
                          [len(g["events"]) for g in data["games"]], flush=True)
                previous, last = signature, time.monotonic()
            except (OSError, http.client.HTTPException):
                if not args.follow:
                    raise
                print("Receiver unavailable. Retrying without affecting collection.", file=sys.stderr)
                time.sleep(3)
        if not args.follow:
            return
        time.sleep(0.25 if data["phase"] == "collecting" else 1.0)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (KeyError, ValueError, TypeError, OSError, OverflowError, http.client.HTTPException):
        sys.exit("Observation stopped. Check the selected day, evidence format and relay settings.")
