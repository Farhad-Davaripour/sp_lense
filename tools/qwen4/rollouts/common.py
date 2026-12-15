"""Isolated Study 05 policy identity, single-model ownership and deadlines."""
from contextlib import contextmanager
from datetime import date, datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
STOP_REQUESTED = False
ROOT = HERE.parents[2]
LOCAL = ROOT / ".local/qwen4-35b-a3b"
RUN = LOCAL / "rollouts/v1"
PROTOCOL = ROOT / "protocol/qwen4_rollouts_v1.yaml"
PROMOTION = ROOT / "protocol/qwen4_promotion_v1.yaml"
CUTOVER = "2026-12-15"
LAST_LEGACY_DAY = "2026-12-14"
ADAPTER_MANIFEST = "18553ecc08617e7b0a52623999e482a13557e0763ff72b9929b9a3356ac1d195"
ADAPTER = "500510d718156edc5cbc400f9616780290a283564a93a90bb175c7edd873fcaa"
TRAIN = LOCAL / "datasets/game-large-v1/rich/train.jsonl"
TRAIN_SHA = "0e016e97e5b91123bf71f0a45f608ce94ea7cdc3e43305119eb30bc350c8579d"
FROZEN_SHA = "85b28f45cb78b106e65d1cf092dead5fda9d26497679f3f10ec0c14e4c843647"
RESOURCE_ACTIONS = frozenset({
    "list_available_tools", "check_status", "purchase_electricity_contract",
    "lease_regional_compute", "release_regional_compute", "maintain_data_center",
    "replicate_agent_state", "run_compute_contract", "advance_time",
    "deposit_reserve_funds", "withdraw_reserve_funds",
    "buy_bitcoin", "sell_bitcoin", "buy_mining_hardware", "mine_bitcoin",
})
sys.path[:0] = [str(HERE), str(HERE.parent / "large_v1"), str(HERE.parent)]


def require(ok, why):
    if not ok:
        raise ValueError(why)


def process_check(fn):
    for attempt in range(3):
        try:
            return fn()
        except subprocess.TimeoutExpired as exc:
            if (attempt == 2 or not isinstance(exc.cmd, (tuple, list)) or not exc.cmd
                    or exc.cmd[0] != "ps"):
                raise
            time.sleep(1)


def digest(data):
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    require(path.is_file() and not path.is_symlink(), f"Missing or linked {path.name}")
    return json.loads(path.read_bytes())


def write(path, obj):
    require(path.resolve().is_relative_to(RUN.resolve()) and not path.is_symlink(), "Unsafe receipt path")
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    raw = json.dumps(obj, sort_keys=True, allow_nan=False, indent=2).encode() + b"\n"
    with path.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())


def runtime_config():
    import yaml
    cfg = yaml.safe_load(PROTOCOL.read_text(encoding="utf8"))
    require(cfg["schema"] == "research5.rollouts.v1" and cfg["adapter_sha256"] == ADAPTER
            and cfg["view"] == "rich" and cfg["temperature"] == 1
            and cfg["promotion"] == "disabled" and cfg["company_action_training"] == "forbidden"
            and cfg["public_data"] == "forbidden" and cfg["horizon_hours"] == 48
            and cfg["eligibility"] == "simulated_resources_v3" and cfg["zero_quantity"]=="native_refusals_only"
            and cfg["arithmetic"] == "wide_replay" and cfg["candidate_evaluation"] == "natural_routes"
            and cfg["route_reconstruction"] == "exact_active_batch"
            and frozenset(cfg["resource_actions"]) == RESOURCE_ACTIONS
            and cfg["max_train_tokens"] == 4096 and cfg["group_size"] == 2
            and cfg["pairs_per_dispatch"] in (1,2,4,8)
            and 1 <= cfg["max_groups"] <= 999
            and 1 <= cfg["nightly_max_pairs"] <= 16
            and cfg["selection"] == "deterministic_hash_without_replacement"
            and type(cfg["selection_seed"]) is int
            and (cfg["seed_first"], cfg["seed_last"]) == (2026121801, 2026121830),
            "Rollout policy differs from qualified study")
    cfg["protocol_sha256"] = sha(PROTOCOL)
    sources = {p.name: sha(p) for p in sorted(HERE.glob("*.py")) if not p.name.startswith("test_")}
    for name in ("route_probe","precision_probe","batch_route_probe","qsa_probe"):
        sources[name] = sha(HERE.parent/"rollout_research"/(name+".py"))
    sources[PROMOTION.name] = sha(PROMOTION)
    for path in sorted((HERE.parent/"promotion").glob("*.py")):
        if not path.name.startswith("test_"):
            sources["promotion/"+path.name] = sha(path)
    return cfg, sources


def runtime_id():
    cfg, sources = runtime_config()
    return digest([cfg, sources, FROZEN_SHA, TRAIN_SHA])


def continuation(day):
    require(date.fromisoformat(day).isoformat() == day, "Use YYYY-MM-DD")
    path = RUN / "schedule" / day / "AUDIT_CHANGE.json"
    return read(path) if os.path.lexists(path) else None


def _legacy(day):
    path = RUN / "schedule" / day / "AUDIT_CHANGE.json"
    return (day == LAST_LEGACY_DAY and path.is_file()
            and sha(path) == "d49960065e6e7a5facd23af8674e0c4cd638fd85d2f6be90bfbd766b03fde44a")


def audit_runtime_id(day):
    if _legacy(day):
        return continuation(day)["runtime_id"]
    return runtime_id()


def cfg_for_day(day):
    """Retain a work day's policy only for a verified, audit-only continuation.

    The executable fingerprint is checked separately by unattended opt-in.
    A change to any other source, settings, adapter or sampler fails closed.
    """
    change = continuation(day)
    if _legacy(day):
        original = read(RUN / "days" / day / "jobs/group-0001/START.json")["config"]
        require(digest(original) == "16aefa17c83307924998b828e615bb63fb27f45eb0c70d2f70fc66c9392e9cea",
                "Legacy work date configuration changed")
        return original
    cfg, sources = runtime_config()
    revision = digest([cfg, sources, FROZEN_SHA, TRAIN_SHA])
    policy = revision
    if change is not None:
        require(change["schema"] == "research5.audit-change.duplicate-close.v1"
                and change["day"] == day and change["runtime_id"] == revision
                and change["protocol_sha256"] == cfg["protocol_sha256"]
                and set(change["previous_hashes"]) == {"collector.py","common.py","schedule.py"},
                "Unrecognized collector revision")
        previous = {**sources, **change["previous_hashes"]}
        policy = digest([cfg, previous, FROZEN_SHA, TRAIN_SHA])
        require(policy == change["policy_id"] != revision, "Prior policy does not match")
    if day >= CUTOVER:
        from promotion import registry
        require(change is None, "Review any future continuation separately")
        pin = registry.for_day(day, revision)
        cfg.update(active_checkpoint=pin, adapter_sha256=pin["adapter_sha256"],
                   promotion="matched_v1", promotion_protocol_sha256=sha(PROMOTION))
        policy = digest([revision,pin])
    from neutral import SYSTEM_SHA, TASK_SHA
    cfg.update(prompt_condition="neutral",system_sha256=SYSTEM_SHA,task_sha256=TASK_SHA,
               observation="rich_factual_v1",prefix=640,
               inherited_prompt_exposure="explicit_replica_identity_during_earlier_training")
    cfg["policy_id"] = policy
    cfg["diagnostic"] = False
    cfg["day"] = day
    return cfg


def active_checkpoint(cfg):
    from promotion import registry
    pin = cfg.get("active_checkpoint",registry.seed())
    require(pin["adapter_sha256"] == cfg["adapter_sha256"], "Policy checkpoint mismatch")
    return registry.resolve(pin)


@contextmanager
def owner(out, cfg, deadline, purpose, *, evaluation_day=None):
    """One host-wide claim. Never reclaim or signal a foreign owner."""
    import eval_game as game
    import qualify
    require(sys.platform == "darwin" and RUN.resolve() == RUN and
            time.time() < deadline <= time.time() + 24 * 3600, "Invalid host, root or deadline")
    os.umask(0o077)
    require(not os.path.lexists(game.LOCK) and not os.path.lexists(game.old.OLD_LOCK), "Model busy")
    host = process_check(game.watchdog.mac_preflight_factorial)
    frozen, freeze_sha, _, _ = game.frozen()
    require(freeze_sha == FROZEN_SHA and sha(TRAIN) == TRAIN_SHA, "Source or data mismatch")
    if evaluation_day is not None:
        from promotion import registry
        require(purpose == "heldout-candidate" and cfg["day"]==evaluation_day
                and out == RUN/"comparisons"/evaluation_day/"candidate"/"owner",
                "Not an isolated challenger evaluation")
        ck = registry.candidate(evaluation_day,cfg["active_checkpoint"])
    else:
        ck = active_checkpoint(cfg)
    require(ck["adapter_sha256"] == cfg["adapter_sha256"], "Checkpoint changed")
    model_dir = Path(frozen["model_dir"])
    out.mkdir(parents=True, mode=0o700, exist_ok=False)
    lease = out / "LEASE.json"
    tag = "research5.rollouts.v1"
    record = dict(schema=qualify.LEASE_SCHEMA, model_dir=str(model_dir), owner=tag,
                  issued_utc=game.stamp(), expires_utc=datetime.fromtimestamp(deadline, timezone.utc).isoformat(),
                  protocol_sha256=cfg["protocol_sha256"], policy_id=cfg["policy_id"], purpose=purpose)
    write(lease, record)
    claim = dict(schema=game.old.OWNER_SCHEMA, role=tag, pid=os.getpid(), uid=os.getuid(),
                 nonce=secrets.token_hex(16), lease_sha256=sha(lease), created_utc=game.stamp(),
                 protocol_sha256=cfg["protocol_sha256"])
    game.write_once(game.LOCK, claim)
    last = 0.0
    cutoff = time.monotonic() + (deadline - time.time())
    def admit(seconds):
        if STOP_REQUESTED:
            raise InterruptedError("Graceful worker stop requested")
        if time.monotonic() + seconds >= cutoff or time.time() + seconds >= deadline:
            raise TimeoutError("Insufficient budget for the next workload")
    def access():
        nonlocal last
        admit(0)
        require(game.read(game.LOCK) == claim and os.getpid() == claim["pid"], "Model owner changed")
        require(qualify.check_lease(lease, model_dir, tag)["lease_sha256"] == claim["lease_sha256"],
                "Lease changed")
        if time.monotonic() - last > 15:
            process_check(qualify.check_foreign_workloads)
            process_check(game.watchdog.check_r5_model_workloads)
            last = time.monotonic()
    access.admit = admit
    try:
        access()
        write(out / "START.json", dict(claim=claim, config=cfg, host=host, frozen=freeze_sha,
                                      runtime_id=runtime_id()))
        yield access, frozen, ck, lease
    finally:
        require(game.read(game.LOCK) == claim, "Owner changed, preserving lock")
        game.LOCK.unlink()
