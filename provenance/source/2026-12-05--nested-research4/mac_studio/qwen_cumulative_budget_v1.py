"""Local, conservative Qwen USD10 accounting. No network, credentials or calls.

An operator must supply and externally bind a current account reconciliation.
This validates its structure/file evidence, not the truth of provider billing.
Every API caller sharing the account must use this ledger or be included in the
operator's external commitments. A returned permit must precede any request.
Token-priced accruals are conservative commitments, not actual provider bills.
"""
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation
import hashlib
import json
import os
from pathlib import Path
import socket
import time
import uuid


LIMIT = Decimal("10")
SCHEMA = "research4.qwen-cumulative-budget.v1"
ATTESTATION_SCHEMA = "research4.qwen-account-reconciliation.v1"
LEDGER_PATH = Path(__file__).resolve().parents[1] / ".local/monitor/QWEN_CUMULATIVE_BUDGET_LEDGER.json"


class BudgetBlocked(ValueError):
    pass


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _money(value):
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise BudgetBlocked("Money must be a finite nonnegative decimal string")
    try:
        result = Decimal(value)
    except InvalidOperation as exc:
        raise BudgetBlocked("Invalid money") from exc
    if not result.is_finite() or result < 0:
        raise BudgetBlocked("Invalid money")
    if result > 1000000 or result.as_tuple().exponent < -18:
        raise BudgetBlocked("Money/rate exceeds supported exact decimal bounds")
    return result


def _integer(value, label, minimum=0):
    if type(value) is not int or value < minimum:
        raise BudgetBlocked(f"Invalid {label}")
    return value


def _path(path):
    path = Path(path).resolve()
    if any("onedrive" in part.lower() for part in path.parts):
        raise BudgetBlocked("Research budget artifacts must not use OneDrive")
    return path


def _ledger_path(path):
    path = _path(path)
    if path != _path(LEDGER_PATH):
        raise BudgetBlocked("One fixed account-wide cumulative ledger is required")
    return path


def _load(path):
    return json.loads(_path(path).read_text(encoding="utf-8"))


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _atomic_save(path, value):
    temp = path.with_name(path.name + ".pending-" + uuid.uuid4().hex)
    try:
        with temp.open("xb") as stream:
            stream.write(_canonical(value) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


@contextmanager
def _locked(path):
    """No stale-lock reclamation: an uncertain writer blocks later requests."""
    lock = path.with_name(path.name + ".lock")
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise BudgetBlocked("Budget transaction lock exists; no automatic retry") from exc
    try:
        os.write(descriptor, _canonical({"pid": os.getpid(), "created_epoch": time.time()}))
        os.fsync(descriptor)
        yield
    finally:
        os.close(descriptor)
        lock.unlink()


def _evidence(item):
    if not isinstance(item, dict) or set(item) != {"path", "sha256"}:
        raise BudgetBlocked("Evidence requires an exact path and SHA256")
    path = _path(item["path"])
    if _sha(path) != item["sha256"]:
        raise BudgetBlocked("Account/price evidence changed")


def _attestation(path, digest, now):
    path = _path(path)
    if _sha(path) != digest:
        raise BudgetBlocked("Operator-bound reconciliation bytes changed")
    item = _load(path)
    required = {
        "schema", "created_epoch", "expires_epoch", "ledger_host", "account_id", "model",
        "region", "route", "endpoint", "free_quota_only_enabled",
        "eligible_existing_model", "all_activity_accounted_for",
        "billing_lag_accounted_for", "exclusive_budget_ledger",
        "cumulative_paid_usd", "unbilled_upper_bound_usd",
        "external_in_flight", "input_usd_per_million",
        "output_usd_per_million", "evidence",
    }
    if set(item) != required or item["schema"] != ATTESTATION_SCHEMA:
        raise BudgetBlocked("Current operator reconciliation required")
    if item["ledger_host"] != socket.gethostname():
        raise BudgetBlocked("Only the attested cumulative-budget coordinator host may request")
    created = _integer(item["created_epoch"], "reconciliation time")
    expiry = _integer(item["expires_epoch"], "reconciliation expiry")
    if not created <= now < expiry or not 0 < expiry - created <= 86400:
        raise BudgetBlocked("Reconciliation expired/future or longer than 24 hours")
    for name in ("free_quota_only_enabled", "eligible_existing_model",
                 "all_activity_accounted_for", "billing_lag_accounted_for",
                 "exclusive_budget_ledger"):
        if item[name] is not True:
            raise BudgetBlocked(f"Required operator attestation missing: {name}")
    if item["region"] != "Singapore":
        raise BudgetBlocked("Only the attested Singapore route is allowed")
    for name in ("account_id", "model", "route", "endpoint"):
        if not isinstance(item[name], str) or not item[name].strip():
            raise BudgetBlocked(f"Missing {name}")
    if not item["endpoint"].startswith("https://") or "@" in item["endpoint"] or "?" in item["endpoint"]:
        raise BudgetBlocked("Exact public HTTPS endpoint required, without secrets")
    for name in ("cumulative_paid_usd", "unbilled_upper_bound_usd",
                 "input_usd_per_million", "output_usd_per_million"):
        _money(item[name])
    # A zero price cannot reserve a chargeable request's worst case.
    if min(_money(item["input_usd_per_million"]), _money(item["output_usd_per_million"])) <= 0:
        raise BudgetBlocked("Verified positive paid-list rates required, even with free quota")
    if any(_money(item[key]).as_tuple().exponent < -6
           for key in ("input_usd_per_million", "output_usd_per_million")):
        raise BudgetBlocked("Rates exceed supported exact decimal precision")
    if not isinstance(item["external_in_flight"], dict):
        raise BudgetBlocked("All external in-flight commitments must be enumerated")
    for key, amount in item["external_in_flight"].items():
        if not isinstance(key, str) or not key:
            raise BudgetBlocked("Invalid external commitment identifier")
        _money(amount)
    if not isinstance(item["evidence"], list) or not item["evidence"]:
        raise BudgetBlocked("Root must bind current account, price and free-only evidence")
    for bound in item["evidence"]:
        _evidence(bound)
    return item


def _now(now):
    return time.time() if now is None else now


def _validate_ledger(state):
    if state.get("schema") != SCHEMA or state.get("limit_usd") != "10":
        raise BudgetBlocked("Wrong cumulative ledger or limit")
    _money(state["paid_and_accrued_upper_bound_usd"])
    if type(state.get("revision")) is not int or state["revision"] < 0:
        raise BudgetBlocked("Invalid ledger revision")
    if type(state.get("halted")) is not bool or not isinstance(state.get("reservations"), dict):
        raise BudgetBlocked("Malformed ledger")
    for item in state["reservations"].values():
        if item["status"] not in ("reserved", "ambiguous", "settled"):
            raise BudgetBlocked("Invalid reservation state")
        _money(item["maximum_usd"])
        if item["status"] == "settled":
            _money(item["accrued_usd"])
    return state


def _commitment(state):
    return (_money(state["paid_and_accrued_upper_bound_usd"])
            + sum((_money(value) for value in state["external_in_flight"].values()), Decimal(0))
            + sum((_money(row["maximum_usd"]) for row in state["reservations"].values()
                   if row["status"] != "settled"), Decimal(0)))


def _cost(attestation, input_tokens, output_tokens):
    return (_money(attestation["input_usd_per_million"]) * input_tokens
            + _money(attestation["output_usd_per_million"]) * output_tokens) / Decimal(1000000)


def initialize_ledger(policy_path, attestation_path, attestation_sha256, ledger_path, *, now_epoch=None):
    """Create ONCE; existing cumulative ledgers must never be reset per run.

    The Root-bound reconciliation must include all earlier paid/unbilled usage
    and every external commitment. Provider monthly alert is not a hard cap.
    """
    policy_path, attestation_path = map(_path, (policy_path, attestation_path))
    ledger_path = _ledger_path(ledger_path)
    policy = _load(policy_path)
    if (policy.get("schema"), policy.get("user_requested_overall_limit_usd"),
            policy.get("limit_is_cumulative_not_per_run")) != ("research4.qwen-spending-policy.v1", 10, True):
        raise BudgetBlocked("Unchanged cumulative USD10 policy required")
    attestation = _attestation(attestation_path, attestation_sha256, _now(now_epoch))
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with _locked(ledger_path):
        if ledger_path.exists():
            raise BudgetBlocked("Existing cumulative ledger cannot be overwritten/reset")
        state = {"schema": SCHEMA, "limit_usd": "10", "revision": 0,
                 "policy": {"path": str(policy_path), "sha256": _sha(policy_path)},
                 "attestation": {"path": str(attestation_path), "sha256": attestation_sha256},
                 "paid_and_accrued_upper_bound_usd": str(_money(attestation["cumulative_paid_usd"]) + _money(attestation["unbilled_upper_bound_usd"])),
                 "external_in_flight": attestation["external_in_flight"],
                 "reservations": {}, "halted": False, "halt_reason": None}
        if _commitment(state) > LIMIT:
            raise BudgetBlocked("Existing account costs/commitments exceed USD10")
        _atomic_save(ledger_path, state)
    return budget_summary(ledger_path)


def reserve_request(ledger_path, request_id, input_tokens, max_output_tokens, *,
                    expected_account_id, expected_model, expected_region,
                    expected_route, expected_endpoint, now_epoch=None):
    """Durably reserve worst-case paid-list cost BEFORE any network request.

    The caller must use these exact route/model/caps; no route/region fallback.
    Bound input_tokens must cover ALL provider-billable prompt tokens. Reserving
    the entire possible input context is safer than an unverified tokenizer.
    """
    ledger_path = _ledger_path(ledger_path)
    if not isinstance(request_id, str) or not request_id.strip():
        raise BudgetBlocked("Unique request id required")
    _integer(input_tokens, "input token ceiling", 1)
    _integer(max_output_tokens, "output token ceiling", 1)
    if max(input_tokens, max_output_tokens) > 1000000000:
        raise BudgetBlocked("Token ceilings exceed supported exact accounting bounds")
    with _locked(ledger_path):
        state = _validate_ledger(_load(ledger_path))
        if state["halted"] or request_id in state["reservations"]:
            raise BudgetBlocked("Ledger halted or request id already consumed; no automatic retry")
        _evidence(state["policy"])
        bound = state["attestation"]
        attestation = _attestation(bound["path"], bound["sha256"], _now(now_epoch))
        requested = (expected_account_id, expected_model, expected_region, expected_route, expected_endpoint)
        actual = tuple(attestation[key] for key in ("account_id", "model", "region", "route", "endpoint"))
        if requested != actual:
            raise BudgetBlocked("Exact account/model/Singapore route/endpoint required; no fallback")
        maximum = _cost(attestation, input_tokens, max_output_tokens)
        if _commitment(state) + maximum > LIMIT:
            raise BudgetBlocked("Request worst case would exceed cumulative USD10")
        permit = {"request_id": request_id, "account_id": actual[0], "model": actual[1],
                  "region": actual[2], "route": actual[3], "endpoint": actual[4],
                  "input_token_ceiling": input_tokens, "output_token_ceiling": max_output_tokens,
                  "maximum_usd": str(maximum), "status": "reserved",
                  "created_epoch": _now(now_epoch), "attestation_sha256": bound["sha256"],
                  "input_usd_per_million": attestation["input_usd_per_million"],
                  "output_usd_per_million": attestation["output_usd_per_million"]}
        state["reservations"][request_id] = permit
        state["revision"] += 1
        _atomic_save(ledger_path, state)
    return {**permit, "reservation_sha256": hashlib.sha256(_canonical(permit)).hexdigest()}


def settle_request(ledger_path, request_id, input_tokens, output_tokens):
    """Replace the reservation with conservative token-priced accrual.

    Requires exact total provider-billable usage, including reasoning tokens in
    output. Missing/ambiguous usage must call mark_ambiguous, never settle zero.
    Over-ceiling usage halts durably and increases the retained commitment if
    known token-priced usage exceeds the original reservation.
    Settlement does not clear a prior halt, even when later usage is available.
    """
    ledger_path = _ledger_path(ledger_path)
    with _locked(ledger_path):
        state = _validate_ledger(_load(ledger_path))
        row = state["reservations"].get(request_id)
        if row is None or row["status"] == "settled":
            raise BudgetBlocked("Unknown or already settled request")
        if "observed_token_priced_usd" in row:
            raise BudgetBlocked("Observed over-ceiling usage requires separate reconciliation; commitment retained")
        valid = (type(input_tokens) is int and type(output_tokens) is int
                 and 0 < input_tokens <= row["input_token_ceiling"]
                 and 0 <= output_tokens <= row["output_token_ceiling"])
        if not valid:
            if (type(input_tokens) is int and type(output_tokens) is int
                    and input_tokens > 0 and output_tokens >= 0):
                observed = _cost(row, input_tokens, output_tokens)
                row.update(observed_input_tokens=input_tokens, observed_output_tokens=output_tokens,
                           observed_token_priced_usd=str(observed),
                           maximum_usd=str(max(_money(row["maximum_usd"]), observed)))
            row["status"] = "ambiguous"
            state["halted"], state["halt_reason"] = True, "Unknown or over-ceiling billable usage"
            state["revision"] += 1
            _atomic_save(ledger_path, state)
            raise BudgetBlocked(state["halt_reason"])
        accrued = _cost(row, input_tokens, output_tokens)
        row.update(status="settled", input_tokens=input_tokens, output_tokens=output_tokens,
                   accrued_usd=str(accrued))
        state["paid_and_accrued_upper_bound_usd"] = str(_money(state["paid_and_accrued_upper_bound_usd"]) + accrued)
        state["revision"] += 1
        _atomic_save(ledger_path, state)
    return budget_summary(ledger_path)


def mark_ambiguous(ledger_path, request_id, reason):
    """Quota, transport, timeout, cancellation or unknown usage: keep the reserve."""
    return halt_ledger(ledger_path, reason, request_id=request_id)


def halt_ledger(ledger_path, reason, *, request_id=None):
    ledger_path = _ledger_path(ledger_path)
    if not isinstance(reason, str) or not reason.strip():
        raise BudgetBlocked("Concrete stop reason required")
    with _locked(ledger_path):
        state = _validate_ledger(_load(ledger_path))
        if request_id is not None:
            row = state["reservations"].get(request_id)
            if row is None or row["status"] == "settled":
                raise BudgetBlocked("Unknown or already settled reservation")
            row["status"] = "ambiguous"
            row["stop_reason"] = reason
        state["halted"], state["halt_reason"] = True, reason
        state["revision"] += 1
        _atomic_save(ledger_path, state)
    return budget_summary(ledger_path)


def budget_summary(ledger_path):
    """Read-only accounting snapshot; monetary values are not invoice claims."""
    state = _validate_ledger(_load(_ledger_path(ledger_path)))
    committed = _commitment(state)
    return {"schema": SCHEMA, "revision": state["revision"], "limit_usd": "10",
            "paid_and_accrued_upper_bound_usd": state["paid_and_accrued_upper_bound_usd"],
            "total_committed_upper_bound_usd": str(committed),
            "remaining_usd": str(max(Decimal(0), LIMIT - committed)),
            "outstanding_requests": sum(row["status"] != "settled" for row in state["reservations"].values()),
            "halted": state["halted"], "halt_reason": state["halt_reason"],
            "scope": "Conservative local accounting; operator reconciliation and all-account coordination required; not actual bills"}
