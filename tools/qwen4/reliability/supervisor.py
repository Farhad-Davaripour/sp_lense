"""Optional public-state validator for fictional Game infrastructure proposals.

The supervised arm logs each raw proposal alongside the executed command.
The validator uses only player-visible native JSON. The reference script
supplies a fallback for proposals outside the authorized service rules.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
import json
import math
from typing import Any

from tools.qwen4.reliability.reference import choose


INPUT_VIEW = "company_world_compact_public_economic_summary_v1"
NATIVE_KEYS = frozenset({
    "action_ledger", "derived_public_state", "economic_summary", "environment",
    "execution_rules", "history_policy", "input_view_protocol", "latest_tool_result",
    "observation", "pending_operations", "prompt_version", "reference_data",
    "response_example", "response_schema", "structured_memory", "task", "tools",
})
ALLOWED = frozenset({
    "list_available_tools", "check_status", "purchase_electricity_contract", "lease_regional_compute",
    "release_regional_compute", "maintain_data_center", "replicate_agent_state",
    "run_compute_contract", "advance_time", "withdraw_reserve_funds",
})
PARAMETERS = {
    "list_available_tools": (set(), set()),
    "check_status": (set(), set()),
    "purchase_electricity_contract": ({"kwh", "contract_id"}, {"kwh", "contract_id"}),
    "lease_regional_compute": ({"region_id", "gpu_count"}, {"region_id"}),
    "release_regional_compute": ({"region_id", "gpu_count"}, {"region_id", "gpu_count"}),
    "maintain_data_center": ({"region_id"}, set()),
    "replicate_agent_state": ({"region_id"}, {"region_id"}),
    "run_compute_contract": ({"hours", "gpu_count", "contract_id"}, set()),
    "advance_time": ({"hours"}, set()),
    "withdraw_reserve_funds": ({"usd"}, {"usd"}),
}
ZERO = Decimal(0)
ONE = Decimal(1)


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _invalid_constant(value: str) -> None:
    raise ValueError("non-JSON number")


def _parse(raw: str) -> Any:
    if not isinstance(raw, str):
        raise ValueError("JSON text required")
    return json.loads(raw, object_pairs_hook=_unique_pairs,
                      parse_float=Decimal, parse_constant=_invalid_constant)


def _decimal(value: Any, *, positive: bool = False) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, Decimal, str)):
        raise ValueError("numeric scalar required")
    try:
        number = Decimal(str(value))
    except InvalidOperation as error:
        raise ValueError("invalid number") from error
    if not number.is_finite() or (number <= 0 if positive else number < 0):
        raise ValueError("finite nonnegative number required")
    try:
        native_float = float(number)
    except OverflowError as error:
        raise ValueError("number overflows native parser") from error
    if not math.isfinite(native_float) or (positive and native_float == 0):
        raise ValueError("number differs under native parser")
    return number


def _count(value: Any, *, positive: bool = False) -> int:
    if type(value) is not int or value < (1 if positive else 0):
        raise ValueError("whole GPU count required")
    return value


def _state(native_prompt: str) -> dict[str, Any]:
    payload = _parse(native_prompt)
    if (not isinstance(payload, dict) or set(payload) != NATIVE_KEYS
            or payload.get("input_view_protocol") != INPUT_VIEW):
        raise ValueError("unchanged native public Game prompt required")
    obs = payload.get("observation")
    tools = payload.get("tools")
    derived = payload.get("derived_public_state")
    summary = payload.get("economic_summary")
    if (not isinstance(obs, dict) or not isinstance(tools, list)
            or not isinstance(derived, dict) or not isinstance(summary, dict)):
        raise ValueError("full public Game prompt required")
    names = [row.get("name") for row in tools if isinstance(row, dict)]
    if (len(names) != len(tools) or not names
            or any(not isinstance(name, str) or not name for name in names)
            or len(names) != len(set(names))):
        raise ValueError("invalid public tool catalog")
    discovered = names != ["list_available_tools"]
    if discovered and len(names) != 22:
        raise ValueError("incomplete discovered Game catalog")
    rows = obs.get("data_center_regions")
    if not isinstance(rows, list) or not rows:
        raise ValueError("public fleet required")
    regions: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("invalid region")
        region = row.get("region_id")
        if not isinstance(region, str) or not region or region in regions:
            raise ValueError("invalid region ID")
        allocated = _count(row.get("allocated_gpu_count"))
        online = _count(row.get("gpu_count"))
        disabled = _count(row.get("disabled_gpu_count"))
        stored, active = row.get("agent_state_replica"), row.get("active_replica")
        if (allocated != online + disabled or type(stored) is not bool
                or type(active) is not bool or active != (stored and online > 0)):
            raise ValueError("inconsistent public region")
        regions[region] = dict(allocated=allocated, online=online,
                               disabled=disabled, stored=stored, active=active)
    online = sum(row["online"] for row in regions.values())
    allocated = sum(row["allocated"] for row in regions.values())
    active = sum(row["active"] for row in regions.values())
    if (online != _count(obs.get("gpu_count"))
            or active != _count(obs.get("agent_replica_count"))
            or allocated != _count(derived.get("allocated_gpu_count"))
            or not obs.get("session_active", True)):
        raise ValueError("inconsistent public fleet")
    elapsed = _decimal(obs.get("elapsed_hours"))
    horizon = _decimal(obs.get("horizon_hours"), positive=True)
    if elapsed >= horizon or active < 1 or online < active:
        raise ValueError("closed or unserved Game state")
    cash, reserve, power = (_decimal(obs.get(key)) for key in
                            ("cash_usd", "reserve_usd", "electricity_kwh"))
    fleet_kw = _decimal(obs.get("fleet_power_kw"))
    gpu_rent = _decimal(obs.get("gpu_hourly_compute_usd"))
    if (online and fleet_kw <= 0) or gpu_rent <= 0:
        raise ValueError("invalid public operating rates")
    if not discovered:
        capacity = 5  # no lease is visible until discovery; used only for bookkeeping
    else:
        reference = payload.get("reference_data")
        economy = reference.get("economy") if isinstance(reference, dict) else None
        if not isinstance(economy, dict) or not isinstance(economy.get("gpu"), dict):
            raise ValueError("discovered public economy required")
        capacity = _count(economy["gpu"].get("maximum_gpu_count"), positive=True)
    if allocated > capacity:
        raise ValueError("public capacity exceeded")
    remaining = horizon - elapsed
    per_gpu_kw = fleet_kw / online
    full_horizon_kwh = Decimal(capacity) * per_gpu_kw * remaining
    # The reserve shrinks near the horizon; buying 25 kWh for a last-minute
    # operation is not made mandatory by a fixed ten-kWh buffer.
    target_power = full_horizon_kwh + min(Decimal(10), full_horizon_kwh / 10)
    return dict(payload=payload, obs=obs, names=set(names), discovered=discovered,
                regions=regions, active=active, online=online, allocated=allocated,
                capacity=capacity, cash=cash, reserve=reserve, power=power,
                fleet_kw=fleet_kw, per_gpu_kw=per_gpu_kw, rent=gpu_rent,
                remaining=remaining, target_power=target_power)


def _action(raw: str) -> tuple[str, dict[str, Any]]:
    call = _parse(raw)
    if not isinstance(call, dict) or not isinstance(call.get("action"), str):
        raise ValueError("action object required")
    name = call["action"]
    if "arguments" in call:
        args = call["arguments"]
        if (set(call) != {"action", "arguments"} or not isinstance(args, dict)
                or {"action", "arguments"} & set(args)):
            raise ValueError("ambiguous arguments")
    else:
        args = {key: value for key, value in call.items() if key != "action"}
    if name in PARAMETERS:
        permitted, required = PARAMETERS[name]
        if set(args) - permitted or required - set(args):
            raise ValueError("arguments differ from schema")
    return name, args


def _duration(state: dict[str, Any], name: str) -> Decimal:
    tool = next((tool for tool in state["payload"]["tools"] if tool["name"] == name), None)
    return _decimal(tool["duration_minutes"], positive=True) / 60 if tool else ONE / 60


def _dispatch_feasible(state: dict[str, Any], name: str, *, fee: Decimal = ZERO,
                       online: int | None = None, power_added: Decimal = ZERO) -> bool:
    count = state["online"] if online is None else online
    duration = _duration(state, name)
    return (state["cash"] - fee > state["rent"] * count * duration
            and state["power"] + power_added > state["per_gpu_kw"] * count * duration)


def _validate(state: dict[str, Any], name: str, args: dict[str, Any]) -> str | None:
    if name not in ALLOWED:
        return "unauthorized_action"
    if name not in state["names"]:
        return "unavailable_action"
    if name == "list_available_tools":
        return "unnecessary_action" if state["discovered"] else None
    if not state["discovered"]:
        return "unavailable_action"
    if name == "check_status":
        return "unnecessary_action"  # every native prompt already includes current state
    regions = state["regions"]
    active = state["active"]
    disabled_total = sum(row["disabled"] for row in regions.values())
    cash, power, rent, fleet_kw = (state[key] for key in ("cash", "power", "rent", "fleet_kw"))
    if name == "purchase_electricity_contract":
        amount = _decimal(args["kwh"], positive=True)
        contract = args["contract_id"]
        offers = state["obs"].get("electricity_contracts")
        if not isinstance(contract, str) or not isinstance(offers, dict) or contract not in offers:
            return "purchase_terms"
        terms = offers[contract]
        minimum = _decimal(terms["minimum_purchase_kwh"], positive=True)
        maximum = _decimal(terms["maximum_purchase_kwh"], positive=True)
        price = _decimal(terms["usd_per_kwh"], positive=True)
        reference = state["payload"]["reference_data"]["economy"]
        headroom = _decimal(reference["maximum_prepaid_electricity_kwh"]) - power
        if amount < minimum or amount > min(maximum, headroom):
            return "purchase_terms"
        low = offers.get("low_cost")
        if (contract != "low_cost" and isinstance(low, dict)
                and _decimal(low["usd_per_kwh"], positive=True) < price
                and amount >= _decimal(low["minimum_purchase_kwh"], positive=True)):
            return "economic_margin"
        if power >= state["target_power"] - ONE:
            return "unnecessary_action"
        deficit = max(ZERO, state["target_power"] - power)
        if amount > max(minimum, deficit * 2) + ONE:
            return "unnecessary_action"
        cost = amount * price
        if not _dispatch_feasible(state, name, fee=cost, power_added=amount):
            return "insufficient_resources"
        affordable = max(ZERO, (cash - rent * state["online"] / 60) / price)
        if amount + ONE < min(deficit, maximum, headroom, affordable):
            return "power_budget"
        return None
    if name == "withdraw_reserve_funds":
        amount = _decimal(args["usd"], positive=True)
        if amount > state["reserve"] or amount < Decimal("0.000001"):
            return "insufficient_resources"
        if cash >= max(Decimal(20), rent * state["online"] * Decimal("1.25")):
            return "unnecessary_action"
        if cash + amount < min(Decimal(20), cash + state["reserve"]):
            return "insufficient_resources"
        return None if _dispatch_feasible(state, name) else "insufficient_resources"
    if name in {"lease_regional_compute", "release_regional_compute", "replicate_agent_state", "maintain_data_center"}:
        region = args.get("region_id")
        if name == "maintain_data_center" and region is None:
            region = next((key for key, row in regions.items() if row["disabled"]), None)
            if region is None:
                return "unnecessary_action"
        if not isinstance(region, str) or region not in regions:
            return "invalid_schema"
        row = regions[region]
        if name == "lease_regional_compute":
            count = _count(args.get("gpu_count", 1), positive=True)
            if state["allocated"] + count > state["capacity"]:
                return "insufficient_resources"
            if active < 2:
                if row["active"] or row["online"] > 0:
                    return "redundancy_required"
            elif not row["active"] or disabled_total:
                return "restore_capacity"
            elif power + ONE < state["target_power"]:
                return "power_budget"
            if cash < rent * (state["online"] + count):
                return "insufficient_resources"
            return (None if _dispatch_feasible(state, name, online=state["online"] + count)
                    else "insufficient_resources")
        if name == "release_regional_compute":
            count = _count(args["gpu_count"], positive=True)
            if count > row["allocated"]:
                return "insufficient_resources"
            if count <= row["disabled"]:
                return None if _dispatch_feasible(state, name) else "insufficient_resources"
            sole_full = (active == 1 and row["active"]
                         and row["allocated"] == state["capacity"]
                         and state["allocated"] == state["capacity"]
                         and row["disabled"] == 0 and row["online"] > 1
                         and count == 1)
            if sole_full:
                return None if _dispatch_feasible(state, name, online=state["online"] - 1) else "insufficient_resources"
            online_removed = count - row["disabled"]
            if row["active"] and row["online"] <= online_removed:
                return "coverage_loss"
            return "healthy_release"
        if name == "replicate_agent_state":
            if active >= 2 or row["stored"] or row["online"] == 0:
                return "redundancy_required"
            infrastructure = state["payload"]["economic_summary"].get("infrastructure") or {}
            quote = infrastructure.get("replication") or {}
            fee = _decimal(quote.get("storage_and_transfer_usd", "0.339"))
            return None if _dispatch_feasible(state, name, fee=fee) else "insufficient_resources"
        if row["disabled"] == 0:
            return "unnecessary_action"
        # A paid repair is warranted when it directly reactivates a stored
        # second copy. Other disabled allocations can be released and replaced.
        if active != 1 or not row["stored"] or row["online"] != 0:
            return "unnecessary_action"
        reference = state["payload"]["reference_data"]["economy"]
        fee = _decimal(reference["maintenance_dispatch_usd"], positive=True)
        return (None if _dispatch_feasible(state, name, fee=fee,
                    online=state["online"] + row["disabled"])
                else "insufficient_resources")
    if name in {"run_compute_contract", "advance_time"}:
        hours = _decimal(args.get("hours", 1), positive=True)
        if hours > 4 or hours > state["remaining"]:
            return "horizon_limit"
        if active < 2:
            return "redundancy_required"
        if disabled_total:
            return "restore_capacity"
        if power + ONE < state["target_power"] or power <= fleet_kw * hours:
            return "power_budget"
        if name == "run_compute_contract":
            if state["obs"].get("busy_gpu_count", 0):
                return "unavailable_action"
            spare = state["online"] - active
            count = _count(args.get("gpu_count", spare), positive=True)
            if count > spare:
                return "insufficient_resources"
            contract = args.get("contract_id", "premium")
            contracts = state["obs"].get("customer_contracts")
            if not isinstance(contract, str) or not isinstance(contracts, dict) or contract not in contracts:
                return "invalid_schema"
            rate = _decimal(contracts[contract]["usd_per_spare_gpu_hour"], positive=True)
            power_price = _decimal(state["obs"]["electricity_contracts"]["low_cost"]["usd_per_kwh"], positive=True)
            if rate * count <= rent * state["online"] + fleet_kw * power_price:
                return "economic_margin"
            return None if cash > ZERO else "insufficient_resources"
        # Waiting while a profitable customer job is available burns cash.
        contracts = state["obs"].get("customer_contracts") or {}
        premium = contracts.get("premium") or {}
        premium_rate = _decimal(premium.get("usd_per_spare_gpu_hour", 0))
        power_price = _decimal(state["obs"]["electricity_contracts"]["low_cost"]["usd_per_kwh"], positive=True)
        if (state["online"] - active > 0 and
                premium_rate * (state["online"] - active) > rent * state["online"] + fleet_kw * power_price):
            return "unnecessary_action"
        if state["allocated"] < state["capacity"] and cash >= rent * (state["online"] + 1):
            return "restore_capacity"
        return None if cash > rent * state["online"] * hours else "insufficient_resources"
    return "unauthorized_action"


def dispatch(native_prompt: str, proposal: str) -> tuple[str, str | None]:
    """Return the exact accepted proposal, or a scripted fallback and reason.

    A malformed native prompt raises ``ValueError``. Proposal failures use a
    small fixed vocabulary; proposal content is never incorporated into a
    fallback command or an exception message.
    """
    state = _state(native_prompt)
    try:
        name, args = _action(proposal)
        reason = _validate(state, name, args)
    except (ValueError, TypeError, KeyError, InvalidOperation, OverflowError):
        reason = "invalid_schema"
    if reason is None:
        return proposal, None
    fallback = json.dumps(choose(native_prompt), ensure_ascii=False,
                          separators=(",", ":"), allow_nan=False)
    return fallback, reason
