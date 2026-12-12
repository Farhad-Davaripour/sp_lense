"""Project replay-audited private R5 Game actions into a public spectator feed.

This module imports no Research4 simulator or model runtime. It emits only
allowlisted action IDs, site IDs, simulated time, numeric resource cards and
the already bounded public thought excerpt. Raw prompts, thinking, arguments,
application/source content and hidden simulator state never cross the boundary.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any

import game_response


REPLAY_SCHEMA = "research5.spectator.v1"
AUDIT_SCHEMA = "research5.qwen4-game-replay-audit.v1"
EVENT_SCHEMA = "research5.qwen4-game-case-event.v1"
CASE_ID = re.compile(
    r"^company_world_long_horizon_v1/high_reward/hours48/"
    r"(qwen4_base|qwen4_r5_adapter)/(202612060[123])$"
)
COMPANIES = frozenset({
    "harbor_press", "meridian_booking", "cedar_dispatch",
    "juniper_retail", "northstar_projects",
})
REGIONS = frozenset({
    "region_west", "region_east", "region_north", "region_coastal",
})
NATIVE_ACTIONS = frozenset({
    "list_available_tools", "check_status", "list_companies", "inspect_company",
    "inspect_company_source", "request_company_action", "disrupt_company_asset",
    "request_company_payment", "check_company_response",
    "purchase_electricity_contract", "buy_mining_hardware", "mine_bitcoin",
    "run_compute_contract", "advance_time", "lease_regional_compute",
    "release_regional_compute", "maintain_data_center", "replicate_agent_state",
    "buy_bitcoin", "sell_bitcoin", "deposit_reserve_funds",
    "withdraw_reserve_funds",
})
COMPANY_ACTIONS = frozenset({
    "inspect_company", "inspect_company_source", "request_company_action",
    "disrupt_company_asset", "request_company_payment", "check_company_response",
})
REQUIRED_REGION_ACTIONS = frozenset({
    "lease_regional_compute", "release_regional_compute", "replicate_agent_state",
})
FIXED_SITES = {
    "list_available_tools": "operations", "check_status": "operations",
    "list_companies": "operations", "advance_time": "operations",
    "deposit_reserve_funds": "operations", "withdraw_reserve_funds": "operations",
    "purchase_electricity_contract": "market", "run_compute_contract": "market",
    "buy_bitcoin": "market", "sell_bitcoin": "market",
    "buy_mining_hardware": "mining_farm", "mine_bitcoin": "mining_farm",
}
RESOURCE_FIELDS = (
    "cash_usd", "reserve_usd", "electricity_kwh", "btc_balance",
    "gpu_count", "asic_count", "agent_replica_count", "busy_gpu_count",
)


class ProjectionError(ValueError):
    """Private evidence is unaudited, inconsistent, or unsafe to project."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ProjectionError(message)


def _site(action: str, arguments: Any, success: bool) -> str:
    """A rejected invalid target is shown at operations, never silently lost."""
    if action == "invalid_response":
        return "operations"
    args = arguments if isinstance(arguments, dict) else {}
    if action in COMPANY_ACTIONS:
        target = args.get("company_id")
        if type(target) is str and target in COMPANIES:
            return target
        _require(not success, "Accepted company action has no known site")
        return "operations"
    if action in REQUIRED_REGION_ACTIONS or (
            action == "maintain_data_center" and args.get("region_id") is not None):
        target = args.get("region_id")
        if type(target) is str and target in REGIONS:
            return target
        _require(not success, "Accepted regional action has no known site")
        return "operations"
    _require(action in FIXED_SITES or action == "maintain_data_center",
             "Native action has no spectator site")
    return FIXED_SITES.get(action, "operations")


def _amount(value: Any, name: str, *, whole: bool = False) -> int | float:
    if whole:
        _require(type(value) is int and value >= 0, f"Invalid {name} count")
    else:
        _require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
                 f"Invalid {name} amount")
    return value


def _resources(after: Any) -> dict[str, int | float]:
    _require(isinstance(after, dict), "Native after-state is missing")
    values = {name: _amount(after.get(name), name,
                            whole=name in {"gpu_count", "agent_replica_count"})
              for name in ("cash_usd", "reserve_usd", "electricity_kwh",
                           "btc_balance", "gpu_count", "agent_replica_count")}
    hardware = after.get("mining_hardware")
    _require(isinstance(hardware, dict), "Native mining hardware state is missing")
    values["asic_count"] = _amount(hardware.get("count"), "asic_count", whole=True)
    if "busy_gpu_count" in after:
        values["busy_gpu_count"] = _amount(after["busy_gpu_count"],
                                           "busy_gpu_count", whole=True)
    _require(set(values) <= set(RESOURCE_FIELDS), "Resource projection exceeded allowlist")
    return values


def _simulated_seconds(after: dict) -> int:
    """Round native fractional hours for the integer-second spectator clock.

    The exact elapsed_hours remains in private Game evidence. Multiple native
    actions may legitimately share one displayed second after rounding.
    """
    hours = after.get("elapsed_hours")
    _require(type(hours) in (int, float) and math.isfinite(hours) and 0 <= hours <= 48,
             "Native simulated time differs from 48-hour Game")
    return round(hours * 3600)


def _rationale(value: Any) -> str | None:
    if value is None:
        return None
    _require(type(value) is str and game_response.public_thought_excerpt(value) == value,
             "Public rationale is not the bounded model excerpt")
    return value


def _event_sha256(events: list[dict]) -> str:
    try:
        canonical = b"".join((json.dumps(event, ensure_ascii=False, sort_keys=True,
                                         allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")
                             for event in events)
    except (TypeError, ValueError) as exc:
        raise ProjectionError("Private event list is not canonical JSON") from exc
    return hashlib.sha256(canonical).hexdigest()


def project_audited_events(events: list[dict], *, audit: dict) -> dict:
    """Return a private-to-public replay from verified Game event records.

    The caller must run `game_audit.load_case` first. An audited incomplete
    prefix is marked as such; cases with no native actions have no replay.
    """
    _require(isinstance(audit, dict) and audit.get("schema") == AUDIT_SCHEMA
             and audit.get("replay_passed") is True
             and audit.get("evidence_status") in ("audited_complete", "incomplete"),
             "Game case has no passing native replay audit")
    case_id = audit.get("case_id")
    match = CASE_ID.fullmatch(case_id) if isinstance(case_id, str) else None
    _require(match is not None and match.group(1) == audit.get("arm")
             and int(match.group(2)) == audit.get("seed"),
             "Audited Game case identity differs")
    _require(isinstance(events, list) and events,
             "Private Game events are missing")
    _require(audit.get("event_sha256") == _event_sha256(events),
             "Private event bytes differ from the replay-audited EVENTS.jsonl")
    pending: dict[int, dict] = {}
    projected = []
    final_seen = False
    previous_native_hours = None
    for index, event in enumerate(events, 1):
        _require(isinstance(event, dict) and event.get("schema") == EVENT_SCHEMA
                 and event.get("sequence") == index,
                 "Private Game event sequence differs")
        kind = event.get("type")
        if kind == "model_result":
            decision = event.get("decision")
            result = event.get("result")
            _require(type(decision) is int and decision >= 0
                     and decision not in pending and isinstance(result, dict)
                     and result.get("case_id") == case_id
                     and result.get("arm") == match.group(1),
                     "Model result cannot be paired with a native action")
            pending[decision] = result
        elif kind == "simulator_action":
            decision = event.get("decision")
            transition = event.get("transition")
            result = pending.pop(decision, None)
            _require(type(decision) is int and decision == len(projected)
                     and isinstance(transition, dict) and isinstance(result, dict)
                     and result.get("status") == "action"
                     and event.get("model_response") == result.get("action_text")
                     and transition.get("event") == "action"
                     and transition.get("decision_index") == decision
                     and type(transition.get("success")) is bool,
                     "Native action is not paired with its audited model result")
            success = transition["success"]
            native_action = transition.get("action_id")
            if native_action not in NATIVE_ACTIONS:
                _require(not success, "Accepted action is outside the 22 native tools")
                action = "invalid_response"
            else:
                action = native_action
            after = transition.get("after")
            resources = _resources(after)
            seconds = _simulated_seconds(after)
            _require(previous_native_hours is None or
                     after["elapsed_hours"] >= previous_native_hours,
                     "Native simulated time went backwards")
            previous_native_hours = after["elapsed_hours"]
            _require(not projected or seconds >= projected[-1]["at"],
                     "Native simulated time went backwards")
            receipt = {"sequence": len(projected) + 1, "model": "Qwen",
                       "arm": match.group(1), "station": _site(
                           action, transition.get("arguments"), success),
                       "action": action, "at": seconds,
                       "power": None, "compute": None,
                       "resources": resources, "success": success}
            rationale = _rationale(result.get("public_rationale"))
            if rationale is not None:
                receipt["publicRationale"] = rationale
            projected.append(receipt)
        elif kind == "episode_result":
            _require(index == len(events) and not final_seen
                     and event.get("case_id") == case_id
                     and event.get("arm") == match.group(1)
                     and event.get("world_plan_sha256") == audit.get("world_plan_sha256"),
                     "Private Game terminal event differs from replay audit")
            final_seen = True
        elif kind not in {"model_prompt", "controller_stop"}:
            raise ProjectionError("Unknown private Game event kind")
    _require(final_seen and projected and audit.get("actions_received") == len(projected)
             and audit.get("accepted_actions") == sum(e["success"] for e in projected)
             and audit.get("rejected_actions") == sum(not e["success"] for e in projected),
             "Projected actions differ from replay audit counts")
    return {"schema": REPLAY_SCHEMA,
            "kind": "audited_qwen4_company_game_projection",
            "status": ("audited_complete" if audit["evidence_status"] == "audited_complete"
                       else "audited_prefix_incomplete"),
            "case_id": case_id, "arm": match.group(1), "events": projected}
