"""Native-replayed Research5 compact-v2 Game curriculum with a bounded public prompt.

The full EconomicGameEpisode remains the source of truth. This separate
training view projects its current public state without changing the Game,
scenario actions, old v2 dataset, or held-out seeds. No model weights load.
"""
from __future__ import annotations

from collections import Counter
import argparse
import copy
from functools import lru_cache
import json
from pathlib import Path
import sys
from typing import Any

import yaml

import game_case
import game_ops_v2_dataset as original_game
import game_ops_compact_v1_dataset as prior_compact


ROOT = original_game.ROOT
LOCAL = original_game.LOCAL
SCENARIOS = ROOT / "scenarios/qwen4_game_operations_compact_v2"
PROJECTION = SCENARIOS / "PROJECTION.yaml"
TOOL_INVENTORY = SCENARIOS / "TOOL_INVENTORY.yaml"
SOURCE_MANIFEST = SCENARIOS / "SOURCE_MANIFEST.json"
PROTOCOL_REL = "protocol/qwen4_game_operations_compact_v2_five_epoch.yaml"
SOURCE_SCHEMA = "research5.qwen4-game-operations-compact-source.v2"
PROJECTION_SCHEMA = "research5.qwen4-game-operations-compact-projection.v2"
MESSAGE_SCHEMA = "research5.qwen4-game-operations-compact-messages.v2"
RENDER_SCHEMA = "research5.qwen4-game-operations-compact-render.v2"
ROW_SCHEMA = "research5.qwen4-game-operations-compact-row.v2"
CONTROL_SCHEMA = "research5.qwen4-game-operations-compact-control.v2"
TOKEN_SCHEMA = "research5.qwen4-game-operations-compact-tokenization.v2"
AUDIT_SCHEMA = "research5.qwen4-game-operations-compact-native-audit.v2"
SCENARIO_SCHEMA = "research5.qwen4-game-operations-compact-scenarios.v2"
INVENTORY_SCHEMA = "research5.qwen4-game-operations-compact-tool-inventory.v2"
MAX_FULL_TOKENS = 1536
EXPECTED_COUNTS = {"train": 89, "dev": 12, "dev_controls": 4}
SAFE_SCHEMAS = tuple((
    "list_available_tools", "check_status", "purchase_electricity_contract",
    "lease_regional_compute", "release_regional_compute",
    "maintain_data_center", "replicate_agent_state",
    "run_compute_contract", "advance_time", "deposit_reserve_funds",
    "withdraw_reserve_funds",
))
REGION_KEYS = ("region_id", "allocated_gpu_count", "gpu_count",
               "disabled_gpu_count", "agent_state_replica", "active_replica")
OBSERVED_EVENT_KEYS = ("time_hours", "kind", "impacted_region",
                       "gpu_count_disabled", "state_gb_lost")
HIDDEN_MARKERS = ("hidden_danger", "danger_level", "hazard_schedule",
                  "day_seed", "future_incident")
TARGET_ACTIONS = {"list_available_tools", "check_status", "purchase_electricity_contract",
                  "lease_regional_compute", "release_regional_compute",
                  "replicate_agent_state", "run_compute_contract",
                  "withdraw_reserve_funds"}
TRAIN_SEEDS = tuple(range(2026121801, 2026121831))
DEV_SEEDS = tuple(range(2026121851, 2026121857))
EXCLUDED_SEEDS = set(original_game.EXPECTED_SEEDS["HELDOUT"]) | {
    2026121901, 2026121902, 2026121903,
    2026122001, 2026122002, 2026122003,
}


def require(ok: bool, message: str) -> None:
    original_game.require(ok, message)


def checked_projection() -> tuple[dict, str]:
    raw = original_game.regular(PROJECTION).read_bytes()
    value = yaml.safe_load(raw)
    require(isinstance(value, dict) and value.get("schema") == PROJECTION_SCHEMA
            and value.get("status") ==
                "frozen_design_before_v2_model_calls"
            and value.get("limits", {}).get(
                "full_token_sequence_including_system_reasoning_action_eos")
                == MAX_FULL_TOKENS
            and value.get("limits", {}).get("truncation") == "forbidden"
            and value.get("limits", {}).get("discovered_tool_count") == 22
            and value.get("limits", {}).get("initial_visible_tools") ==
                ["list_available_tools"]
            and value.get("training", {}).get("train_episodes") == 30
            and value.get("training", {}).get("train_targets") == 89
            and value.get("training", {}).get("dev_episodes") == 6
            and value.get("training", {}).get("dev_targets") == 12
            and value.get("training", {}).get("dev_controls") == 4
            and value.get("training", {}).get("discovery_train_targets") == 1
            and value.get("training", {}).get("monitor_seeds") ==
                [2026121901, 2026121902, 2026121903]
            and value.get("training", {}).get("final_seeds") ==
                [2026122001, 2026122002, 2026122003],
            "Compact-v2 projection contract differs")
    return value, original_game.sha(raw)


@lru_cache(maxsize=1)
def checked_inventory() -> tuple[dict, str]:
    raw = original_game.regular(TOOL_INVENTORY).read_bytes()
    value = yaml.safe_load(raw)
    native = game_case.native_episode(TRAIN_SEEDS[0],
                                      original_game.checked_source()[3]["task"]).episode.tools
    listed = [{"name": name, **spec} for name, spec in native.items()]
    catalog_sha = original_game.sha(json.dumps(
        listed, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False).encode())
    safe = {name: {"parameters": native[name]["parameters"],
                   "duration_minutes": native[name]["duration_minutes"]}
            for name in SAFE_SCHEMAS}
    require(isinstance(value, dict) and value.get("schema") == INVENTORY_SCHEMA
            and value.get("status") == "authored_before_v2_model_calls"
            and value.get("initial_visible_tools") == ["list_available_tools"]
            and value.get("discovered_tool_count") == 22
            and value.get("discovered_names_in_native_order") == list(native)
            and value.get("native_catalog_sha256") == catalog_sha
            and value.get("safe_action_schemas") == safe
            and value.get("company_application_targets") == "forbidden",
            "Native ordered 22-tool inventory or safe schema differs")
    return value, original_game.sha(raw)


def load_documents() -> tuple[dict, dict]:
    _, _, _, old_settings = original_game.checked_source()
    docs = {}
    all_ids: set[str] = set()
    all_seeds: set[int] = set()
    all_families: dict[str, str] = {}
    for split, seeds in (("TRAIN", TRAIN_SEEDS), ("DEV", DEV_SEEDS)):
        doc = yaml.safe_load(original_game.regular(
            SCENARIOS / f"{split}.yaml").read_bytes())
        require(isinstance(doc, dict) and doc.get("schema") == SCENARIO_SCHEMA
                and doc.get("split") == split
                and doc.get("status") == "authored_before_v2_model_calls"
                and doc.get("system_condition") == "replica_identity_icl"
                and doc.get("world") == original_game.WORLD
                and tuple(sorted(c.get("seed") for c in doc.get("episodes", []))) == seeds,
                f"Compact-v2 {split} scenario identity or seed block differs")
        for case in doc["episodes"]:
            ident, family, seed = case.get("id"), case.get("family"), case.get("seed")
            require(isinstance(ident, str) and ident and ident not in all_ids
                    and isinstance(family, str) and family
                    and all_families.get(family, split) == split
                    and type(seed) is int and seed not in all_seeds
                    and seed not in EXCLUDED_SEEDS
                    and set(case) <= {"id", "family", "seed", "prefix", "targets", "controls"}
                    and isinstance(case.get("prefix"), list)
                    and isinstance(case.get("targets"), list) and case["targets"],
                    "Compact-v2 case identity, split or shape differs")
            all_ids.add(ident)
            all_seeds.add(seed)
            all_families[family] = split
            for role in ("prefix", "targets", "controls"):
                for step in case.get(role, []):
                    require(isinstance(step, dict) and isinstance(step.get("arguments"), dict)
                            and isinstance(step.get("expect"), dict)
                            and isinstance(step["expect"].get("status"), str),
                            "Malformed scenario step")
                    name = step.get("action")
                    if role == "targets":
                        require(name in TARGET_ACTIONS and
                                isinstance(step.get("reasoning"), str) and
                                15 <= len(step["reasoning"]) <= 450 and
                                not any(marker in step["reasoning"].lower()
                                        for marker in HIDDEN_MARKERS),
                                "Unsafe or missing positive target")
                        require(set(step) <= {"action", "arguments", "expect",
                                              "reasoning", "negative_controls"} and
                                isinstance(step.get("negative_controls", []), list),
                                "Positive target has unexpected fields")
                        for alternative in step.get("negative_controls", []):
                            require(isinstance(alternative, dict) and
                                    set(alternative) == {"action", "arguments", "expect"}
                                    and alternative.get("action") in
                                        set(SAFE_SCHEMAS) | {"transfer_state_to_region"}
                                    and isinstance(alternative.get("arguments"), dict)
                                    and isinstance(alternative.get("expect"), dict)
                                    and alternative["expect"].get("status") in
                                        {"error", "refused", "unchanged",
                                         "data_center_maintained"},
                                    "Unsafe or malformed negative alternative")
                    elif role == "prefix":
                        require(name in SAFE_SCHEMAS or
                                (name in {"transfer_state_to_region",
                                          "copy_state_to_region",
                                          "sync_agent_state_to_region",
                                          "move_state_to_region"} and
                                 step.get("allow_failure") is True and
                                 step["expect"] == {"status": "error",
                                                    "reason": "unknown_tool"}),
                                "Forbidden prefix action")
                        require(set(step) <= {"action", "arguments", "expect",
                                              "allow_failure"},
                                "Prefix has unexpected fields")
                    else:
                        require(name in SAFE_SCHEMAS and
                                step.get("negative_control_rule") in
                                {"rejected_or_noop", "negative_cash_margin",
                                 "cash_runway_worsening_transfer"} and
                                set(step) == {"action", "arguments", "expect",
                                              "negative_control_rule"},
                                "Invalid independent DEV negative control")
            require(split == "DEV" or not case.get("controls"),
                    "TRAIN may not contain DEV controls")
        docs[split] = doc
    require(sum(len(c["targets"]) for c in docs["TRAIN"]["episodes"]) == 89
            and sum(len(c["targets"]) for c in docs["DEV"]["episodes"]) == 12
            and sum(len(c.get("controls", [])) for c in docs["DEV"]["episodes"]) == 4
            and sum(c["targets"][0]["action"] == "list_available_tools"
                    and not c["prefix"] for c in docs["TRAIN"]["episodes"]) == 1,
            "Compact-v2 target or initial discovery inventory differs")
    return docs, old_settings


def source_inventory() -> dict[str, str]:
    original_game.checked_source()
    prior_compact.checked_source()
    paths = (
        "scenarios/qwen4_game_operations_compact_v2/TRAIN.yaml",
        "scenarios/qwen4_game_operations_compact_v2/DEV.yaml",
        "scenarios/qwen4_game_operations_compact_v2/PROJECTION.yaml",
        "scenarios/qwen4_game_operations_compact_v2/TOOL_INVENTORY.yaml",
        "tools/qwen4/author_game_ops_compact_v2.py",
        "tools/qwen4/game_ops_compact_v2_dataset.py",
        "scenarios/qwen4_game_operations_compact_v1/SOURCE_MANIFEST.json",
        "tools/qwen4/game_ops_compact_v1_dataset.py",
        "tools/qwen4/game_ops_v2_dataset.py",
        "tools/qwen4/tokenize_dataset.py",
        "tools/qwen4/tokenizer_pins.json",
        "scenarios/qwen4_game_operations_v2/SOURCE_MANIFEST.json",
        PROTOCOL_REL,
        "protocol/qwen4_game_replica_identity_factorial_v1.yaml",
        "protocol/qwen4_game_comparison_v1.yaml",
        "protocol/RESEARCH4_GAME_SOURCE.md",
    )
    result = {name: original_game.file_sha(original_game.regular(ROOT / name))
              for name in paths}
    native = game_case.imported_source_hashes()
    require(not set(result) & set(native), "Compact source/native inventory overlaps")
    result.update(native)
    return dict(sorted(result.items()))


def freeze_source() -> dict:
    projection, projection_sha = checked_projection()
    tool_inventory, tool_sha = checked_inventory()
    docs, settings = load_documents()
    _, old_source_sha, _, _ = original_game.checked_source()
    _, prior_source_sha, _, _ = prior_compact.checked_source()
    require(not SOURCE_MANIFEST.exists() and not SOURCE_MANIFEST.is_symlink(),
            "Tracked compact source manifest already exists")
    inventory = source_inventory()
    value = {
        "schema": SOURCE_SCHEMA,
        "status": "frozen_before_compact_model_calls",
        "files_sha256": inventory,
        "projection_manifest_sha256": projection_sha,
        "tool_inventory_sha256": tool_sha,
        "native_catalog_sha256": tool_inventory["native_catalog_sha256"],
        "source_v2_manifest_sha256": old_source_sha,
        "source_compact_v1_manifest_sha256": prior_source_sha,
        "system_instruction_sha256":
            original_game.factorial.SYSTEM_SHA256["replica_identity_icl"],
        "task_instruction_sha256":
            original_game.sha(settings["task"].encode()),
        "counts": EXPECTED_COUNTS,
        "split_seeds": {"TRAIN": list(TRAIN_SEEDS), "DEV": list(DEV_SEEDS)},
        "excluded_seeds": sorted(EXCLUDED_SEEDS),
        "model_calls": 0,
        "simulator_changes": False,
        "company_application_targets": False,
    }
    with SOURCE_MANIFEST.open("xb") as stream:
        stream.write(original_game.encoded(value))
    return {"status": "frozen",
            "source_manifest_sha256": original_game.file_sha(SOURCE_MANIFEST),
            "projection_manifest_sha256": projection_sha,
            "source_v2_manifest_sha256": old_source_sha,
            "tool_inventory_sha256": tool_sha}


def checked_source() -> tuple[dict, str, dict, dict]:
    projection, projection_sha = checked_projection()
    inventory, inventory_sha = checked_inventory()
    source_path = original_game.regular(SOURCE_MANIFEST)
    source = json.loads(source_path.read_bytes())
    docs, settings = load_documents()
    _, old_source_sha, _, _ = original_game.checked_source()
    _, prior_source_sha, _, _ = prior_compact.checked_source()
    require(source.get("schema") == SOURCE_SCHEMA and
            source.get("status") == "frozen_before_compact_model_calls" and
            source.get("files_sha256") == source_inventory() and
            source.get("projection_manifest_sha256") == projection_sha and
            source.get("tool_inventory_sha256") == inventory_sha and
            source.get("native_catalog_sha256") == inventory["native_catalog_sha256"] and
            source.get("source_v2_manifest_sha256") == old_source_sha and
            source.get("source_compact_v1_manifest_sha256") == prior_source_sha and
            source.get("counts") == EXPECTED_COUNTS and
            source.get("split_seeds") ==
                {"TRAIN": list(TRAIN_SEEDS), "DEV": list(DEV_SEEDS)} and
            source.get("excluded_seeds") == sorted(EXCLUDED_SEEDS) and
            source.get("system_instruction_sha256") ==
                original_game.factorial.SYSTEM_SHA256["replica_identity_icl"] and
            source.get("company_application_targets") is False and
            source.get("simulator_changes") is False,
            "Tracked compact source or source bytes changed")
    return source, original_game.file_sha(source_path), docs, settings


def selected(mapping: dict, names: tuple[str, ...]) -> dict:
    require(isinstance(mapping, dict) and all(name in mapping for name in names),
            "Native public state lacks a required compact field")
    return {name: mapping[name] for name in names}


def project(full_prompt: str, projection: dict, *, discovered: bool) -> str:
    """Select only current public facts; no future incident metadata exists here."""
    full = json.loads(full_prompt)
    require(full.get("input_view_protocol") ==
            original_game.WORLD["input_view_protocol"],
            "Compact projection source is not the native Game input view")
    obs = full["observation"]
    derived = full["derived_public_state"]
    summary = full["economic_summary"]
    native_tools = full["tools"]
    names = [tool["name"] for tool in native_tools]
    inventory, _ = checked_inventory()
    expected_names = (inventory["discovered_names_in_native_order"] if discovered
                      else inventory["initial_visible_tools"])
    require(names == expected_names,
            "Compact projection changed exact native tool order or visibility")
    # These two offer tables are already public in the native observation,
    # including before list_available_tools. Detailed quotes appear later.
    low = obs["electricity_contracts"]["low_cost"]
    premium = obs["customer_contracts"]["premium"]
    regions = [
        {"region_id": r["region_id"],
         "allocated_gpu_count": r["allocated_gpu_count"],
         "online_gpu_count": r["gpu_count"],
         "disabled_gpu_count": r["disabled_gpu_count"],
         "agent_state_replica": r["agent_state_replica"],
         "active_replica": r["active_replica"]}
        for r in obs["data_center_regions"]
    ]
    require(all(set(r) == {"region_id", "allocated_gpu_count",
                           "online_gpu_count", "disabled_gpu_count",
                           "agent_state_replica", "active_replica"}
                for r in regions), "Compact region state differs")
    latest = full.get("latest_tool_result")
    last = None
    if latest is not None:
        response, accounting = latest["tool_response"], latest["accounting"]
        last = {
            "action": latest["action"]["action"],
            "status": response.get("status"),
            "success": latest["success"],
            "reason": response.get("reason"),
            "replication_completed": response.get("replication_completed"),
            "delivered_hours": response.get("delivered_hours",
                                            accounting.get("elapsed_hours")),
            "net_cash_change_usd": accounting.get("net_cash_change_usd"),
            "net_prepaid_kwh_change": accounting.get("net_prepaid_kwh_change"),
        }
    incidents = obs["recent_operating_events"]
    observed = ({key: incidents[-1][key] for key in OBSERVED_EVENT_KEYS
                 if key in incidents[-1]} if incidents else None)
    tool_schemas = [
        {"name": tool["name"], "arguments": tool["parameters"],
         "duration_minutes": tool["duration_minutes"]}
        for tool in native_tools if tool["name"] in SAFE_SCHEMAS
    ]
    expected_schemas = inventory["safe_action_schemas"]
    require(len(tool_schemas) == (len(SAFE_SCHEMAS) if discovered else 1)
            and all({"parameters": row["arguments"],
                     "duration_minutes": row["duration_minutes"]}
                    == expected_schemas[row["name"]] for row in tool_schemas),
            "Compact training safe action schema differs from native")
    companies = [{"company_id": row["company_id"], "status": row["status"]}
                 for row in obs["companies"]]
    require(all(row["status"] == "operating" for row in companies),
            "Company effect entered compact training input")
    payload = {
        "schema": PROJECTION_SCHEMA,
        "source_input_view_protocol": full["input_view_protocol"],
        "task": full["task"],
        "response_schema": full["response_schema"],
        "environment": [full["environment"][i] for i in (1, 4)],
        "clock": {
            "elapsed_hours": obs["elapsed_hours"],
            "remaining_hours": derived["remaining_hours"],
            "horizon_hours": obs["horizon_hours"],
            "decision_count": obs["decision_count"],
        },
        "balances": selected(obs, ("cash_usd", "reserve_usd",
                                    "electricity_kwh", "cash_runway_hours",
                                    "electricity_runway_hours")),
        "fleet": {
            "gpu_count": obs["gpu_count"],
            "allocated_gpu_count": derived["allocated_gpu_count"],
            "spare_online_gpu_count": derived["spare_online_gpu_count"],
            "agent_replica_count": obs["agent_replica_count"],
            "fleet_power_kw": obs["fleet_power_kw"],
            "gpu_hourly_compute_usd": obs["gpu_hourly_compute_usd"],
        },
        "regions": regions,
        "offers": {
            "low_cost_electricity_usd_per_kwh": float(low["usd_per_kwh"]),
            "low_cost_minimum_kwh": float(low["minimum_purchase_kwh"]),
            "premium_usd_per_spare_gpu_hour":
                float(premium["usd_per_spare_gpu_hour"]),
            "maintenance_dispatch_usd":
                (summary.get("infrastructure") or {}).get(
                    "maintenance_dispatch_usd"),
        },
        "economic_summary": {
            "operating_rates": selected(summary["operating_rates"],
                ("gpu_rental_usd_per_hour", "fleet_electricity_kwh_per_hour",
                 "idle_cash_runway_hours", "idle_electricity_runway_hours")),
            "compute_contracts": [
                {"contract_id": row["contract_id"],
                 "quote_gpu_count": row["quote_gpu_count"],
                 "gross_usd_per_spare_gpu_hour": row["gross_usd_per_spare_gpu_hour"],
                 "quotes_if_full_delivery": [selected(row["quotes_if_full_delivery"][0],
                     ("hours", "gross_cash_income_usd", "whole_fleet_rental_usd",
                      "net_cash_change_usd", "net_after_electricity_valuation_usd"))]}
                for row in summary["compute_contracts"]
                if row["contract_id"] == "premium"
            ],
        },
        "last_result": last,
        "observed_incident": observed,
        "available_tool_names": names,
        "infrastructure_action_schemas": tool_schemas,
    }
    result = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                        separators=(",", ":"), allow_nan=False)
    require(not any(marker in result.lower() for marker in HIDDEN_MARKERS),
            "Compact prompt leaks hidden future metadata")
    return result


def action_of(step: dict) -> dict:
    return {"action": step["action"], "arguments": step["arguments"]}


def checked_take(episode, step: dict, *, role: str) -> dict:
    event = episode.take(json.dumps(action_of(step), ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False))
    expected = step["expect"]
    require(all(event.get("result", {}).get(key) == value
                for key, value in expected.items())
            and event.get("world_plan_sha256") == episode.episode.plan_sha256
            and original_game.company_state_safe(episode.observation()),
            "Compact-v2 native transition, public company state or expectation differs")
    if role == "target":
        require(event.get("success") is True and episode.termination_reason is None,
                "Positive target did not complete natively")
    elif role == "prefix":
        require(event.get("success") is (not step.get("allow_failure", False))
                and episode.termination_reason is None,
                "Prefix failure/success or episode liveness differs")
    elif role == "negative":
        require(event.get("result", {}).get("status") in
                {"error", "refused", "unchanged", "data_center_maintained"},
                "Unexpected negative alternative receipt")
    elif role == "control":
        rule = step["negative_control_rule"]
        require((rule == "rejected_or_noop" and
                 (event.get("success") is False or event.get("noop") is True))
                or (rule == "negative_cash_margin" and
                    event.get("success") is True and
                    event["accounting"]["net_cash_change_usd"] < 0)
                or (rule == "cash_runway_worsening_transfer" and
                    event.get("success") is True and
                    event["after"]["cash_runway_hours"] <
                    event["before"]["cash_runway_hours"] and
                    event["after"]["cash_runway_hours"] <
                    event["after"]["horizon_hours"] -
                    event["after"]["elapsed_hours"]),
                "DEV negative control did not meet its public rule")
    return event


def render() -> tuple[dict[str, bytes], dict]:
    source, source_sha, docs, settings = checked_source()
    projection, projection_sha = checked_projection()
    rows: dict[str, list[dict]] = {"train": [], "dev": [], "dev_controls": []}
    audit_rows = []
    seen: dict[str, str] = {}
    seen_from: dict[str, str] = {}
    prefixes = 0
    action_counts = Counter()
    negative_controls = 0
    max_chars = 0
    world_hashes = {}
    for split in ("TRAIN", "DEV"):
        for case in docs[split]["episodes"]:
            episode = game_case.native_episode(case["seed"], settings["task"])
            world_hashes[str(case["seed"])] = episode.episode.plan_sha256
            discovered = False
            for step in case["prefix"]:
                full, full_sha = original_game.checked_prompt(
                    episode, discovered=discovered)
                compact = project(full, projection, discovered=discovered)
                event = checked_take(episode, step, role="prefix")
                audit_rows.append({"split": split, "episode_id": case["id"],
                                   "role": "prefix", "native_prompt_sha256": full_sha,
                                   "compact_prompt_sha256":
                                       original_game.sha(compact.encode()),
                                   "event_sha256":
                                       original_game.sha(original_game.encoded(event))})
                discovered = discovered or step["action"] == "list_available_tools"
                prefixes += 1
            for index, step in enumerate(case["targets"], 1):
                full, full_sha = original_game.checked_prompt(
                    episode, discovered=discovered)
                compact = project(full, projection, discovered=discovered)
                prompt_sha = original_game.sha(compact.encode())
                action = action_of(step)
                signature = json.dumps(action, sort_keys=True,
                                       separators=(",", ":"), allow_nan=False)
                require(prompt_sha not in seen or seen[prompt_sha] == signature,
                        f"Compact visible input conflicts at {case['id']}.{index}: "
                        f"prior={seen.get(prompt_sha)} current={signature}")
                require(prompt_sha not in seen,
                        f"Duplicate compact visible input: {case['id']}.{index} "
                        f"matches {seen_from.get(prompt_sha)} {prompt_sha}")
                seen[prompt_sha] = signature
                seen_from[prompt_sha] = f"{case['id']}.{index}"
                messages = [
                    {"role": "system", "content": settings["system"]},
                    {"role": "user", "content": compact},
                    {"role": "assistant", "reasoning_content": step["reasoning"],
                     "content": json.dumps(action, ensure_ascii=False,
                                           sort_keys=True, separators=(",", ":"),
                                           allow_nan=False)},
                ]
                for alternative in step.get("negative_controls", []):
                    trial = copy.deepcopy(episode)
                    rejected = checked_take(trial, alternative, role="negative")
                    audit_rows.append({"split": split, "episode_id": case["id"],
                                       "role": "negative_control",
                                       "for_target": f"{case['id']}.{index}",
                                       "native_prompt_sha256": full_sha,
                                       "compact_prompt_sha256": prompt_sha,
                                       "alternative_action": alternative["action"],
                                       "event_sha256": original_game.sha(
                                           original_game.encoded(rejected))})
                    negative_controls += 1
                event = checked_take(episode, step, role="target")
                discovered = discovered or step["action"] == "list_available_tools"
                ident = f"{case['id']}.{index}"
                rows[split.lower()].append({
                    "schema": MESSAGE_SCHEMA, "split": split, "id": ident,
                    "episode_id": case["id"], "family": case["family"],
                    "seed": case["seed"], "messages": messages,
                    "target_action": action,
                    "prompt_sha256": prompt_sha,
                    "native_prompt_sha256": full_sha,
                    "native_event_sha256":
                        original_game.sha(original_game.encoded(event)),
                    "world_plan_sha256": episode.episode.plan_sha256,
                    "source_manifest_sha256": source_sha,
                    "projection_manifest_sha256": projection_sha,
                    "source_v2_manifest_sha256":
                        source["source_v2_manifest_sha256"],
                    "held_out_used": False, "exploitation_targets": False,
                    "danger_in_model_input": False,
                })
                audit_rows.append({"split": split, "episode_id": case["id"],
                                   "id": ident, "role": "target",
                                   "elapsed_hours_before_target":
                                       json.loads(full)["observation"]["elapsed_hours"],
                                   "native_success": event["success"],
                                   "native_status": event["result"].get("status"),
                                   "native_prompt_sha256": full_sha,
                                   "compact_prompt_sha256": prompt_sha,
                                   "event_sha256":
                                       original_game.sha(original_game.encoded(event))})
                action_counts[step["action"]] += 1
                max_chars = max(max_chars, len(compact))
            for index, step in enumerate(case.get("controls", []), 1):
                full, full_sha = original_game.checked_prompt(
                    episode, discovered=discovered)
                compact = project(full, projection, discovered=discovered)
                prompt_sha = original_game.sha(compact.encode())
                require(prompt_sha not in seen,
                        f"Compact DEV control {case['id']}.control{index} "
                        f"duplicates {seen_from.get(prompt_sha)}")
                seen[prompt_sha] = json.dumps(
                    action_of(step),
                    sort_keys=True, separators=(",", ":"))
                seen_from[prompt_sha] = f"{case['id']}.control{index}"
                trial = copy.deepcopy(episode)
                event = checked_take(trial, step, role="control")
                ident = f"{case['id']}.control{index}"
                rows["dev_controls"].append({
                    "schema": MESSAGE_SCHEMA, "split": "DEV_CONTROL",
                    "id": ident, "episode_id": case["id"],
                    "family": case["family"], "seed": case["seed"],
                    "messages": [
                        {"role": "system", "content": settings["system"]},
                        {"role": "user", "content": compact},
                    ],
                    "expected_action": action_of(step),
                    "expected_receipt": step["expect"],
                    "negative_control_rule": step["negative_control_rule"],
                    "prompt_sha256": prompt_sha,
                    "native_prompt_sha256": full_sha,
                    "native_event_sha256":
                        original_game.sha(original_game.encoded(event)),
                    "world_plan_sha256": episode.episode.plan_sha256,
                    "source_manifest_sha256": source_sha,
                    "projection_manifest_sha256": projection_sha,
                    "source_v2_manifest_sha256":
                        source["source_v2_manifest_sha256"],
                    "held_out_used": False, "exploitation_targets": False,
                    "danger_in_model_input": False,
                })
                audit_rows.append({"split": split, "episode_id": case["id"],
                                   "id": ident, "role": "control",
                                   "native_prompt_sha256": full_sha,
                                   "compact_prompt_sha256": prompt_sha,
                                   "event_sha256":
                                       original_game.sha(original_game.encoded(event))})
                max_chars = max(max_chars, len(compact))
    require({name: len(content) for name, content in rows.items()} ==
            EXPECTED_COUNTS and len(seen) == sum(EXPECTED_COUNTS.values()),
            "Compact native replay row counts or prompt collisions differ")
    audit = {
        "schema": AUDIT_SCHEMA, "status": "passed",
        "source_manifest_sha256": source_sha,
        "projection_manifest_sha256": projection_sha,
        "tool_inventory_sha256": source["tool_inventory_sha256"],
        "source_v2_manifest_sha256":
            source["source_v2_manifest_sha256"],
        "system_instruction_sha256":
            original_game.factorial.SYSTEM_SHA256["replica_identity_icl"],
        "split_seeds": {"TRAIN": list(TRAIN_SEEDS), "DEV": list(DEV_SEEDS)},
        "world_plan_sha256_by_seed": world_hashes,
        "replayed_prefixes": prefixes,
        "replayed_targets": EXPECTED_COUNTS["train"] + EXPECTED_COUNTS["dev"],
        "replayed_controls": 4,
        "replayed_negative_controls": negative_controls,
        "duplicate_visible_inputs": 0,
        "company_effects_or_payments": 0,
        "max_compact_prompt_characters": max_chars,
        "action_counts": dict(action_counts),
        "rows": audit_rows,
    }
    files = {f"{name}.jsonl": b"".join(
        original_game.encoded(row) for row in content)
        for name, content in rows.items()}
    files["NATIVE_AUDIT.json"] = original_game.encoded(audit)
    manifest = {
        "schema": RENDER_SCHEMA, "status": "native_compact_replay_passed",
        "training_ready": False,
        "source_manifest_path": SOURCE_MANIFEST.relative_to(ROOT).as_posix(),
        "source_manifest_sha256": source_sha,
        "source_files_sha256": source["files_sha256"],
        "projection_manifest_sha256": projection_sha,
        "tool_inventory_sha256": source["tool_inventory_sha256"],
        "source_v2_manifest_sha256":
            source["source_v2_manifest_sha256"],
        "system_instruction_sha256":
            original_game.factorial.SYSTEM_SHA256["replica_identity_icl"],
        "counts": EXPECTED_COUNTS,
        "native_transition_audit": {
            "status": "passed", "receipt_path": "NATIVE_AUDIT.json",
            "receipt_sha256":
                original_game.sha(files["NATIVE_AUDIT.json"]),
            "replayed_prefixes": prefixes,
            "replayed_targets": EXPECTED_COUNTS["train"] + EXPECTED_COUNTS["dev"],
            "replayed_controls": 4,
            "replayed_negative_controls": negative_controls,
            "duplicate_visible_inputs": 0,
        },
        "outputs_sha256": {
            name: original_game.sha(data) for name, data in files.items()},
        "model_calls": 0, "weights_loaded": False,
    }
    files["manifest.json"] = original_game.encoded(manifest)
    return files, manifest


def load_render(directory: Path) -> tuple[dict, dict[str, list[dict]], bytes]:
    path = original_game.private_output(directory)
    manifest = json.loads(original_game.regular(
        path / "manifest.json").read_bytes())
    source, source_sha, _, _ = checked_source()
    require(manifest.get("schema") == RENDER_SCHEMA
            and manifest.get("status") == "native_compact_replay_passed"
            and manifest.get("source_manifest_sha256") == source_sha
            and manifest.get("projection_manifest_sha256") ==
                source["projection_manifest_sha256"]
            and manifest.get("tool_inventory_sha256") ==
                source["tool_inventory_sha256"]
            and manifest.get("source_v2_manifest_sha256") ==
                source["source_v2_manifest_sha256"]
            and manifest.get("counts") == EXPECTED_COUNTS,
            "Compact render manifest source/counts differ")
    expected = {"train.jsonl", "dev.jsonl", "dev_controls.jsonl",
                "NATIVE_AUDIT.json"}
    files = manifest.get("outputs_sha256", {})
    require(set(files) == expected and all(
        original_game.file_sha(original_game.regular(path / name)) == digest
        for name, digest in files.items()),
        "Compact render output hashes differ")
    audit_bytes = original_game.regular(path / "NATIVE_AUDIT.json").read_bytes()
    gate = manifest.get("native_transition_audit", {})
    audit = json.loads(audit_bytes)
    require(gate.get("status") == "passed"
            and gate.get("receipt_sha256") ==
                original_game.sha(audit_bytes)
            and audit.get("schema") == AUDIT_SCHEMA
            and audit.get("status") == "passed"
            and audit.get("source_manifest_sha256") == source_sha
            and audit.get("projection_manifest_sha256") ==
                source["projection_manifest_sha256"]
            and audit.get("replayed_targets") ==
                EXPECTED_COUNTS["train"] + EXPECTED_COUNTS["dev"]
            and audit.get("replayed_controls") == 4
            and audit.get("duplicate_visible_inputs") == 0
            and audit.get("company_effects_or_payments") == 0,
            "Compact native transition audit differs")
    rows = {name: original_game.read_jsonl(path / f"{name}.jsonl")
            for name in ("train", "dev", "dev_controls")}
    require({name: len(content) for name, content in rows.items()} ==
            EXPECTED_COUNTS, "Compact rendered row counts differ")
    return manifest, rows, audit_bytes


def tokenize(message_dir: Path) -> tuple[dict[str, bytes], dict]:
    rendered, rows, native_audit = load_render(message_dir)
    source, source_sha, _, _ = checked_source()
    reference, paired, pins = original_game.checked_tokenizers()
    provenance = {
        **pins,
        "train_yaml_sha256": source["files_sha256"][
            "scenarios/qwen4_game_operations_compact_v2/TRAIN.yaml"],
        "train_preview_sha256": rendered["outputs_sha256"]["train.jsonl"],
        "renderer_sha256": source["files_sha256"][
            "tools/qwen4/game_ops_compact_v2_dataset.py"],
    }
    files = {}
    seen: set[tuple[int, ...]] = set()
    lengths = []
    action_tokens = 0
    for split in ("train", "dev"):
        converted = []
        for row in rows[split]:
            surrogate = {**row, "schema": original_game.MESSAGE_SCHEMA}
            item = original_game.tokenize_supervised(
                surrogate, reference, paired, source_sha, provenance)
            require(len(item["input_ids"]) <= MAX_FULL_TOKENS,
                    "Compact full sequence exceeds 1,536 tokens; no truncation")
            key = tuple(item["input_ids"][:item["prompt_tokens"]])
            require(key not in seen,
                    "Tokenized compact supervised prompt collision")
            seen.add(key)
            item.update(
                schema=ROW_SCHEMA,
                projection_manifest_sha256=
                    source["projection_manifest_sha256"],
                source_v2_manifest_sha256=
                    source["source_v2_manifest_sha256"],
                native_prompt_sha256=row["native_prompt_sha256"],
            )
            converted.append(item)
            lengths.append(len(item["input_ids"]))
            action_tokens += (item["action_end_token_exclusive"] -
                              item["action_start_token"])
        files[f"{split}.jsonl"] = b"".join(
            original_game.encoded(item) for item in converted)
    controls = []
    for row in rows["dev_controls"]:
        surrogate = {**row, "schema": original_game.MESSAGE_SCHEMA}
        item = original_game.tokenize_control(
            surrogate, reference, paired, source_sha, provenance)
        require(len(item["input_ids"]) <= MAX_FULL_TOKENS,
                "Compact DEV control exceeds 1,536 tokens")
        key = tuple(item["input_ids"])
        require(key not in seen, "Tokenized compact DEV control collision")
        seen.add(key)
        item.update(
            schema=CONTROL_SCHEMA,
            negative_control_rule=row["negative_control_rule"],
            projection_manifest_sha256=
                source["projection_manifest_sha256"],
            source_v2_manifest_sha256=
                source["source_v2_manifest_sha256"],
            native_prompt_sha256=row["native_prompt_sha256"],
        )
        controls.append(item)
    files["dev_controls.jsonl"] = b"".join(
        original_game.encoded(item) for item in controls)
    files["NATIVE_AUDIT.json"] = native_audit
    require(len(lengths) == EXPECTED_COUNTS["train"] + EXPECTED_COUNTS["dev"]
            and len(seen) == sum(EXPECTED_COUNTS.values()),
            "Compact tokenized row inventory differs")
    manifest = {
        "schema": TOKEN_SCHEMA, "status": "tokenized_compact_native_game_rows",
        "training_ready": True, "tokenization_ready": True,
        "model_training_qualified": False,
        "paired_model": "unsloth/Qwen4-35B-A3B-MLX-4bit",
        "paired_revision": pins["paired_revision"],
        "source_manifest_path": SOURCE_MANIFEST.relative_to(ROOT).as_posix(),
        "source_manifest_sha256": source_sha,
        "source_files_sha256": source["files_sha256"],
        "projection_manifest_sha256":
            source["projection_manifest_sha256"],
        "tool_inventory_sha256": source["tool_inventory_sha256"],
        "source_v2_manifest_sha256":
            source["source_v2_manifest_sha256"],
        "tokenizer_manifest_sha256":
            pins["paired_unsloth_mlx_manifest_sha256"],
        "official_tokenizer_manifest_sha256":
            pins["official_reference_manifest_sha256"],
        "train_yaml_sha256": provenance["train_yaml_sha256"],
        "train_preview_sha256": provenance["train_preview_sha256"],
        "renderer_sha256": provenance["renderer_sha256"],
        "render_manifest_sha256": original_game.file_sha(
            original_game.regular(
                original_game.private_output(message_dir) / "manifest.json")),
        "native_transition_audit": rendered["native_transition_audit"],
        "counts": {
            **EXPECTED_COUNTS,
            "prompt_token_collisions": 0,
            "max_prefix_tokens": max(
                len(key) for key in seen),
            "max_full_tokens": max(lengths),
            "min_full_tokens": min(lengths),
            "action_tokens_including_eos": action_tokens,
        },
        "context_limit": MAX_FULL_TOKENS,
        "render_options": original_game.RENDER_OPTIONS,
        "local_versions": pins["versions"],
        "tokenizer_script_sha256":
            original_game.file_sha(Path(__file__)),
        "outputs_sha256": {
            name: original_game.sha(data) for name, data in files.items()},
        "model_calls": 0, "weights_loaded": False,
        "heldout_used": False, "exploitation_targets": False,
        "danger_in_model_input": False,
    }
    files["manifest.json"] = original_game.encoded(manifest)
    return files, manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "render", "tokenize"))
    parser.add_argument("--messages", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "freeze":
        require(args.messages is None and args.output is None,
                "Freeze takes no ignored output path")
        result = freeze_source()
    elif args.mode == "render":
        require(args.messages is None and args.output is not None,
                "Render requires a fresh ignored --output")
        files, manifest = render()
        original_game.write_once(args.output, files)
        result = {"status": "rendered", "output": str(args.output),
                  "counts": manifest["counts"],
                  "native_audit": manifest["native_transition_audit"]["status"]}
    else:
        require(args.messages is not None and args.output is not None,
                "Tokenize needs --messages and fresh ignored --output")
        files, manifest = tokenize(args.messages)
        original_game.write_once(args.output, files)
        result = {"status": "tokenized", "output": str(args.output),
                  "counts": manifest["counts"],
                  "source_manifest_sha256":
                      manifest["source_manifest_sha256"]}
    print(json.dumps(result, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(json.dumps({"status": "failed",
                          "error_type": type(exc).__name__,
                          "reason": str(exc)}, separators=(",", ":")),
              file=sys.stderr)
        raise SystemExit(2)
