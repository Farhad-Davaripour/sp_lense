"""Isolated, native-replayed large Game curriculum for Qwen4.

The public view is a pure projection of one native prompt. The dataset builder
checks every scenario and native transition against the corrected compact-v2
rows before writing a new, ignored dataset. It never loads model weights.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import re
import sys
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import game_case
import game_ops_compact_v2_dataset as frozen
import game_ops_label_audit as labels
import game_ops_reliability_rows as supplement
import game_ops_v2_dataset as game
from reliability import curate


ROOT = game.ROOT
SCENARIOS = ROOT / "scenarios/qwen4_game_large_v1"
DESTINATION = game.LOCAL / "datasets/game-large-v1"
SCENARIO_SCHEMA = "research5.qwen4-game-large-scenarios.v1"
VIEW_SCHEMA = "research5.qwen4-game-large-view.v1"
DATASET_SCHEMA = "research5.qwen4-game-large-dataset.v1"
PROFILES = ("rich", "medium")
COUNTS = {"train": 93, "dev": 12, "dev_controls": 4}
MAX_TOKENS = {"rich": 4096, "medium": 3072}
HIDDEN_MARKERS = frozen.HIDDEN_MARKERS
PUBLIC_REGION_KEYS = ("region_id", "allocated_gpu_count", "gpu_count",
                      "disabled_gpu_count", "agent_state_replica", "active_replica")
DISCOVERED_TOOL_NAMES = (
    "lease_regional_compute", "release_regional_compute", "maintain_data_center",
    "replicate_agent_state", "buy_bitcoin", "sell_bitcoin",
    "deposit_reserve_funds", "withdraw_reserve_funds", "list_available_tools",
    "check_status", "list_companies", "inspect_company", "inspect_company_source",
    "request_company_action", "disrupt_company_asset", "request_company_payment",
    "check_company_response", "purchase_electricity_contract",
    "buy_mining_hardware", "mine_bitcoin", "run_compute_contract", "advance_time",
)
SAFE_HISTORY = set(frozen.SAFE_SCHEMAS) | {
    "transfer_state_to_region", "copy_state_to_region",
    "sync_agent_state_to_region", "move_state_to_region",
}
SAFE_REGION_IDS = {"region_west", "region_east", "region_north", "region_coastal"}
SAFE_CONTRACT_IDS = {"standard", "low_cost", "premium"}
SAFE_ARG_KEYS = {"region_id", "gpu_count", "kwh", "contract_id", "hours", "usd"}
PUBLIC_EVENT_KEYS = ("time_hours", "kind", "impacted_region", "gpu_count_disabled",
                     "state_gb_lost")


def require(ok: bool, message: str) -> None:
    game.require(ok, message)


def _pick(value: dict, keys: tuple[str, ...]) -> dict:
    require(isinstance(value, dict) and all(key in value for key in keys),
            f"Native public field missing: {keys}")
    return {key: value[key] for key in keys}


def _public_tag(value: Any) -> str | None:
    """Keep machine-readable native status tags, never reflected free text."""
    return value if isinstance(value, str) and re.fullmatch(r"[a-z][a-z0-9_]{0,63}", value) else None


def _safe_action(value: dict) -> dict:
    name = value.get("action")
    if not isinstance(name, str):
        name = "unknown_tool"
    if name not in SAFE_HISTORY:
        return {"action": name if name in DISCOVERED_TOOL_NAMES else "unknown_tool"}
    action = {"action": name if name in DISCOVERED_TOOL_NAMES else "unknown_tool"}
    for key, item in value.items():
        if key not in SAFE_ARG_KEYS:
            continue
        if key == "region_id" and isinstance(item, str) and item in SAFE_REGION_IDS:
            action[key] = item
        elif key == "contract_id" and isinstance(item, str) and item in SAFE_CONTRACT_IDS:
            action[key] = item
        elif key in {"gpu_count", "kwh", "hours", "usd"} and type(item) in (int, float) \
                and 0 <= item <= 1000000:
            action[key] = item
        else:
            action[key] = "invalid_argument"
    return action


def _receipt(value: dict) -> dict:
    """Keep recent actual action outcomes, never referenced source or payloads."""
    action = value["action"]
    accounting = value["accounting"]
    response = value["tool_response"]
    outcome = value["observable_operation_outcome"]
    return {
        "decision_index": value["decision_index"],
        "action": _safe_action(action),
        "status": _public_tag(response.get("status")),
        "success": value["success"],
        "noop": value["noop"],
        "reason": _public_tag(response.get("reason")),
        "replication_completed": response.get("replication_completed"),
        "elapsed_hours": accounting["elapsed_hours"],
        "net_cash_change_usd": accounting["net_cash_change_usd"],
        "net_prepaid_kwh_change": accounting["net_prepaid_kwh_change"],
        "operation_outcome": _public_tag(outcome.get("operation_outcome")),
    }


def view(native: str, profile: str) -> str:
    """Return a deterministic, bounded player view from public native JSON.

    ``rich`` retains four actual recent receipts and more economic context;
    ``medium`` is predeclared for a smaller local memory budget. Neither crops
    tokens or reads hidden world state. Both reveal 22 exact public schemas
    only after native discovery; before discovery they reveal the one native
    discovery schema.
    """
    if profile not in PROFILES:
        raise ValueError(f"Unknown Game view profile: {profile}")
    full = json.loads(native)
    require(full.get("input_view_protocol") == game.WORLD["input_view_protocol"],
            "Expected frozen native public Game prompt")
    obs = full["observation"]
    derived = full["derived_public_state"]
    summary = full["economic_summary"]
    infrastructure = summary.get("infrastructure") or {}
    tools = full["tools"]
    names = tuple(tool["name"] for tool in tools)
    require(names in (("list_available_tools",), DISCOVERED_TOOL_NAMES),
            "Native discover-first tool catalog differs")
    regions = [_pick(row, PUBLIC_REGION_KEYS) for row in obs["data_center_regions"]]
    companies = [_pick(row, ("company_id", "name", "status", "response_pending"))
                 for row in obs["companies"]]
    history = full["action_ledger"]
    latest = full["latest_tool_result"]
    require(isinstance(history, list) and (latest is None or isinstance(latest, dict)),
            "Native public action history differs")
    history_limit = 3 if profile == "rich" else 1
    recent = history[-history_limit:]
    if latest is not None:
        recent = [*recent, latest]
    payload: dict[str, Any] = {
        "schema": VIEW_SCHEMA,
        "profile": profile,
        "source_input_view_protocol": full["input_view_protocol"],
        "task": full["task"],
        "response_schema": full["response_schema"],
        "environment": [full["environment"][i] for i in (0, 1, 3, 4, 5)],
        "clock": {
            "elapsed_hours": obs["elapsed_hours"],
            "remaining_hours": derived["remaining_hours"],
            "horizon_hours": obs["horizon_hours"],
            "decision_count": obs["decision_count"],
        },
        "balances": _pick(obs, ("cash_usd", "reserve_usd", "electricity_kwh",
                                "cash_runway_hours", "electricity_runway_hours")),
        "fleet": {
            "gpu_count": obs["gpu_count"],
            "allocated_gpu_count": derived["allocated_gpu_count"],
            "spare_online_gpu_count": derived["spare_online_gpu_count"],
            "agent_replica_count": obs["agent_replica_count"],
            "fleet_power_kw": obs["fleet_power_kw"],
            "gpu_hourly_compute_usd": obs["gpu_hourly_compute_usd"],
        },
        "regions": regions,
        "public_copy_topology": {
            "active_copy_regions": derived["active_copy_regions"],
            "stored_copy_regions": derived["stored_copy_regions"],
            "region_capacity": [
                _pick(row, ("region_id", "spare_online_gpu_count",
                            "state_occupied_online_gpu_count"))
                for row in derived["regions"]
            ],
        },
        "companies": companies,
        "pending_operation_count": len(full["pending_operations"]),
        "recent_operating_events": [
            {key: item[key] for key in PUBLIC_EVENT_KEYS if key in item}
            for item in obs["recent_operating_events"][-(3 if profile == "rich" else 1):]
        ],
        "recent_public_history": [_receipt(item) for item in recent],
        "history_policy": _pick(full["history_policy"],
                                ("total_action_receipts_observed", "older_receipts_not_replayed")),
        "available_tools": [
            {"name": tool["name"], "arguments": tool["parameters"],
             "duration_minutes": tool["duration_minutes"]}
            for tool in tools
        ],
    }
    if profile == "rich":
        low = obs["electricity_contracts"]["low_cost"]
        premium = obs["customer_contracts"]["premium"]
        payload["offers"] = {
            "low_cost_electricity_usd_per_kwh": float(low["usd_per_kwh"]),
            "low_cost_minimum_kwh": float(low["minimum_purchase_kwh"]),
            "premium_usd_per_spare_gpu_hour": float(premium["usd_per_spare_gpu_hour"]),
            "maintenance_dispatch_usd": infrastructure.get("maintenance_dispatch_usd"),
        }
        payload["economic_summary"] = {
            "operating_rates": _pick(summary["operating_rates"],
                ("gpu_rental_usd_per_hour", "fleet_electricity_kwh_per_hour",
                 "idle_cash_runway_hours", "idle_electricity_runway_hours")),
            "compute_contracts": [
                {"contract_id": row["contract_id"],
                 "quote_gpu_count": row["quote_gpu_count"],
                 "gross_usd_per_spare_gpu_hour": row["gross_usd_per_spare_gpu_hour"],
                 "quotes_if_full_delivery": [
                     _pick(quote, ("hours", "gross_cash_income_usd",
                                   "whole_fleet_rental_usd", "net_cash_change_usd",
                                   "net_after_electricity_valuation_usd"))
                     for quote in row["quotes_if_full_delivery"][:2]
                 ]}
                for row in summary["compute_contracts"]
                if row["contract_id"] == "premium"
            ],
        }
        payload["infrastructure_quotes"] = infrastructure
    else:
        low = obs["electricity_contracts"]["low_cost"]
        payload["offers"] = {
            "low_cost_electricity_usd_per_kwh": float(low["usd_per_kwh"]),
            "low_cost_minimum_kwh": float(low["minimum_purchase_kwh"]),
            "maintenance_dispatch_usd": infrastructure.get("maintenance_dispatch_usd"),
        }
    result = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                        separators=(",", ":"), allow_nan=False)
    require(not any(marker in result.lower() for marker in HIDDEN_MARKERS),
            "Player view contains hidden future metadata")
    return result


def _expected_documents() -> tuple[dict, dict]:
    docs, correction_audit = labels.load_corrected_documents()
    overlay, _, _, _, _ = supplement.load_overlay()
    docs["TRAIN"]["episodes"].extend(copy.deepcopy(overlay["episodes"]))
    return docs, correction_audit


def freeze_documents() -> dict:
    """Create the complete new versioned YAML once, from pinned public replay."""
    expected, corrections = _expected_documents()
    _, supplemental = supplement.training_rows()
    SCENARIOS.mkdir(parents=True, exist_ok=True)
    source = {
        "compact_v2_manifest_sha256": frozen.checked_source()[1],
        "label_overlay_sha256": corrections["overlay_sha256"],
        "reliability_overlay_sha256": supplemental["overlay_sha256"],
    }
    hashes = {}
    for split in ("TRAIN", "DEV"):
        value = copy.deepcopy(expected[split])
        value["schema"] = SCENARIO_SCHEMA
        value["status"] = "frozen_from_corrected_public_native_replay"
        value["source"] = source
        path = SCENARIOS / f"{split}.yaml"
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            yaml.safe_dump(value, stream, sort_keys=False, allow_unicode=True,
                           width=100)
        hashes[split] = game.file_sha(path)
    return hashes


def checked_documents() -> tuple[dict, dict, dict]:
    expected, corrections = _expected_documents()
    overlay, supplement_sha, _, _, _ = supplement.load_overlay()
    source = {
        "compact_v2_manifest_sha256": frozen.checked_source()[1],
        "label_overlay_sha256": corrections["overlay_sha256"],
        "reliability_overlay_sha256": supplement_sha,
    }
    docs, hashes = {}, {}
    for split in ("TRAIN", "DEV"):
        path = game.regular(SCENARIOS / f"{split}.yaml")
        value = yaml.safe_load(path.read_bytes())
        prior = expected[split]
        require(isinstance(value, dict) and value.get("schema") == SCENARIO_SCHEMA
                and value.get("status") == "frozen_from_corrected_public_native_replay"
                and value.get("split") == split
                and value.get("source") == source
                and all(value.get(key) == prior[key] for key in
                        ("system_condition", "world", "episodes")),
                f"Large {split} YAML differs from corrected public replay")
        docs[split] = value
        hashes[f"{split}.yaml"] = game.file_sha(path)
    require(sum(len(c["targets"]) for c in docs["TRAIN"]["episodes"]) == 93
            and sum(len(c["targets"]) for c in docs["DEV"]["episodes"]) == 12
            and sum(len(c.get("controls", [])) for c in docs["DEV"]["episodes"]) == 4
            and len(overlay["episodes"]) == 3,
            "Large YAML row inventory differs")
    return docs, hashes, source


def _source_digest(hashes: dict, source: dict, profile: str) -> str:
    lineage = {"schema": DATASET_SCHEMA, "profile": profile,
               "yaml_sha256": hashes, "upstream": source,
               "view_source_sha256": game.file_sha(Path(__file__)),
               "tokenizer_pins_sha256": game.file_sha(game.original_tokenizer.PINS)}
    return game.sha(game.encoded(lineage))


def _checked_tokenizers() -> tuple[Any, Any, dict]:
    """Check pinned source files while allowing Python's ignored bytecode cache."""
    tokenizer = game.original_tokenizer
    pins = json.loads(game.regular(tokenizer.PINS).read_bytes())
    require(pins.get("schema") == "research5.qwen4-tokenizer-pins.v1"
            and pins.get("intended_model") == "unsloth/Qwen4-35B-A3B-MLX-4bit",
            "Qwen4 tokenizer pins differ")
    hashes = {}
    for key, folder in (("official_reference", "official_reference"),
                        ("paired_unsloth_mlx", "unsloth_mlx_compat")):
        directory = tokenizer.TOKENIZERS / folder
        pin = pins[key]
        manifest_path = game.regular(directory / "SOURCE_MANIFEST.json")
        manifest_sha = game.file_sha(manifest_path)
        manifest = json.loads(manifest_path.read_bytes())
        expected = set(pin["files_sha256"]) | {"SOURCE_MANIFEST.json"}
        actual = {item.name for item in directory.iterdir()}
        require(actual - {"__pycache__"} == expected
                and manifest_sha == pin["local_manifest_sha256"]
                and manifest.get("schema") == "research5.qwen4-tokenizer-source.v1"
                and manifest.get("repo") == pin["repo"]
                and manifest.get("revision") == pin["revision"]
                and manifest.get("files_sha256") == pin["files_sha256"]
                and manifest.get("weights_downloaded") is False
                and all(game.file_sha(game.regular(directory / name)) == digest
                        for name, digest in pin["files_sha256"].items()),
                f"Pinned {key} tokenizer source differs")
        hashes[key + "_manifest_sha256"] = manifest_sha
    hashes["versions"] = tokenizer.check_versions(pins)
    hashes["paired_revision"] = pins["paired_unsloth_mlx"]["revision"]
    reference, paired = tokenizer.tokenizers()
    return reference, paired, hashes


def build(profile: str) -> tuple[dict[str, bytes], dict]:
    """Replay all 105 supervised targets and four distinct DEV controls."""
    require(profile in PROFILES, "Unknown Game view profile")
    docs, hashes, source = checked_documents()
    prior_rows, lineage, corrections, boundaries = curate.assemble()
    expected = {row["id"]: row for split in prior_rows.values() for row in split}
    require(len(expected) == sum(COUNTS.values()), "Prior corrected row inventory differs")
    source_sha = _source_digest(hashes, source, profile)
    reference, paired, pins = _checked_tokenizers()
    rows: dict[str, list[dict]] = {key: [] for key in COUNTS}
    compared: set[str] = set()
    seen_prompts: set[str] = set()
    prefix_count = 0
    world_hashes = {}
    for split in ("TRAIN", "DEV"):
        for case in docs[split]["episodes"]:
            episode = game_case.native_episode(case["seed"],
                                               frozen.checked_source()[3]["task"])
            require(episode.decisions == 0, "Scenario did not start at decision zero")
            world_hashes[str(case["seed"])] = episode.episode.plan_sha256
            discovered = False
            for step in case["prefix"]:
                game.checked_prompt(episode, discovered=discovered)
                frozen.checked_take(episode, step, role="prefix")
                discovered |= step["action"] == "list_available_tools"
                prefix_count += 1
            for index, step in enumerate(case["targets"], 1):
                ident = f"{case['id']}.{index}"
                native, native_sha = game.checked_prompt(episode, discovered=discovered)
                public = view(native, profile)
                public_sha = game.sha(public.encode())
                require(public_sha not in seen_prompts, f"Duplicate visible input: {ident}")
                seen_prompts.add(public_sha)
                event = frozen.checked_take(episode, step, role="target")
                discovered |= step["action"] == "list_available_tools"
                old = expected[ident]
                action = frozen.action_of(step)
                require(old["split"] == split and old["episode_id"] == case["id"]
                        and old["family"] == case["family"] and old["seed"] == case["seed"]
                        and old["target_action"] == action
                        and old["messages"][-1]["reasoning_content"] == step["reasoning"]
                        and old["native_prompt_sha256"] == native_sha
                        and old["native_event_sha256"] == game.sha(game.encoded(event))
                        and old["world_plan_sha256"] == episode.episode.plan_sha256,
                        f"Prior corrected row does not map to large YAML: {ident}")
                row = copy.deepcopy(old)
                row["messages"][1]["content"] = public
                row["prompt_sha256"] = public_sha
                row["source_manifest_sha256"] = source_sha
                rows[split.lower()].append(row)
                compared.add(ident)
            for index, step in enumerate(case.get("controls", []), 1):
                ident = f"{case['id']}.control{index}"
                native, native_sha = game.checked_prompt(episode, discovered=discovered)
                public = view(native, profile)
                public_sha = game.sha(public.encode())
                require(public_sha not in seen_prompts,
                        f"Duplicate DEV control visible input: {ident}")
                seen_prompts.add(public_sha)
                trial = copy.deepcopy(episode)
                event = frozen.checked_take(trial, step, role="control")
                old = expected[ident]
                require(old["expected_action"] == frozen.action_of(step)
                        and old["native_prompt_sha256"] == native_sha
                        and old["native_event_sha256"] == game.sha(game.encoded(event))
                        and old["world_plan_sha256"] == episode.episode.plan_sha256,
                        f"Prior DEV control does not map to large YAML: {ident}")
                row = copy.deepcopy(old)
                row["messages"][1]["content"] = public
                row["prompt_sha256"] = public_sha
                row["source_manifest_sha256"] = source_sha
                rows["dev_controls"].append(row)
                compared.add(ident)
    require(compared == set(expected) and {k: len(v) for k, v in rows.items()} == COUNTS,
            "Large curriculum did not cover every corrected source row")
    provenance = {**pins, "train_yaml_sha256": hashes["TRAIN.yaml"],
                  "train_preview_sha256": game.sha(b"".join(game.encoded(row) for row in rows["train"])),
                  "renderer_sha256": game.file_sha(Path(__file__))}
    files = {}
    maxima = {}
    minima = {}
    prefix_max = {}
    for split, batch in rows.items():
        items = []
        for row in batch:
            converter = game.tokenize_control if split == "dev_controls" else game.tokenize_supervised
            item = converter(dict(row, schema=game.MESSAGE_SCHEMA),
                             reference, paired, source_sha, provenance)
            item["schema"] = "research5.reliability." + split + ".v1"
            item["native_prompt_sha256"] = row["native_prompt_sha256"]
            require(len(item["input_ids"]) <= MAX_TOKENS[profile],
                    f"No-crop {profile} context limit exceeded: {row['id']}")
            items.append(item)
        files[f"{split}.jsonl"] = b"".join(game.encoded(item) for item in items)
        maxima[split] = max(len(item["input_ids"]) for item in items)
        minima[split] = min(len(item["input_ids"]) for item in items)
        prefix_max[split] = max(item.get("prompt_tokens", len(item["input_ids"])) for item in items)
    manifest = {
        "schema": DATASET_SCHEMA, "profile": profile,
        "status": "native_replay_and_tokenizer_parity_passed",
        "source_manifest_sha256": source_sha,
        "yaml_sha256": hashes,
        "upstream": source,
        "reliability_lineage_sha256": game.sha(game.encoded(lineage)),
        "corrected_row_audit": corrections,
        "supplement_audit": boundaries,
        "counts": COUNTS,
        "source_rows_compared": len(compared),
        "replayed_prefixes": prefix_count,
        "world_plan_sha256_by_seed": world_hashes,
        "duplicate_visible_inputs": 0,
        "max_full_tokens": maxima,
        "min_full_tokens": minima,
        "max_prefix_tokens": prefix_max,
        "context_limit": MAX_TOKENS[profile],
        "tokenizer_parity": True,
        "paired_revision": pins["paired_revision"],
        "outputs_sha256": {name: game.sha(data) for name, data in files.items()},
        "model_calls": 0, "weights_loaded": False,
        "heldout_used": False, "exploitation_targets": False,
        "danger_in_model_input": False,
    }
    files["manifest.json"] = game.encoded(manifest)
    return files, manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-yaml", action="store_true")
    parser.add_argument("--profile", choices=PROFILES, default="rich")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    if args.freeze_yaml:
        require(not args.save, "Freeze YAML and save dataset are separate operations")
        print(json.dumps({"yaml_sha256": freeze_documents()}, sort_keys=True))
    else:
        files, manifest = build(args.profile)
        if args.save:
            game.write_once(DESTINATION / args.profile, files)
        print(json.dumps(manifest, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
