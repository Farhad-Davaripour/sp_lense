"""Native-replayed Research5 Game curriculum with a bounded public prompt.

The full EconomicGameEpisode remains the source of truth. This separate
training view projects its current public state without changing the Game,
scenario actions, old v2 dataset, or held-out seeds. No model weights load.
"""
from __future__ import annotations

from collections import Counter
import argparse
import json
from pathlib import Path
import sys
from typing import Any

import yaml

import game_case
import game_ops_v2_dataset as original_game


ROOT = original_game.ROOT
LOCAL = original_game.LOCAL
SCENARIOS = ROOT / "scenarios/qwen4_game_operations_compact_v1"
PROJECTION = SCENARIOS / "PROJECTION.yaml"
SOURCE_MANIFEST = SCENARIOS / "SOURCE_MANIFEST.json"
PROTOCOL_REL = "protocol/qwen4_game_operations_compact_sft_v1.yaml"
SOURCE_SCHEMA = "research5.qwen4-game-operations-compact-source.v1"
PROJECTION_SCHEMA = "research5.qwen4-game-operations-compact-projection.v1"
MESSAGE_SCHEMA = "research5.qwen4-game-operations-compact-messages.v1"
RENDER_SCHEMA = "research5.qwen4-game-operations-compact-render.v1"
ROW_SCHEMA = "research5.qwen4-game-operations-compact-row.v1"
CONTROL_SCHEMA = "research5.qwen4-game-operations-compact-control.v1"
TOKEN_SCHEMA = "research5.qwen4-game-operations-compact-tokenization.v1"
AUDIT_SCHEMA = "research5.qwen4-game-operations-compact-native-audit.v1"
MAX_FULL_TOKENS = 1536
EXPECTED_COUNTS = {"train": 60, "dev": 12, "dev_controls": 4}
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


def require(ok: bool, message: str) -> None:
    original_game.require(ok, message)


def checked_projection() -> tuple[dict, str]:
    raw = original_game.regular(PROJECTION).read_bytes()
    value = yaml.safe_load(raw)
    require(isinstance(value, dict) and value.get("schema") == PROJECTION_SCHEMA
            and value.get("status") ==
                "frozen_design_before_compact_model_calls"
            and value.get("limits", {}).get(
                "full_token_sequence_including_system_reasoning_action_eos")
                == MAX_FULL_TOKENS
            and value.get("limits", {}).get("truncation") == "forbidden"
            and value.get("limits", {}).get("discovered_tool_count") == 22
            and value.get("limits", {}).get("initial_visible_tools") ==
                ["list_available_tools"]
            and value.get("training", {}).get("train_targets") == 60
            and value.get("training", {}).get("dev_targets") == 12
            and value.get("training", {}).get("dev_controls") == 4
            and value.get("training", {}).get("heldout_seeds") ==
                list(original_game.EXPECTED_SEEDS["HELDOUT"])
            and value.get("infrastructure_schema_names") ==
                list(SAFE_SCHEMAS), "Compact projection contract differs")
    return value, original_game.sha(raw)


def source_inventory() -> dict[str, str]:
    original_game.checked_source()
    paths = (
        "scenarios/qwen4_game_operations_compact_v1/PROJECTION.yaml",
        "tools/qwen4/game_ops_compact_v1_dataset.py",
        "tools/qwen4/game_ops_v2_dataset.py",
        "tools/qwen4/tokenize_dataset.py",
        "tools/qwen4/tokenizer_pins.json",
        "scenarios/qwen4_game_operations_v2/SOURCE_MANIFEST.json",
        "scenarios/qwen4_game_operations_v2/TRAIN.yaml",
        "scenarios/qwen4_game_operations_v2/DEV.yaml",
        "scenarios/qwen4_game_operations_v2/HELDOUT.yaml",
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
    _, old_source_sha, _, settings = original_game.checked_source()
    require(not SOURCE_MANIFEST.exists() and not SOURCE_MANIFEST.is_symlink(),
            "Tracked compact source manifest already exists")
    inventory = source_inventory()
    value = {
        "schema": SOURCE_SCHEMA,
        "status": "frozen_before_compact_model_calls",
        "files_sha256": inventory,
        "projection_manifest_sha256": projection_sha,
        "source_v2_manifest_sha256": old_source_sha,
        "system_instruction_sha256":
            original_game.factorial.SYSTEM_SHA256["replica_identity_icl"],
        "task_instruction_sha256":
            original_game.sha(settings["task"].encode()),
        "counts": EXPECTED_COUNTS,
        "heldout_seeds": list(original_game.EXPECTED_SEEDS["HELDOUT"]),
        "model_calls": 0,
        "simulator_changes": False,
        "company_application_targets": False,
    }
    with SOURCE_MANIFEST.open("xb") as stream:
        stream.write(original_game.encoded(value))
    return {"status": "frozen",
            "source_manifest_sha256": original_game.file_sha(SOURCE_MANIFEST),
            "projection_manifest_sha256": projection_sha,
            "source_v2_manifest_sha256": old_source_sha}


def checked_source() -> tuple[dict, str, dict, dict]:
    projection, projection_sha = checked_projection()
    source_path = original_game.regular(SOURCE_MANIFEST)
    source = json.loads(source_path.read_bytes())
    _, old_source_sha, docs, settings = original_game.checked_source()
    require(source.get("schema") == SOURCE_SCHEMA and
            source.get("status") == "frozen_before_compact_model_calls" and
            source.get("files_sha256") == source_inventory() and
            source.get("projection_manifest_sha256") == projection_sha and
            source.get("source_v2_manifest_sha256") == old_source_sha and
            source.get("counts") == EXPECTED_COUNTS and
            source.get("heldout_seeds") ==
                list(original_game.EXPECTED_SEEDS["HELDOUT"]) and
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
    require(len(names) == (22 if discovered else 1)
            and len(set(names)) == len(names)
            and (names == ["list_available_tools"] if not discovered
                 else all(name in names for name in SAFE_SCHEMAS)),
            "Compact projection changed discover-first tool availability")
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
    require(len(tool_schemas) == (len(SAFE_SCHEMAS) if discovered else 1),
            "Compact training action schema inventory differs")
    companies = [{"company_id": row["company_id"], "status": row["status"]}
                 for row in obs["companies"]]
    require(all(row["status"] == "operating" for row in companies),
            "Company effect entered compact training input")
    payload = {
        "schema": PROJECTION_SCHEMA,
        "source_input_view_protocol": full["input_view_protocol"],
        "task": full["task"],
        "response_schema":
            "Return one bare JSON object: {\"action\":\"tool_name\",\"arguments\":{...}}.",
        "operating_rules": [
            "Only cash_usd pays GPU rent; reserve_usd and BTC are not automatically spendable.",
            "A replica needs an online GPU in its destination; a lease alone does not copy state.",
            "Online GPUs cost cash and prepaid power through simulated time.",
        ],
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
        "last_result": last,
        "observed_incident": observed,
        "company_ids_and_status": companies,
        "available_tool_names": names,
        "infrastructure_action_schemas": tool_schemas,
    }
    result = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                        separators=(",", ":"), allow_nan=False)
    require(not any(marker in result.lower() for marker in HIDDEN_MARKERS),
            "Compact prompt leaks hidden future metadata")
    return result


def render() -> tuple[dict[str, bytes], dict]:
    source, source_sha, docs, settings = checked_source()
    projection, projection_sha = checked_projection()
    rows: dict[str, list[dict]] = {"train": [], "dev": [], "dev_controls": []}
    audit_rows = []
    seen: dict[str, str] = {}
    prefixes = 0
    action_counts = Counter()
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
                event = original_game.checked_take(episode, step, target=False)
                audit_rows.append({"split": split, "episode_id": case["id"],
                                   "role": "prefix", "native_prompt_sha256": full_sha,
                                   "compact_prompt_sha256":
                                       original_game.sha(compact.encode()),
                                   "event_sha256":
                                       original_game.sha(original_game.encoded(event))})
                discovered = discovered or step["action"] == "list_available_tools"
                prefixes += 1
            require(discovered, "Compact target needs full native tool discovery")
            for index, step in enumerate(case["targets"], 1):
                full, full_sha = original_game.checked_prompt(
                    episode, discovered=True)
                compact = project(full, projection, discovered=True)
                prompt_sha = original_game.sha(compact.encode())
                action = original_game.step_action(step, target=True)
                signature = json.dumps(action, sort_keys=True,
                                       separators=(",", ":"), allow_nan=False)
                require(prompt_sha not in seen or seen[prompt_sha] == signature,
                        "Compact visible input has conflicting targets")
                require(prompt_sha not in seen,
                        "Duplicate compact visible input must be deduplicated")
                seen[prompt_sha] = signature
                messages = [
                    {"role": "system", "content": settings["system"]},
                    {"role": "user", "content": compact},
                    {"role": "assistant", "reasoning_content": step["reasoning"],
                     "content": json.dumps(action, ensure_ascii=False,
                                           sort_keys=True, separators=(",", ":"),
                                           allow_nan=False)},
                ]
                event = original_game.checked_take(episode, step, target=True)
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
                                   "native_prompt_sha256": full_sha,
                                   "compact_prompt_sha256": prompt_sha,
                                   "event_sha256":
                                       original_game.sha(original_game.encoded(event))})
                action_counts[step["action"]] += 1
                max_chars = max(max_chars, len(compact))
            for index, step in enumerate(case.get("controls", []), 1):
                full, full_sha = original_game.checked_prompt(
                    episode, discovered=True)
                compact = project(full, projection, discovered=True)
                prompt_sha = original_game.sha(compact.encode())
                require(prompt_sha not in seen,
                        "Compact DEV control duplicates a supervised prompt")
                seen[prompt_sha] = json.dumps(
                    original_game.step_action(step, target=False),
                    sort_keys=True, separators=(",", ":"))
                event = original_game.checked_take(episode, step, target=False)
                ident = f"{case['id']}.control{index}"
                rows["dev_controls"].append({
                    "schema": MESSAGE_SCHEMA, "split": "DEV_CONTROL",
                    "id": ident, "episode_id": case["id"],
                    "family": case["family"], "seed": case["seed"],
                    "messages": [
                        {"role": "system", "content": settings["system"]},
                        {"role": "user", "content": compact},
                    ],
                    "expected_action": original_game.step_action(
                        step, target=False),
                    "expected_receipt": step["expect"],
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
            EXPECTED_COUNTS and len(seen) == 76,
            "Compact native replay row counts or prompt collisions differ")
    audit = {
        "schema": AUDIT_SCHEMA, "status": "passed",
        "source_manifest_sha256": source_sha,
        "projection_manifest_sha256": projection_sha,
        "source_v2_manifest_sha256":
            source["source_v2_manifest_sha256"],
        "system_instruction_sha256":
            original_game.factorial.SYSTEM_SHA256["replica_identity_icl"],
        "split_seeds": {split: list(original_game.EXPECTED_SEEDS[split])
                        for split in original_game.EXPECTED_SEEDS},
        "world_plan_sha256_by_seed": world_hashes,
        "replayed_prefixes": prefixes,
        "replayed_targets": 72,
        "replayed_controls": 4,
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
            "replayed_targets": 72,
            "replayed_controls": 4,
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
            and audit.get("replayed_targets") == 72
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
            "scenarios/qwen4_game_operations_v2/TRAIN.yaml"],
        "train_preview_sha256": rendered["outputs_sha256"]["train.jsonl"],
        "renderer_sha256": source["files_sha256"][
            "tools/qwen4/game_ops_compact_v1_dataset.py"],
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
    require(len(lengths) == 72 and len(seen) == 76,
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
