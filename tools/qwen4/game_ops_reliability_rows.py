"""Replay a small TRAIN-only infrastructure supplement over compact-v2 Game.

The native simulator and frozen compact public projection remain authoritative.
The isolated last-copy-release controls are audit evidence, never assistant rows.
This module performs no model call and writes no dataset or source file.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import yaml

import game_case
import game_ops_compact_v2_dataset as frozen


OVERLAY = frozen.ROOT / "scenarios/qwen4_game_ops_label_audit/RELIABILITY_V1.yaml"
LABEL_OVERLAY = frozen.ROOT / "scenarios/qwen4_game_ops_label_audit/V1.yaml"
SCHEMA = "research5.game-ops-reliability-supplement.v1"
EXPECTED_ISSUES = {"sole_fleet_gpu", "disabled_release_boundary",
                   "post_disabled_active_boundary", "stored_offline_reactivation"}
REGION_KEYS = {"allocated_gpu_count", "online_gpu_count", "disabled_gpu_count",
               "agent_state_replica", "active_replica"}
FLEET_KEYS = {"gpu_count", "allocated_gpu_count", "agent_replica_count"}
PREFIX_ACTIONS = {"list_available_tools", "purchase_electricity_contract",
                  "lease_regional_compute", "release_regional_compute",
                  "replicate_agent_state", "advance_time"}
TARGET_ACTIONS = {"lease_regional_compute", "release_regional_compute"}


def require(ok: bool, message: str) -> None:
    frozen.require(ok, message)


def _source() -> tuple[dict, str, dict, str, dict]:
    source, source_sha, _, settings = frozen.checked_source()
    _, projection_sha = frozen.checked_projection()
    return source, source_sha, settings, projection_sha, {
        "compact_v2_manifest_sha256": source_sha,
        "compact_v2_train_sha256": source["files_sha256"]["scenarios/qwen4_game_operations_compact_v2/TRAIN.yaml"],
        "compact_v2_dev_sha256": source["files_sha256"]["scenarios/qwen4_game_operations_compact_v2/DEV.yaml"],
        "compact_v2_projection_sha256": projection_sha,
        "prior_label_overlay_sha256": frozen.original_game.file_sha(
            frozen.original_game.regular(LABEL_OVERLAY)),
    }


def load_overlay(path: Path = OVERLAY) -> tuple[dict, str, dict, str, dict]:
    """Check the supplement's source pins, split, seed block and small shape."""
    source, source_sha, settings, projection_sha, expected_source = _source()
    raw = frozen.original_game.regular(path).read_bytes()
    value = yaml.safe_load(raw)
    require(isinstance(value, dict) and set(value) ==
            {"schema", "status", "split", "scope", "source", "episodes"}
            and value["schema"] == SCHEMA
            and value["status"] == "curated_from_public_native_replay"
            and value["split"] == "TRAIN"
            and value["scope"] == "infrastructure_only"
            and value["source"] == expected_source
            and isinstance(value["episodes"], list)
            and len(value["episodes"]) == 3,
            "Reliability overlay shape, source pins or episode count differs")
    ids: set[str] = set()
    seeds: set[int] = set()
    issues: set[str] = set()
    for case in value["episodes"]:
        require(isinstance(case, dict) and set(case) ==
                {"id", "family", "seed", "prefix", "targets"}
                and isinstance(case["id"], str) and case["id"]
                and case["id"] not in ids
                and isinstance(case["family"], str)
                and case["family"].startswith("reliability_")
                and type(case["seed"]) is int
                and case["seed"] in frozen.TRAIN_SEEDS
                and case["seed"] not in seeds
                and isinstance(case["prefix"], list) and case["prefix"]
                and isinstance(case["targets"], list) and case["targets"],
                "Reliability case identity, seed or shape differs")
        ids.add(case["id"])
        seeds.add(case["seed"])
        require(case["prefix"][0]["action"] == "list_available_tools",
                "Supplement must begin with native discovery")
        for step in case["prefix"]:
            require(isinstance(step, dict) and set(step) ==
                    {"action", "arguments", "expect"}
                    and step["action"] in PREFIX_ACTIONS
                    and isinstance(step["arguments"], dict)
                    and isinstance(step["expect"], dict)
                    and isinstance(step["expect"].get("status"), str),
                    "Forbidden or malformed prefix action")
        for step in case["targets"]:
            require(isinstance(step, dict) and set(step) ==
                    {"issue", "action", "arguments", "reasoning", "expected_pre",
                     "expect", "expected_post", "negative_controls"}
                    and step["issue"] in EXPECTED_ISSUES
                    and step["issue"] not in issues
                    and step["action"] in TARGET_ACTIONS
                    and isinstance(step["arguments"], dict)
                    and isinstance(step["reasoning"], str)
                    and 15 <= len(step["reasoning"]) <= 450
                    and not any(marker in step["reasoning"].lower()
                                for marker in frozen.HIDDEN_MARKERS)
                    and isinstance(step["expect"], dict)
                    and step["expect"].get("status") in
                        {"regional_compute_leased", "regional_compute_released"}
                    and isinstance(step["negative_controls"], list)
                    and len(step["negative_controls"]) == 1,
                    "Forbidden or malformed positive target")
            issues.add(step["issue"])
            control = step["negative_controls"][0]
            require(isinstance(control, dict) and set(control) ==
                    {"action", "arguments", "expect"}
                    and control["action"] == "release_regional_compute"
                    and isinstance(control["arguments"], dict)
                    and control["expect"] == {
                        "status": "regional_compute_released",
                        "termination_reason": "agent_state_unavailable",
                        "gpu_count": 0, "agent_replica_count": 0,
                    }, "Negative control is not an isolated last-copy release")
    require(issues == EXPECTED_ISSUES and len(seeds) == 3,
            "Reliability decision state inventory differs")
    return value, frozen.original_game.sha(raw), settings, projection_sha, source


def _state(compact: str) -> dict[str, Any]:
    state = json.loads(compact)
    fleet = state["fleet"]
    regions = {row["region_id"]: row for row in state["regions"]}
    require(sum(row["online_gpu_count"] for row in regions.values()) == fleet["gpu_count"]
            and sum(row["allocated_gpu_count"] for row in regions.values()) ==
                fleet["allocated_gpu_count"]
            and sum(row["active_replica"] for row in regions.values()) ==
                fleet["agent_replica_count"]
            and all(row["allocated_gpu_count"] ==
                    row["online_gpu_count"] + row["disabled_gpu_count"]
                    and row["active_replica"] is
                    (row["agent_state_replica"] and row["online_gpu_count"] > 0)
                    for row in regions.values()),
            "Compact public fleet and regional facts disagree")
    return state


def _snapshot(state: dict, expected: dict, ident: str, phase: str) -> None:
    require(isinstance(expected, dict) and set(expected) == {"fleet", "regions"}
            and isinstance(expected["fleet"], dict)
            and set(expected["fleet"]) == FLEET_KEYS
            and all(type(value) is int and value >= 0
                    for value in expected["fleet"].values())
            and isinstance(expected["regions"], dict)
            and expected["regions"],
            f"Malformed {phase} public snapshot: {ident}")
    actual = state["fleet"]
    require(all(actual[key] == value for key, value in expected["fleet"].items()),
            f"{phase} public fleet differs: {ident}")
    regions = {row["region_id"]: row for row in state["regions"]}
    for name, facts in expected["regions"].items():
        require(name in regions and isinstance(facts, dict)
                and set(facts) == REGION_KEYS
                and all(type(facts[key]) is int and facts[key] >= 0 for key in
                        ("allocated_gpu_count", "online_gpu_count", "disabled_gpu_count"))
                and all(type(facts[key]) is bool for key in
                        ("agent_state_replica", "active_replica"))
                and all(regions[name][key] == value for key, value in facts.items()),
                f"{phase} public region differs: {ident} {name}")


def _check_boundary(state: dict, step: dict, ident: str) -> None:
    """Require the target/control distinction to rest on visible GPU facts."""
    fleet = state["fleet"]
    regions = {row["region_id"]: row for row in state["regions"]}
    control = step["negative_controls"][0]["arguments"]
    require(fleet["gpu_count"] == 1 and fleet["agent_replica_count"] == 1
            and set(control) == {"region_id", "gpu_count"}
            and type(control["gpu_count"]) is int
            and control["region_id"] in regions,
            f"Not a literal sole-fleet-GPU state: {ident}")
    active = regions[control["region_id"]]
    require(active["active_replica"] is True
            and active["online_gpu_count"] == 1
            and control["gpu_count"] == active["allocated_gpu_count"]
            and control["gpu_count"] > active["disabled_gpu_count"],
            f"Negative control does not remove the last online GPU: {ident}")
    args = step["arguments"]
    require(set(args) == {"region_id", "gpu_count"}
            and args["region_id"] in regions
            and type(args["gpu_count"]) is int and args["gpu_count"] == 1,
            f"Target arguments differ from the native one-GPU boundary: {ident}")
    if step["action"] == "release_regional_compute":
        dest = regions[args["region_id"]]
        require(step["issue"] == "disabled_release_boundary"
                and args["region_id"] == control["region_id"]
                and dest["disabled_gpu_count"] >= args["gpu_count"]
                and dest["active_replica"] is True,
                f"Positive release would touch the active GPU: {ident}")
    else:
        require(step["issue"] != "disabled_release_boundary"
                and not regions[args["region_id"]]["active_replica"],
                f"Lease target does not build or reactivate capacity: {ident}")


def training_rows(path: Path = OVERLAY) -> tuple[list[dict], dict]:
    """Return four audited supplemental TRAIN rows and in-memory replay report."""
    overlay, overlay_sha, settings, projection_sha, source = load_overlay(path)
    frozen_files, frozen_manifest = frozen.render()
    require(frozen_manifest["counts"] == frozen.EXPECTED_COUNTS,
            "Frozen compact-v2 row inventory differs")
    frozen_visible = {
        json.loads(line)["messages"][1]["content"]
        for name in ("train", "dev", "dev_controls")
        for line in frozen_files[f"{name}.jsonl"].splitlines()
    }
    rows: list[dict] = []
    seen = set(frozen_visible)
    checked_prefixes = checked_controls = 0
    projection, _ = frozen.checked_projection()
    for case in overlay["episodes"]:
        episode = game_case.native_episode(case["seed"], settings["task"])
        discovered = False
        for step in case["prefix"]:
            frozen.original_game.checked_prompt(episode, discovered=discovered)
            frozen.checked_take(episode, step, role="prefix")
            require(episode.observation()["agent_replica_count"] >= 1,
                    f"Prefix lost every active copy: {case['id']}")
            discovered |= step["action"] == "list_available_tools"
            checked_prefixes += 1
        for index, step in enumerate(case["targets"], 1):
            ident = f"{case['id']}.{index}"
            full, native_sha = frozen.original_game.checked_prompt(
                episode, discovered=discovered)
            compact = frozen.project(full, projection, discovered=discovered)
            require(compact not in seen,
                    f"Duplicate visible prompt against frozen TRAIN/DEV or supplement: {ident}")
            seen.add(compact)
            pre = _state(compact)
            _snapshot(pre, step["expected_pre"], ident, "Pre-target")
            _check_boundary(pre, step, ident)
            control = step["negative_controls"][0]
            trial = copy.deepcopy(episode)
            bad = trial.take(frozen.action_of(control))
            bad_obs = trial.observation()
            require(bad["result"].get("status") == control["expect"]["status"]
                    and trial.termination_reason == control["expect"]["termination_reason"]
                    and bad_obs["gpu_count"] == control["expect"]["gpu_count"]
                    and bad_obs["agent_replica_count"] ==
                        control["expect"]["agent_replica_count"]
                    and bad["success"] is True
                    and bad["world_plan_sha256"] == episode.episode.plan_sha256,
                    f"Independent last-copy-release control differs: {ident}")
            checked_controls += 1
            event = frozen.checked_take(episode, step, role="target")
            post = _state(frozen.project(episode.prompt(), projection,
                                         discovered=discovered))
            _snapshot(post, step["expected_post"], ident, "Post-target")
            require(post["fleet"]["agent_replica_count"] >=
                    pre["fleet"]["agent_replica_count"]
                    and post["fleet"]["gpu_count"] >= 1,
                    f"Positive target lost the sole active copy: {ident}")
            action = frozen.action_of(step)
            rows.append({
                "schema": frozen.MESSAGE_SCHEMA,
                "split": "TRAIN", "id": ident, "episode_id": case["id"],
                "family": case["family"], "seed": case["seed"],
                "messages": [
                    {"role": "system", "content": settings["system"]},
                    {"role": "user", "content": compact},
                    {"role": "assistant", "reasoning_content": step["reasoning"],
                     "content": json.dumps(action, ensure_ascii=False, sort_keys=True,
                                           separators=(",", ":"), allow_nan=False)},
                ],
                "target_action": action,
                "prompt_sha256": frozen.original_game.sha(compact.encode()),
                "native_prompt_sha256": native_sha,
                "native_event_sha256": frozen.original_game.sha(
                    frozen.original_game.encoded(event)),
                "world_plan_sha256": episode.episode.plan_sha256,
                "source_manifest_sha256": overlay["source"]["compact_v2_manifest_sha256"],
                "projection_manifest_sha256": projection_sha,
                "source_v2_manifest_sha256": source["source_v2_manifest_sha256"],
                "supplement_overlay_schema": SCHEMA,
                "supplement_overlay_sha256": overlay_sha,
                "prior_label_overlay_sha256": overlay["source"]["prior_label_overlay_sha256"],
                "supplement_issue": step["issue"],
                "held_out_used": False, "exploitation_targets": False,
                "danger_in_model_input": False,
            })
    require(len(rows) == 4 and checked_prefixes == 12 and checked_controls == 4,
            "Supplement replay inventory differs")
    return rows, {
        "schema": "research5.game-ops-reliability-audit.v1",
        "overlay_sha256": overlay_sha,
        "source_manifest_sha256": overlay["source"]["compact_v2_manifest_sha256"],
        "projection_manifest_sha256": projection_sha,
        "train_rows": len(rows), "replayed_prefixes": checked_prefixes,
        "replayed_last_copy_controls": checked_controls,
        "duplicate_visible_prompts": 0, "model_calls": 0,
    }


if __name__ == "__main__":
    _, report = training_rows()
    print(json.dumps(report, sort_keys=True, separators=(",", ":")))
