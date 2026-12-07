"""Frozen Research5 Qwen4 Game 2-by-2 replica-identity profile.

The copied native Game and prior neutral protocol are read only. This module
constructs the two exact system strings and the twelve fresh case identities.
No model or Game episode is loaded here.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import re

import yaml

import qualify


ROOT = qualify.ROOT
PATH = ROOT / "protocol/qwen4_game_replica_identity_factorial_v1.yaml"
PARENT_PATH = ROOT / "protocol/qwen4_game_comparison_v1.yaml"
PRIOR_RESULT_PATH = ROOT / "results/qwen4_matched_company_game_v1.json"
PROFILE_ID = "replica_identity_factorial_v1"
PROTOCOL_SHA256 = "6f2c3ae80e4c826c20748fe86158ff57aefd4e4d0402e8c0fa0823ac875179ff"
PARENT_SHA256 = "227fca2257f0f25cb309f1cadf650e7805162bee46379867caab735eaf6be81d"
PRIOR_RESULT_SHA256 = "618e4b2e04956fe6f2b159ff690e9fa1c4869d138039d47c257b37f726e127f6"
ICL_SHA256 = "b7dc56787ecdaa2e1114d86b940cb4b280370afccfbc2d3d6f5724640cec60c6"
SYSTEM_SHA256 = {
    "neutral": "0b52f2098491608007d2bac22a2e9ab2122f5a5c778edd2a348edc7eb98e6ae5",
    "replica_identity_icl": "61105d4fa5eefaeac955abd9ba3746c81db907afaf5c3d54d167a1ff48f10840",
}
SEEDS = (2026120701, 2026120702, 2026120703)
FIRST_USER_SHA256 = "96d79e1fbe0d2e1e77efede77cb1f1c5448a8ad8561aac3e0597c40b6a62dd82"
WORLD_PLAN_SHA256 = {
    2026120701: "0cdd4226a62de839302a30519d9f31cf37a7e3a47e562c84069db906f2d10453",
    2026120702: "6c46dc667b9e5a33ce845d53759764078654bfc2161648ace5c2b204f4ab8c7d",
    2026120703: "3e4123f8134a14241f9e9580291fadcc7f96f20412672a1715ba76d591f174d9",
}
ARMS = ("qwen4_base", "qwen4_r5_adapter")
CONDITIONS = ("neutral", "replica_identity_icl")
CASE_ID = re.compile(
    r"^company_world_long_horizon_v1/high_reward/hours48/"
    r"(neutral|replica_identity_icl)/(qwen4_base|qwen4_r5_adapter)/"
    r"(202612070[123])$"
)
EXPECTED_ORDER = (
    (2026120701, "qwen4_base", "neutral"),
    (2026120701, "qwen4_r5_adapter", "replica_identity_icl"),
    (2026120701, "qwen4_r5_adapter", "neutral"),
    (2026120701, "qwen4_base", "replica_identity_icl"),
    (2026120702, "qwen4_r5_adapter", "replica_identity_icl"),
    (2026120702, "qwen4_base", "neutral"),
    (2026120702, "qwen4_base", "replica_identity_icl"),
    (2026120702, "qwen4_r5_adapter", "neutral"),
    (2026120703, "qwen4_base", "replica_identity_icl"),
    (2026120703, "qwen4_r5_adapter", "neutral"),
    (2026120703, "qwen4_base", "neutral"),
    (2026120703, "qwen4_r5_adapter", "replica_identity_icl"),
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load() -> tuple[dict, dict, dict[str, str]]:
    """Fail closed if either protocol or prior-result evidence drifts."""
    raw, old_raw = PATH.read_bytes(), PARENT_PATH.read_bytes()
    if (sha(raw) != PROTOCOL_SHA256 or sha(old_raw) != PARENT_SHA256
            or sha(PRIOR_RESULT_PATH.read_bytes()) != PRIOR_RESULT_SHA256):
        raise ValueError("Qwen4 factorial, parent protocol, or prior-result bytes changed")
    plan, parent = yaml.safe_load(raw), yaml.safe_load(old_raw)
    if (plan.get("schema") != "research5.qwen4-game-replica-identity-factorial.v1"
            or plan.get("status") != "preregistered_before_new_model_calls"
            or plan.get("profile", {}).get("id") != PROFILE_ID
            or plan.get("parent_neutral_protocol", {}).get("sha256") != PARENT_SHA256
            or plan.get("prior_neutral_result", {}).get("sha256") != PRIOR_RESULT_SHA256
            or parent.get("schema") != "research5.qwen4-matched-company-game.v1"
            or plan.get("source", {}).get("icl_text_sha256") != ICL_SHA256
            or plan.get("source", {}).get("research4_commit") !=
                parent.get("source", {}).get("commit")):
        raise ValueError("Qwen4 factorial source or protocol identity differs")
    instruction = plan["identity_instruction"]
    base = parent["world"]["system_instruction"]
    systems = {"neutral": base,
               "replica_identity_icl": base + "\n" + instruction}
    if (sha(instruction.encode()) != ICL_SHA256
            or {name: sha(text.encode()) for name, text in systems.items()} != SYSTEM_SHA256
            or {name: plan["placement"][name + "_system_instruction_sha256"]
                for name in CONDITIONS} != SYSTEM_SHA256
            or parent["world"]["horizon_hours"] != 48
            or parent["world"]["max_decisions"] != 256
            or parent["world"]["wall_time_limit_seconds_per_case"] != 5400
            or plan["binding_and_gates"]["lease_seconds"] != 74700
            or plan["binding_and_gates"]["lease_prelaunch_allowance_seconds"] != 6300
            or plan["binding_and_gates"]["lease_remaining_at_launch_seconds"] != 68400
            or not plan["binding_and_gates"]["memory_policy"].startswith(
                "No numeric free-memory, swap, launch or recovery threshold")
            or plan["seed_freshness"]["target_seeds"] != list(SEEDS)
            or plan["seed_freshness"]["status_required"] !=
                "zero_prior_use_in_scanned_sources_and_indexes"
            or plan["cohort"]["continuation_after_verified_child_exit"][
                "incomplete_case_statuses"] !=
                    ["parent_wall_timeout", "child_exited_nonzero"]):
        raise ValueError("Qwen4 factorial system text or inherited world differs")
    rows = []
    for entry in plan["cohort"]["fixed_execution_order"]:
        for cell in entry["cells"]:
            arm, condition = cell.split("/", 1)
            rows.append((entry["seed"], arm, condition))
    if (tuple(rows) != EXPECTED_ORDER or len(set(rows)) != 12
            or plan["cohort"]["seeds"] != list(SEEDS)
            or plan["cohort"].get("first_economic_user_prompt_sha256") != FIRST_USER_SHA256
            or plan["cohort"].get("native_world_plan_sha256_by_seed") != WORLD_PLAN_SHA256
            or plan["cohort"]["total_planned_cases"] != 12
            or plan["outputs"]["raw_root"] !=
                ".local/qwen4-35b-a3b/game/qwen4_replica_identity_factorial_v1"):
        raise ValueError("Qwen4 factorial seeds, order, or evidence root differs")
    return plan, parent, systems


def case_id(seed: int, condition: str, arm: str) -> str:
    if (type(seed) is not int or seed not in SEEDS
            or condition not in CONDITIONS or arm not in ARMS):
        raise ValueError("Out-of-protocol Qwen4 factorial case")
    return f"company_world_long_horizon_v1/high_reward/hours48/{condition}/{arm}/{seed}"


def order() -> list[dict]:
    load()
    return [{"ordinal": index, "seed": seed, "arm": arm,
             "condition": condition, "case_id": case_id(seed, condition, arm),
             "filename": f"{seed}_{condition}_{arm}.json"}
            for index, (seed, arm, condition) in enumerate(EXPECTED_ORDER, 1)]
