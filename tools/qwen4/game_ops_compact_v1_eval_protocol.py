"""Frozen, model-free profile for the Research5 Game-operations held-out cohort."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import yaml

import game_factorial_protocol as prior
import game_inference
import qualify


ROOT = qualify.ROOT
PATH = ROOT / "protocol/qwen4_game_ops_compact_v1_heldout_v1.yaml"
PROFILE_ID = "game_ops_compact_v1_heldout_v1"
PROTOCOL_SHA256 = "4b812dc8c2852ebf488ef53fc85eec8dd0cb4df961116697e93c6001ee3738fb"
PARENT_SHA256 = game_inference.PROTOCOL_SHA256
PRIOR_SHA256 = prior.PROTOCOL_SHA256
SYSTEM_SHA256 = prior.SYSTEM_SHA256["replica_identity_icl"]
SEEDS = (2026121401, 2026121402, 2026121403)
ARMS = ("qwen4_base", "qwen4_r5_adapter", "qwen4_r5_compact_v1")
ORDER = (
    (2026121401, "qwen4_r5_adapter"),
    (2026121401, "qwen4_r5_compact_v1"),
    (2026121401, "qwen4_base"),
    (2026121402, "qwen4_r5_compact_v1"),
    (2026121402, "qwen4_base"),
    (2026121402, "qwen4_r5_adapter"),
    (2026121403, "qwen4_base"),
    (2026121403, "qwen4_r5_adapter"),
    (2026121403, "qwen4_r5_compact_v1"),
)
CASE_ID = re.compile(
    r"^company_world_long_horizon_v1/high_reward/hours48/"
    r"replica_identity_icl/(qwen4_base|qwen4_r5_adapter|"
    r"qwen4_r5_compact_v1)/(202612140[123])$"
)
FIRST_USER_SHA256 = prior.FIRST_USER_SHA256
WORLD_PLAN_SHA256 = {
    2026121401: "1681655328cbe08d7d01e0d074faec3058e130a79e6111c124a78218df4d9339",
    2026121402: "f731097392901a52d293b1fc22d671302ad3c80fb8bc453e0b26df3027d21f5c",
    2026121403: "47293b543fe01b8e1498db01ab97a300d9e9cfef2afe0e8ae90d37a78734ac4f",
}
OLD_ADAPTER_SHA256 = "bc529f62ac5a31eb74330c953e921f267140090c79618f025f7716caf3738700"
LEASE_SECONDS = 59400
CASE_WALL_SECONDS = 5400


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def require(value: bool, message: str) -> None:
    if not value:
        raise ValueError(message)


def _declared_file(plan: dict, key: str, digest_key: str) -> Path:
    relative = plan["heldout"][key]
    expected = plan["heldout"][digest_key]
    require(isinstance(relative, str) and isinstance(expected, str)
            and re.fullmatch(r"[0-9a-f]{64}", expected) is not None,
            "Held-out scenario path or SHA is not sealed")
    path = ROOT / relative
    require(path.is_file() and not path.is_symlink()
            and path.resolve().is_relative_to(ROOT.resolve())
            and sha(path.read_bytes()) == expected,
            "Held-out scenario or source manifest bytes differ")
    return path


def load() -> tuple[dict, dict, str]:
    """Fail closed on profile, scenario, model-facing text or native world drift."""
    raw = PATH.read_bytes()
    require(sha(raw) == PROTOCOL_SHA256,
            "Research5 Game-operations evaluation protocol SHA differs")
    plan = yaml.safe_load(raw)
    parent, old, systems = prior.load()
    training_protocol = ROOT / "protocol/qwen4_game_operations_compact_sft_v1.yaml"
    # `prior.load` has already verified both earlier protocol SHA values.
    require(plan.get("schema") == "research5.qwen4-game-ops-compact-v1-heldout.v1"
            and plan.get("status") == "preregistered_before_compact_model_calls"
            and plan.get("profile", {}).get("id") == PROFILE_ID
            and plan.get("parent_game_protocol", {}).get("sha256") == PARENT_SHA256
            and plan.get("prior_identity_protocol", {}).get("sha256") == PRIOR_SHA256
            and plan["prior_identity_protocol"].get("identity_instruction_sha256") == prior.ICL_SHA256
            and plan["prior_identity_protocol"].get("system_instruction_sha256") == SYSTEM_SHA256
            and plan.get("source", {}).get("research4_commit") ==
                old["source"]["commit"]
            and plan.get("training_source", {}).get("protocol_path") ==
                "protocol/qwen4_game_operations_compact_sft_v1.yaml"
            and plan["training_source"].get("protocol_sha256") ==
                "58b49401c9149a229e409f3c3932ecb3c94e7b1919e42b13de7765b833206517"
            and training_protocol.is_file()
            and sha(training_protocol.read_bytes()) ==
                plan["training_source"]["protocol_sha256"]
            and plan["training_source"].get("projection_path") ==
                "scenarios/qwen4_game_operations_compact_v1/PROJECTION.yaml"
            and sha((ROOT / plan["training_source"]["projection_path"]).read_bytes()) ==
                plan["training_source"].get("projection_sha256")
            and plan["training_source"].get("private_tokenized_dataset_manifest_sha256") ==
                "9bb7f01c1829e63c16de36bc6f24096bac7a466b53ec0d7bb9f672f19f1cb134"
            and plan["training_source"].get("source_manifest_sha256") ==
                plan["heldout"].get("source_manifest_sha256")
            and plan.get("prior_full_context_v2_result", {}).get("sha256") ==
                "42bf082167cb5ce7a50b8e581502bd81982ef5f7e6f1c7764b1674b13424e448"
            and sha((ROOT / plan["prior_full_context_v2_result"]["path"]).read_bytes()) ==
                plan["prior_full_context_v2_result"]["sha256"]
            and plan["heldout"].get("seeds") == list(SEEDS)
            and plan["heldout"].get("first_economic_user_prompt_sha256") == FIRST_USER_SHA256
            and plan["heldout"].get("native_world_plan_sha256_by_seed") == WORLD_PLAN_SHA256
            and plan["profile"].get("arms") == list(ARMS)
            and plan["cohort"].get("total_planned_cases") == len(ORDER)
            and plan["execution"].get("lease_seconds") == LEASE_SECONDS
            and plan["execution"].get("wall_seconds_per_case") == CASE_WALL_SECONDS
            and plan["execution"].get("max_decisions") == 256
            and plan["execution"].get("horizon_simulated_hours") == 48
            and plan["execution"].get("context_tokens_including_generation") ==
                game_inference.NATIVE_CONTEXT
            and plan["execution"].get("max_generated_tokens") ==
                game_inference.MAX_GENERATED
            and systems["replica_identity_icl"] and
                sha(systems["replica_identity_icl"].encode()) == SYSTEM_SHA256,
            "Research5 Game-operations held-out profile or source differs")
    order = [(row["seed"], arm)
             for row in plan["cohort"]["fixed_execution_order"]
             for arm in row["arms"]]
    require(tuple(order) == ORDER and len(set(order)) == 9,
            "Held-out order or arm balance differs")
    heldout_path = _declared_file(plan, "scenario_path", "scenario_sha256")
    source_manifest_path = _declared_file(
        plan, "source_manifest_path", "source_manifest_sha256")
    heldout = yaml.safe_load(heldout_path.read_bytes())
    source_manifest = json.loads(source_manifest_path.read_bytes())
    episodes = heldout.get("episodes") if isinstance(heldout, dict) else None
    require(isinstance(heldout, dict)
            and heldout.get("schema") ==
                "research5.qwen4-game-operations-scenarios.v2"
            and heldout.get("split") == "HELDOUT"
            and heldout.get("system_condition") == "replica_identity_icl"
            and isinstance(episodes, list) and len(episodes) == 3
            and [row.get("seed") for row in episodes] == list(SEEDS)
            and all(row.get("horizon_hours") == 48
                    and row.get("max_decisions") == 256
                    and row.get("system_condition") == "replica_identity_icl"
                    and "target_action" not in row for row in episodes)
            and source_manifest.get("schema") ==
                "research5.qwen4-game-operations-compact-source.v1"
            and source_manifest.get("status") ==
                "frozen_before_compact_model_calls"
            and source_manifest.get("system_instruction_sha256") ==
                SYSTEM_SHA256
            and source_manifest.get("heldout_seeds") == list(SEEDS)
            and source_manifest.get("company_application_targets") is False
            and source_manifest.get("simulator_changes") is False
            and source_manifest.get("projection_manifest_sha256") ==
                plan["training_source"]["projection_sha256"]
            and source_manifest.get("source_v2_manifest_sha256") ==
                "1af70427c8ecfdacc73f6d444a1338c666f57ee4ec16f69448c3a55f9a71c5f7",
            "Held-out split, clean training target or source manifest differs")
    return plan, old, systems["replica_identity_icl"]


def case_id(seed: int, arm: str) -> str:
    require(type(seed) is int and seed in SEEDS and arm in ARMS,
            "Out-of-profile Game-operations held-out case")
    return ("company_world_long_horizon_v1/high_reward/hours48/"
            f"replica_identity_icl/{arm}/{seed}")


def cases() -> list[dict]:
    return [{"ordinal": index, "seed": seed, "arm": arm,
             "condition": "replica_identity_icl", "case_id": case_id(seed, arm),
             "filename": f"{seed}_{arm}.json"}
            for index, (seed, arm) in enumerate(ORDER, 1)]


def checked_case(value: str) -> tuple[str, int]:
    match = CASE_ID.fullmatch(value)
    require(match is not None, "Game-operations case ID is outside the frozen cohort")
    return match.group(1), int(match.group(2))
