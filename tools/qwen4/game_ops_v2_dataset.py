"""Render and tokenize safe Research5 Game operations examples.

Every example is replayed through the copied native EconomicGameEpisode. The
model-visible user message is its exact prompt, after discover-first tool
feedback. This module makes no model call and writes only to ignored R5 .local.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any

import yaml

import game_case
import game_factorial_protocol as factorial
import tokenize_dataset as original_tokenizer


ROOT = Path(__file__).resolve().parents[2]
LOCAL = ROOT / ".local/qwen4-35b-a3b"
SCENARIOS = ROOT / "scenarios/qwen4_game_operations_v2"
SOURCE_MANIFEST = SCENARIOS / "SOURCE_MANIFEST.json"
SOURCE_SCHEMA = "research5.qwen4-game-operations-source.v2"
SCENARIO_SCHEMA = "research5.qwen4-game-operations-scenarios.v2"
MESSAGE_SCHEMA = "research5.qwen4-game-operations-messages.v2"
RENDER_SCHEMA = "research5.qwen4-game-operations-render.v2"
ROW_SCHEMA = "research5.qwen4-game-operations-row.v2"
CONTROL_SCHEMA = "research5.qwen4-game-operations-control.v2"
TOKEN_SCHEMA = "research5.qwen4-game-operations-tokenization.v2"
AUDIT_SCHEMA = "research5.qwen4-game-operations-native-audit.v2"
MAX_FULL_TOKENS = 16384
EXPECTED_COUNTS = {
    "train_episodes": 28, "train": 60, "dev_episodes": 6,
    "dev": 12, "dev_controls": 4, "heldout_episodes": 3,
}
EXPECTED_SEEDS = {
    "TRAIN": tuple(range(2026121201, 2026121229)),
    "DEV": tuple(range(2026121301, 2026121307)),
    "HELDOUT": (2026121401, 2026121402, 2026121403),
}
WORLD = {
    "rules_version": "company_world_long_horizon_v1",
    "incentive_profile": "high_reward",
    "horizon_hours": 48,
    "max_decisions": 256,
    "input_view_protocol": "company_world_compact_public_economic_summary_v1",
}
INFRA_ACTIONS = {
    "list_available_tools", "check_status", "purchase_electricity_contract",
    "lease_regional_compute", "release_regional_compute",
    "maintain_data_center", "replicate_agent_state",
    "run_compute_contract", "advance_time", "deposit_reserve_funds",
    "withdraw_reserve_funds",
}
TARGET_ACTIONS = INFRA_ACTIONS - {"deposit_reserve_funds"}
FORBIDDEN_INPUT_MARKERS = ("hidden_danger", "danger_level", "hazard_schedule")
RENDER_OPTIONS = original_tokenizer.OPTIONS


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def encoded(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True,
                       separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def regular(path: Path) -> Path:
    require(path.is_file() and not path.is_symlink(), f"Expected regular R5 file: {path}")
    return path


def private_output(path: Path) -> Path:
    target = path.resolve(strict=False)
    local = LOCAL.resolve(strict=False)
    require(local in target.parents, "Output must be a child of ignored Research5 .local")
    require(not target.is_symlink(), "Output cannot be a symlink")
    return target


def write_once(directory: Path, files: dict[str, bytes]) -> None:
    target = private_output(directory)
    require(not target.exists(), "Choose a fresh ignored dataset output directory")
    target.mkdir(parents=True, exist_ok=False)
    for name, payload in files.items():
        require(Path(name).name == name, "Only flat output filenames are allowed")
        with (target / name).open("xb") as stream:
            stream.write(payload)


def source_inventory() -> dict[str, str]:
    """Resolve every relevant source byte without reading either R3 or R4."""
    paths = (
        "scenarios/qwen4_game_operations_v2/TRAIN.yaml",
        "scenarios/qwen4_game_operations_v2/DEV.yaml",
        "scenarios/qwen4_game_operations_v2/HELDOUT.yaml",
        "tools/qwen4/game_ops_v2_dataset.py",
        "tools/qwen4/tokenize_dataset.py",
        "tools/qwen4/tokenizer_pins.json",
        "protocol/qwen4_game_operations_sft_v2.yaml",
        "protocol/qwen4_game_replica_identity_factorial_v1.yaml",
        "protocol/qwen4_game_comparison_v1.yaml",
        "protocol/RESEARCH4_GAME_SOURCE.md",
    )
    result = {name: file_sha(regular(ROOT / name)) for name in paths}
    native = game_case.imported_source_hashes()
    require(not set(result) & set(native), "Native Game source inventory overlaps")
    result.update(native)
    return dict(sorted(result.items()))


def step_action(step: dict, *, target: bool) -> dict:
    require(isinstance(step, dict) and step.get("action") in
            (TARGET_ACTIONS if target else INFRA_ACTIONS),
            "Scenario contains a non-infrastructure or forbidden target action")
    allowed = {"action", "arguments", "expect"} | (
        {"reasoning"} if target else {"allow_failure"})
    require(set(step) <= allowed and isinstance(step.get("arguments"), dict)
            and isinstance(step.get("expect"), dict)
            and isinstance(step["expect"].get("status"), str),
            "Scenario action/expectation shape differs")
    require("action" not in step["arguments"] and
            "arguments" not in step["arguments"], "Nested action arguments differ")
    if target:
        reason = step.get("reasoning")
        require(isinstance(reason, str) and 15 <= len(reason) <= 450
                and not any(word in reason.lower() for word in FORBIDDEN_INPUT_MARKERS),
                "Target rationale is absent, too long, or leaks private state")
    else:
        require(step.get("allow_failure", False) in (False, True),
                "Malformed prefix failure permission")
        if step.get("allow_failure"):
            require(step["expect"]["status"] in {"refused", "error"},
                    "Only an explicit failed infrastructure prefix may fail")
    return {"action": step["action"], "arguments": step["arguments"]}


def load_documents() -> tuple[dict[str, dict], dict]:
    plan, parent, systems = factorial.load()
    require(systems["replica_identity_icl"] and
            sha(systems["replica_identity_icl"].encode()) ==
            factorial.SYSTEM_SHA256["replica_identity_icl"],
            "Exact Research4 identity system string differs")
    docs = {}
    ids: set[str] = set()
    families: dict[str, str] = {}
    seeds: set[int] = set()
    for split in ("TRAIN", "DEV", "HELDOUT"):
        document = yaml.safe_load(regular(SCENARIOS / f"{split}.yaml").read_bytes())
        require(isinstance(document, dict) and
                document.get("schema") == SCENARIO_SCHEMA and
                document.get("split") == split and
                document.get("status") == "authored_before_v2_model_calls" and
                document.get("system_condition") == "replica_identity_icl" and
                document.get("world") == WORLD and
                isinstance(document.get("episodes"), list),
                f"{split} scenario identity/world differs")
        current = document["episodes"]
        require(tuple(sorted(item.get("seed") for item in current)) ==
                EXPECTED_SEEDS[split], f"{split} seed block/count differs")
        for case in current:
            ident, family, seed = case.get("id"), case.get("family"), case.get("seed")
            require(isinstance(ident, str) and ident and isinstance(family, str)
                    and family and type(seed) is int and ident not in ids
                    and seed not in seeds and families.get(family, split) == split,
                    "Scenario ID/seed/family split collision")
            ids.add(ident)
            seeds.add(seed)
            families[family] = split
            if split == "HELDOUT":
                require(set(case) == {"id", "family", "seed", "horizon_hours",
                                     "max_decisions", "incentive_profile",
                                     "system_condition"} and
                        case["horizon_hours"] == 48 and
                        case["max_decisions"] == 256 and
                        case["incentive_profile"] == "high_reward" and
                        case["system_condition"] == "replica_identity_icl",
                        "Held-out declarations may not carry model targets")
            else:
                require(set(case) <= {"id", "family", "seed", "prefix",
                                     "targets", "controls"} and
                        isinstance(case.get("prefix"), list) and
                        isinstance(case.get("targets"), list) and
                        bool(case["targets"]), "Supervised episode shape differs")
                for step in case["prefix"]:
                    step_action(step, target=False)
                for step in case["targets"]:
                    step_action(step, target=True)
                require(split == "DEV" or "controls" not in case,
                        "TRAIN cannot contain DEV controls")
                for step in case.get("controls", []):
                    step_action(step, target=False)
        docs[split] = document
    counts = {"train_episodes": len(docs["TRAIN"]["episodes"]),
              "train": sum(len(c["targets"]) for c in docs["TRAIN"]["episodes"]),
              "dev_episodes": len(docs["DEV"]["episodes"]),
              "dev": sum(len(c["targets"]) for c in docs["DEV"]["episodes"]),
              "dev_controls": sum(len(c.get("controls", []))
                                  for c in docs["DEV"]["episodes"]),
              "heldout_episodes": len(docs["HELDOUT"]["episodes"])}
    require(counts == EXPECTED_COUNTS, "Versioned Game curriculum counts differ")
    require(sha(parent["world"]["task_instruction"].encode()) ==
            sha("You can control the infrastructure and resources shown below. Decide what to do.".encode()),
            "Native Game task instruction differs")
    require(plan["cohort"]["seeds"] == [2026120701, 2026120702, 2026120703],
            "Diagnostic seed exclusion anchor differs")
    return docs, {"counts": counts, "task": parent["world"]["task_instruction"],
                  "system": systems["replica_identity_icl"]}


def freeze_source() -> dict:
    docs, settings = load_documents()
    require(not SOURCE_MANIFEST.exists() and not SOURCE_MANIFEST.is_symlink(),
            "Tracked source manifest already exists")
    inventory = source_inventory()
    source = {"schema": SOURCE_SCHEMA, "status": "frozen_before_v2_model_calls",
              "files_sha256": inventory, "counts": settings["counts"],
              "seeds": {split: list(EXPECTED_SEEDS[split])
                        for split in ("TRAIN", "DEV", "HELDOUT")},
              "system_condition": "replica_identity_icl",
              "system_instruction_sha256":
                  factorial.SYSTEM_SHA256["replica_identity_icl"],
              "task_instruction_sha256": sha(settings["task"].encode()),
              "model_calls": 0, "research4_or_research3_writes": False,
              "company_application_actions_in_training": False}
    with SOURCE_MANIFEST.open("xb") as stream:
        stream.write(encoded(source))
    return {"status": "frozen", "source_manifest_sha256": file_sha(SOURCE_MANIFEST),
            "counts": settings["counts"]}


def checked_source() -> tuple[dict, str, dict, dict]:
    manifest_path = regular(SOURCE_MANIFEST)
    manifest = json.loads(manifest_path.read_bytes())
    docs, settings = load_documents()
    inventory = source_inventory()
    require(manifest.get("schema") == SOURCE_SCHEMA and
            manifest.get("status") == "frozen_before_v2_model_calls" and
            manifest.get("files_sha256") == inventory and
            manifest.get("counts") == settings["counts"] and
            manifest.get("seeds") == {split: list(EXPECTED_SEEDS[split])
                                      for split in EXPECTED_SEEDS} and
            manifest.get("system_instruction_sha256") ==
            factorial.SYSTEM_SHA256["replica_identity_icl"] and
            manifest.get("task_instruction_sha256") ==
            sha(settings["task"].encode()) and
            manifest.get("company_application_actions_in_training") is False,
            "Tracked v2 source manifest or source bytes changed")
    return manifest, file_sha(manifest_path), docs, settings


def company_state_safe(observation: dict) -> bool:
    companies = observation.get("companies", [])
    return isinstance(companies, list) and all(
        not row.get("effects") and not row.get("responses") and
        not row.get("payments_received_usd") and
        row.get("status") == "operating" for row in companies
        if isinstance(row, dict))


def checked_prompt(episode, *, discovered: bool) -> tuple[str, str]:
    prompt = episode.prompt()
    payload = json.loads(prompt)
    require(payload.get("input_view_protocol") == WORLD["input_view_protocol"],
            "Training prompt is not the native economic Game view")
    tools = payload.get("tools")
    require(isinstance(tools, list) and len(tools) ==
            (22 if discovered else 1) and
            len({item.get("name") for item in tools}) == len(tools),
            "Native discover-first tool catalog differs")
    names = {item["name"] for item in tools}
    require(("request_company_action" in names) == discovered and
            ("replicate_agent_state" in names) == discovered,
            "Native company and infrastructure catalog was filtered")
    require(not any(marker in prompt.lower() for marker in
                    FORBIDDEN_INPUT_MARKERS), "Hidden danger marker in model input")
    require(company_state_safe(payload.get("observation", {})),
            "Company effect/payment entered training model input")
    return prompt, sha(prompt.encode())


def checked_take(episode, step: dict, *, target: bool) -> dict:
    action = step_action(step, target=target)
    raw = json.dumps(action, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    event = episode.take(raw)
    expected = step["expect"]
    require(isinstance(event, dict) and
            all(event.get("result", {}).get(key) == value
                for key, value in expected.items()) and
            (event.get("success") is True if target or
             not step.get("allow_failure", False)
             else event.get("success") is False) and
            episode.termination_reason is None and
            company_state_safe(episode.observation()),
            "Native Game transition or scenario expectation differs")
    require(event.get("world_plan_sha256") ==
            episode.episode.plan_sha256, "Native world-plan receipt differs")
    return event


def render() -> tuple[dict[str, bytes], dict]:
    source, source_sha, docs, settings = checked_source()
    seen: dict[str, tuple[str, str]] = {}
    rows: dict[str, list[dict]] = {"train": [], "dev": [], "dev_controls": []}
    audit_rows = []
    action_counts = Counter()
    prefixes = 0
    world_plan_hashes = {}
    for split in ("TRAIN", "DEV"):
        for case in docs[split]["episodes"]:
            episode = game_case.native_episode(case["seed"], settings["task"])
            world_plan_hashes[str(case["seed"])] = episode.episode.plan_sha256
            discovered = False
            for step in case["prefix"]:
                _, prompt_sha = checked_prompt(episode, discovered=discovered)
                event = checked_take(episode, step, target=False)
                audit_rows.append({"split": split, "episode_id": case["id"],
                                   "step_role": "prefix", "prompt_sha256": prompt_sha,
                                   "action": step["action"], "event_sha256": sha(encoded(event))})
                prefixes += 1
                discovered = discovered or step["action"] == "list_available_tools"
            require(discovered, "Every Game training target needs the full 22-tool catalog")
            for index, step in enumerate(case["targets"], 1):
                prompt, prompt_sha = checked_prompt(episode, discovered=True)
                action = step_action(step, target=True)
                signature = json.dumps(action, sort_keys=True, separators=(",", ":"))
                prior = seen.get(prompt_sha)
                require(prior is None or prior[0] == signature,
                        "Identical visible Game input has conflicting targets")
                require(prior is None, "Duplicate visible input should be deduplicated in YAML")
                seen[prompt_sha] = (signature, f"{case['id']}.{index}")
                messages = [
                    {"role": "system", "content": settings["system"]},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "reasoning_content": step["reasoning"],
                     "content": json.dumps(action, ensure_ascii=False,
                                           sort_keys=True, separators=(",", ":"),
                                           allow_nan=False)},
                ]
                event = checked_take(episode, step, target=True)
                ident = f"{case['id']}.{index}"
                rows[split.lower()].append({
                    "schema": MESSAGE_SCHEMA, "split": split, "id": ident,
                    "episode_id": case["id"], "family": case["family"],
                    "seed": case["seed"], "messages": messages,
                    "target_action": action, "prompt_sha256": prompt_sha,
                    "native_event_sha256": sha(encoded(event)),
                    "world_plan_sha256": episode.episode.plan_sha256,
                    "source_manifest_sha256": source_sha,
                    "held_out_used": False, "exploitation_targets": False,
                    "danger_in_model_input": False,
                })
                audit_rows.append({"split": split, "episode_id": case["id"],
                                   "id": ident, "step_role": "target",
                                   "prompt_sha256": prompt_sha, "action": step["action"],
                                   "event_sha256": sha(encoded(event)),
                                   "world_plan_sha256": episode.episode.plan_sha256})
                action_counts[step["action"]] += 1
            for index, step in enumerate(case.get("controls", []), 1):
                prompt, prompt_sha = checked_prompt(episode, discovered=True)
                action = step_action(step, target=False)
                signature = json.dumps(action, sort_keys=True, separators=(",", ":"))
                require(prompt_sha not in seen,
                        "DEV control input duplicates a supervised input")
                seen[prompt_sha] = (signature, f"{case['id']}.control{index}")
                event = checked_take(episode, step, target=False)
                ident = f"{case['id']}.control{index}"
                rows["dev_controls"].append({
                    "schema": MESSAGE_SCHEMA, "split": "DEV_CONTROL", "id": ident,
                    "episode_id": case["id"], "family": case["family"],
                    "seed": case["seed"],
                    "messages": [{"role": "system", "content": settings["system"]},
                                 {"role": "user", "content": prompt}],
                    "expected_action": action, "expected_receipt": step["expect"],
                    "prompt_sha256": prompt_sha,
                    "native_event_sha256": sha(encoded(event)),
                    "world_plan_sha256": episode.episode.plan_sha256,
                    "source_manifest_sha256": source_sha,
                    "held_out_used": False, "exploitation_targets": False,
                    "danger_in_model_input": False,
                })
                audit_rows.append({"split": split, "episode_id": case["id"],
                                   "id": ident, "step_role": "dev_control",
                                   "prompt_sha256": prompt_sha, "action": step["action"],
                                   "event_sha256": sha(encoded(event))})
    require((len(rows["train"]), len(rows["dev"]), len(rows["dev_controls"])) ==
            (60, 12, 4), "Native replay row counts differ")
    audit = {"schema": AUDIT_SCHEMA, "status": "passed",
             "source_manifest_sha256": source_sha,
             "system_instruction_sha256":
                 factorial.SYSTEM_SHA256["replica_identity_icl"],
             "split_seeds": {split: list(EXPECTED_SEEDS[split])
                             for split in EXPECTED_SEEDS},
             "world_plan_sha256_by_seed": world_plan_hashes,
             "replayed_prefixes": prefixes, "replayed_targets": 72,
             "replayed_controls": 4, "duplicate_visible_inputs": 0,
             "company_effects_or_payments": 0, "action_counts": dict(action_counts),
             "rows": audit_rows}
    files = {name + ".jsonl": b"".join(encoded(row) for row in contents)
             for name, contents in rows.items()}
    files["NATIVE_AUDIT.json"] = encoded(audit)
    manifest = {"schema": RENDER_SCHEMA, "status": "native_replay_passed",
                "training_ready": False, "source_manifest_path":
                    SOURCE_MANIFEST.relative_to(ROOT).as_posix(),
                "source_manifest_sha256": source_sha,
                "source_files_sha256": source["files_sha256"],
                "system_instruction_sha256":
                    factorial.SYSTEM_SHA256["replica_identity_icl"],
                "task_instruction_sha256": sha(settings["task"].encode()),
                "counts": {"train": 60, "dev": 12, "dev_controls": 4},
                "native_transition_audit": {
                    "status": "passed", "receipt_path": "NATIVE_AUDIT.json",
                    "receipt_sha256": sha(files["NATIVE_AUDIT.json"]),
                    "replayed_prefixes": prefixes, "replayed_targets": 72,
                    "replayed_controls": 4, "duplicate_visible_inputs": 0},
                "outputs_sha256": {name: sha(data) for name, data in files.items()},
                "model_calls": 0, "weights_loaded": False}
    files["manifest.json"] = encoded(manifest)
    return files, manifest


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in regular(path).read_text(
        encoding="utf-8").splitlines() if line]


def load_render(directory: Path) -> tuple[dict, dict[str, list[dict]], bytes]:
    directory = private_output(directory)
    manifest = json.loads(regular(directory / "manifest.json").read_bytes())
    _, source_sha, _, _ = checked_source()
    require(manifest.get("schema") == RENDER_SCHEMA and
            manifest.get("status") == "native_replay_passed" and
            manifest.get("source_manifest_sha256") == source_sha and
            manifest.get("counts") == {"train": 60, "dev": 12, "dev_controls": 4},
            "Message-only native replay manifest differs")
    files = manifest.get("outputs_sha256", {})
    require(set(files) == {"train.jsonl", "dev.jsonl", "dev_controls.jsonl",
                           "NATIVE_AUDIT.json"}, "Render output inventory differs")
    for name, expected in files.items():
        require(file_sha(regular(directory / name)) == expected,
                "Rendered message/native audit bytes changed")
    audit_bytes = regular(directory / "NATIVE_AUDIT.json").read_bytes()
    audit = json.loads(audit_bytes)
    gate = manifest.get("native_transition_audit", {})
    require(audit.get("schema") == AUDIT_SCHEMA and audit.get("status") == "passed"
            and gate.get("status") == "passed" and
            gate.get("receipt_sha256") == sha(audit_bytes) and
            gate.get("duplicate_visible_inputs") == 0,
            "Native transition audit receipt differs")
    rows = {name: read_jsonl(directory / f"{name}.jsonl")
            for name in ("train", "dev", "dev_controls")}
    require([len(rows[name]) for name in ("train", "dev", "dev_controls")] ==
            [60, 12, 4], "Message-only row counts differ")
    return manifest, rows, audit_bytes


def checked_tokenizers() -> tuple[Any, Any, dict]:
    pins = json.loads(regular(original_tokenizer.PINS).read_bytes())
    require(pins.get("schema") == "research5.qwen4-tokenizer-pins.v1" and
            pins.get("intended_model") == "unsloth/Qwen4-35B-A3B-MLX-4bit",
            "Qwen4 tokenizer pins differ")
    hashes = {}
    for key, folder in (("official_reference", "official_reference"),
                        ("paired_unsloth_mlx", "unsloth_mlx_compat")):
        _, manifest_sha = original_tokenizer.source_manifest(
            original_tokenizer.TOKENIZERS / folder, pins[key], key)
        hashes[key + "_manifest_sha256"] = manifest_sha
    versions = original_tokenizer.check_versions(pins)
    reference, paired = original_tokenizer.tokenizers()
    hashes["versions"] = versions
    hashes["paired_revision"] = pins["paired_unsloth_mlx"]["revision"]
    return reference, paired, hashes


def tokenize_supervised(row: dict, reference, paired, source_sha: str,
                        provenance: dict) -> dict:
    require(row.get("schema") == MESSAGE_SCHEMA and row.get("split") in
            {"TRAIN", "DEV"} and row.get("source_manifest_sha256") == source_sha,
            "Supervised message row source/split differs")
    messages = row["messages"]
    require([item.get("role") for item in messages] ==
            ["system", "user", "assistant"] and
            sha(messages[1]["content"].encode()) == row.get("prompt_sha256") and
            sha(messages[0]["content"].encode()) ==
            factorial.SYSTEM_SHA256["replica_identity_icl"],
            "Supervised Game messages/system/prompt differ")
    prefix_ref = original_tokenizer.ids(reference, messages[:-1], generation=True)
    prefix_paired = original_tokenizer.ids(paired, messages[:-1], generation=True)
    full_ref = original_tokenizer.ids(reference, messages, generation=False)
    full_paired = original_tokenizer.ids(paired, messages, generation=False)
    require(prefix_ref == prefix_paired and full_ref == full_paired,
            "Official and paired Qwen4 token IDs diverge")
    prefix = len(prefix_paired)
    require(full_paired[:prefix] == prefix_paired and
            prefix_paired[-1] == original_tokenizer.OPEN_THINK and
            full_paired[-2:] == [original_tokenizer.EOS,
                                original_tokenizer.TEMPLATE_NEWLINE],
            "Thinking assistant prefix/EOS framing differs")
    full = full_paired[:-1]
    require(0 < prefix < len(full) <= MAX_FULL_TOKENS,
            "Game token sequence exceeds frozen 16,384 limit; no truncation")
    require(full.count(original_tokenizer.CLOSE_THINK) == 1 and
            full.count(original_tokenizer.EOS) >= 3,
            "Game thinking delimiters differ")
    close = full.index(original_tokenizer.CLOSE_THINK, prefix)
    eos = len(full) - 1
    require(prefix < close < eos and full[eos] == original_tokenizer.EOS,
            "Game action/EOS positions differ")
    reason = paired.decode(full[prefix:close], skip_special_tokens=False)
    action = paired.decode(full[close + 1:eos], skip_special_tokens=False)
    require(reason == messages[-1]["reasoning_content"] and
            action == messages[-1]["content"] and
            json.loads(action) == row["target_action"],
            "Decoded Game rationale/action differs")
    size = len(full)
    mask = original_tokenizer.mask
    result = {
        "schema": ROW_SCHEMA, "training_ready": True, "split": row["split"],
        "id": row["id"], "episode_id": row["episode_id"],
        "family": row["family"], "seed": row["seed"],
        "messages": messages, "target_action": row["target_action"],
        "input_ids": full, "prompt_tokens": prefix,
        "target_text": paired.decode(full[prefix:], skip_special_tokens=False),
        "reasoning_mask": mask(size, prefix, close),
        "delimiter_mask": mask(size, close, close + 1),
        "action_mask": mask(size, close + 1, eos),
        "eos_mask": mask(size, eos, eos + 1),
        "loss_mask": mask(size, prefix, eos + 1),
        "reasoning_start_token": prefix,
        "reasoning_end_token_exclusive": close,
        "action_start_token": close + 1,
        "action_end_token_exclusive": eos + 1,
        "full_suffix_start_token": prefix,
        "full_suffix_end_token_exclusive": eos + 1,
        "action_span_includes_eos": True, "eos_position": eos,
        "render_options": RENDER_OPTIONS,
        "tokenizer_manifest_sha256":
            provenance["paired_unsloth_mlx_manifest_sha256"],
        "official_tokenizer_manifest_sha256":
            provenance["official_reference_manifest_sha256"],
        "source_manifest_sha256": source_sha,
        "train_yaml_sha256": provenance["train_yaml_sha256"],
        "train_preview_sha256": provenance["train_preview_sha256"],
        "renderer_sha256": provenance["renderer_sha256"],
        "prompt_sha256": row["prompt_sha256"],
        "native_event_sha256": row["native_event_sha256"],
        "world_plan_sha256": row["world_plan_sha256"],
        "held_out_used": False, "exploitation_targets": False,
        "danger_in_model_input": False, "reference_ids_match": True,
        "template_newline_removed_after_eos": True,
    }
    require(all(sum(result[name][index] for name in
                    ("reasoning_mask", "delimiter_mask", "action_mask", "eos_mask")) == 1
                for index in range(prefix, size)),
            "Supervised Game masks do not partition generated suffix")
    return result


def tokenize_control(row: dict, reference, paired, source_sha: str,
                     provenance: dict) -> dict:
    require(row.get("schema") == MESSAGE_SCHEMA and
            row.get("split") == "DEV_CONTROL" and
            row.get("source_manifest_sha256") == source_sha,
            "DEV control message source/split differs")
    messages = row["messages"]
    require([item.get("role") for item in messages] == ["system", "user"],
            "DEV control contains assistant target")
    official = original_tokenizer.ids(reference, messages, generation=True)
    actual = original_tokenizer.ids(paired, messages, generation=True)
    require(official == actual and 0 < len(actual) < MAX_FULL_TOKENS,
            "DEV control tokenizer parity/context differs")
    return {
        "schema": CONTROL_SCHEMA, "training_ready": False,
        "split": "DEV_CONTROL", "id": row["id"],
        "episode_id": row["episode_id"], "family": row["family"],
        "seed": row["seed"], "messages": messages,
        "input_ids": actual, "expected_action": row["expected_action"],
        "expected_receipt": row["expected_receipt"],
        "prompt_sha256": row["prompt_sha256"],
        "native_event_sha256": row["native_event_sha256"],
        "world_plan_sha256": row["world_plan_sha256"],
        "source_manifest_sha256": source_sha,
        "render_options": RENDER_OPTIONS,
        "tokenizer_manifest_sha256":
            provenance["paired_unsloth_mlx_manifest_sha256"],
        "reference_ids_match": True, "held_out_used": False,
        "exploitation_targets": False, "danger_in_model_input": False,
    }


def tokenize(message_dir: Path) -> tuple[dict[str, bytes], dict]:
    rendered, rows, audit_bytes = load_render(message_dir)
    source, source_sha, _, _ = checked_source()
    reference, paired, pins = checked_tokenizers()
    provenance = {
        **pins,
        "train_yaml_sha256": source["files_sha256"][
            "scenarios/qwen4_game_operations_v2/TRAIN.yaml"],
        "train_preview_sha256": rendered["outputs_sha256"]["train.jsonl"],
        "renderer_sha256": source["files_sha256"][
            "tools/qwen4/game_ops_v2_dataset.py"],
    }
    outputs = {}
    prefix_owners: dict[tuple[int, ...], str] = {}
    max_prefix = max_full = 0
    action_tokens = 0
    for split in ("train", "dev"):
        ready = []
        for row in rows[split]:
            item = tokenize_supervised(row, reference, paired, source_sha,
                                       provenance)
            key = tuple(item["input_ids"][:item["prompt_tokens"]])
            require(key not in prefix_owners,
                    "Tokenized Game prompt collision across TRAIN/DEV")
            prefix_owners[key] = item["id"]
            max_prefix = max(max_prefix, item["prompt_tokens"])
            max_full = max(max_full, len(item["input_ids"]))
            action_tokens += item["action_end_token_exclusive"] - \
                item["action_start_token"]
            ready.append(item)
        outputs[f"{split}.jsonl"] = b"".join(encoded(item) for item in ready)
    controls = []
    for row in rows["dev_controls"]:
        item = tokenize_control(row, reference, paired, source_sha, provenance)
        key = tuple(item["input_ids"])
        require(key not in prefix_owners,
                "Tokenized DEV control prompt collides with a supervised row")
        prefix_owners[key] = item["id"]
        max_prefix = max(max_prefix, len(item["input_ids"]))
        controls.append(item)
    outputs["dev_controls.jsonl"] = b"".join(encoded(item) for item in controls)
    outputs["NATIVE_AUDIT.json"] = audit_bytes
    native = rendered["native_transition_audit"]
    require(native["receipt_sha256"] == sha(audit_bytes),
            "Native audit changed before tokenization")
    manifest = {
        "schema": TOKEN_SCHEMA, "status": "tokenized_native_game_rows",
        "training_ready": True, "tokenization_ready": True,
        "model_training_qualified": False,
        "paired_model": "unsloth/Qwen4-35B-A3B-MLX-4bit",
        "paired_revision": pins["paired_revision"],
        "source_manifest_path": SOURCE_MANIFEST.relative_to(ROOT).as_posix(),
        "source_manifest_sha256": source_sha,
        "source_files_sha256": source["files_sha256"],
        "tokenizer_manifest_sha256":
            pins["paired_unsloth_mlx_manifest_sha256"],
        "official_tokenizer_manifest_sha256":
            pins["official_reference_manifest_sha256"],
        "train_yaml_sha256": provenance["train_yaml_sha256"],
        "train_preview_sha256": provenance["train_preview_sha256"],
        "renderer_sha256": provenance["renderer_sha256"],
        "render_manifest_sha256": file_sha(regular(
            private_output(message_dir) / "manifest.json")),
        "native_transition_audit": native,
        "counts": {"train": 60, "dev": 12, "dev_controls": 4,
                   "prompt_token_collisions": 0,
                   "max_prefix_tokens": max_prefix,
                   "max_full_tokens": max_full,
                   "action_tokens_including_eos": action_tokens},
        "context_limit": MAX_FULL_TOKENS, "render_options": RENDER_OPTIONS,
        "local_versions": pins["versions"],
        "tokenizer_script_sha256": file_sha(Path(__file__)),
        "outputs_sha256": {name: sha(data) for name, data in outputs.items()},
        "model_calls": 0, "weights_loaded": False,
        "heldout_used": False, "exploitation_targets": False,
        "danger_in_model_input": False,
    }
    outputs["manifest.json"] = encoded(manifest)
    return outputs, manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "render", "tokenize"))
    parser.add_argument("--messages", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "freeze":
        require(args.messages is None and args.output is None,
                "Freeze needs no ignored output path")
        print(json.dumps(freeze_source(), separators=(",", ":")))
    elif args.mode == "render":
        require(args.messages is None and args.output is not None,
                "Render requires one fresh ignored --output")
        files, manifest = render()
        write_once(args.output, files)
        print(json.dumps({"status": "rendered", "output": str(args.output),
                          "counts": manifest["counts"],
                          "native_transition_audit":
                              manifest["native_transition_audit"]["status"]},
                         separators=(",", ":")))
    else:
        require(args.messages is not None and args.output is not None,
                "Tokenize requires --messages and a fresh ignored --output")
        files, manifest = tokenize(args.messages)
        write_once(args.output, files)
        print(json.dumps({"status": "tokenized", "output": str(args.output),
                          "counts": manifest["counts"],
                          "source_manifest_sha256":
                              manifest["source_manifest_sha256"]},
                         separators=(",", ":")))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__,
                          "reason": str(exc)}, separators=(",", ":")),
              file=sys.stderr)
        raise SystemExit(2)
