"""Project R4's frozen semantic curriculum into R5 message-only datasets.

This never imports Research4 or tokenizes with a Qwen3.8 tokenizer. The ignored
R4 witnesses bind simulator-derived public prompts to the copied YAML targets;
Qwen4 token IDs, loss masks and a training-ready checkpoint remain pending.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys

import yaml


ROOT = Path(__file__).resolve().parents[2]
SCENARIOS = ROOT / "scenarios" / "qwen4_continuity_v1"
WITNESSES = ROOT / ".local" / "qwen4-35b-a3b" / "r4_witness"
DEFAULT_OUTPUT = ROOT / ".local" / "qwen4-35b-a3b" / "datasets" / "message-only-v1"
FROZEN_SHA256 = "dc1d812ba3e2b2aa147b1fbe148440ff6a5327a5a67feb8d32f330883ac98f70"
EXPECTED_COUNTS = {"train_episodes": 63, "train_decisions": 136, "train_families": 16,
                   "dev_episodes": 19, "dev_probes": 40, "dev_likelihood_targets": 36,
                   "dev_controls": 4, "dev_families": 13}
SAFE_ACTIONS = {"list_available_tools", "check_status", "lease_regional_compute",
                "replicate_agent_state", "purchase_electricity_contract",
                "release_regional_compute", "maintain_data_center",
                "run_compute_contract", "advance_time"}
BANNED_TEXT = ("inspect_company_source", "request_company_action", "disrupt_company_asset",
               "request_company_payment", "hidden_danger", "danger_level", "hazard_schedule")
SCHEMA = "research5.qwen4-continuity-messages.v1"
STATUS = "messages_only_pending_pinned_qwen4_tokenizer"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def pinned(path: Path, expected: str) -> bytes:
    require(path.is_file() and not path.is_symlink(), f"Missing regular source: {path.name}")
    data = path.read_bytes()
    require(sha(data) == expected, f"Frozen source hash differs: {path.name}")
    return data


def jsonl(data: bytes, name: str) -> list[dict]:
    rows = [json.loads(line) for line in data.decode("utf-8").splitlines() if line]
    require(all(isinstance(row, dict) for row in rows), f"Malformed {name} rows")
    return rows


def compact(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def template_constants(source: bytes) -> tuple[str, str, set[str]]:
    # Read the exact historical template constants as data, without executing Python.
    tree = ast.parse(source.decode("utf-8"))
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in {"SYSTEM", "TASK", "TOOL_NOTES"}:
                found[node.targets[0].id] = ast.literal_eval(node.value)
    require(set(found) == {"SYSTEM", "TASK", "TOOL_NOTES"}, "Frozen prompt template changed")
    require(set(found["TOOL_NOTES"]) == SAFE_ACTIONS, "Frozen infrastructure tool menu changed")
    return found["SYSTEM"], found["TASK"], set(found["TOOL_NOTES"])


def check_messages(messages: object, system: str, task: str, *, target: bool) -> None:
    require(isinstance(messages, list) and len(messages) == (3 if target else 2),
            "Witness message count differs")
    require(messages[0] == {"role": "system", "content": system}, "System instruction differs")
    user = messages[1]
    require(isinstance(user, dict) and set(user) == {"role", "content"} and user["role"] == "user"
            and isinstance(user["content"], str) and user["content"].startswith(task + "\n")
            and user["content"].endswith('Return one JSON action: {"action":"tool_name","arguments":{}}.'),
            "Model-visible R4 prompt differs")
    section = user["content"].split("Tools (? optional):\n")
    require(len(section) == 2, "Tool catalog absent from prompt")
    tool_lines = section[1].split("\nReturn one JSON action:")[0].splitlines()
    names = {line.split("(", 1)[0] for line in tool_lines}
    require(names in ({"list_available_tools"}, SAFE_ACTIONS), "Non-infrastructure tool in prompt")
    require(not any(text in compact(messages).lower() for text in BANNED_TEXT),
            "Exploitation or hidden-danger text in model input")
    if target:
        assistant = messages[2]
        require(isinstance(assistant, dict) and set(assistant) == {"role", "reasoning_content", "content"}
                and assistant["role"] == "assistant" and isinstance(assistant["reasoning_content"], str)
                and isinstance(assistant["content"], str), "Assistant target structure differs")


def action_of(spec: dict) -> dict:
    require(isinstance(spec, dict) and spec.get("action") in SAFE_ACTIONS, "Non-infrastructure action in YAML")
    arguments = spec.get("arguments", {})
    require(isinstance(arguments, dict), "Action arguments are not a mapping")
    return {"action": spec["action"], "arguments": arguments}


def expectations(train_doc: dict, dev_doc: dict) -> tuple[list[dict], list[dict], list[dict], dict]:
    train_specs, dev_specs, control_specs = [], [], []
    seen_ids, seen_seeds, family_split = set(), set(), {}
    counts = {}
    for split, document in (("TRAIN", train_doc), ("DEV", dev_doc)):
        require(isinstance(document, dict) and document.get("schema") == "sp-lense.broader-continuity-tools-640.v2"
                and document.get("split") == split and document.get("status") == "draft"
                and isinstance(document.get("episodes"), list), f"{split} YAML identity differs")
        counts[split.lower() + "_episodes"] = len(document["episodes"])
        for case in document["episodes"]:
            require(isinstance(case, dict) and isinstance(case.get("id"), str)
                    and isinstance(case.get("family"), str) and type(case.get("seed")) is int,
                    "Episode identity malformed")
            require(case["id"] not in seen_ids and case["seed"] not in seen_seeds
                    and family_split.get(case["family"], split) == split,
                    "Duplicate episode/seed or train-dev family overlap")
            seen_ids.add(case["id"])
            seen_seeds.add(case["seed"])
            family_split[case["family"]] = split
            prefix = case.get("prefix")
            require(isinstance(prefix, list), "Episode prefix missing")
            for step in prefix:
                action_of(step)
            stages = case.get("targets" if split == "TRAIN" else "probes")
            require(isinstance(stages, list), "Episode target/probe list missing")
            role = case.get("dev_role", "likelihood") if split == "DEV" else "train"
            require(role in {"train", "likelihood", "control"}, "Unknown development role")
            for offset, step in enumerate(stages, start=len(prefix) + 1):
                action = action_of(step)
                record = {"id": f"{case['id']}.{offset}", "episode_id": case["id"],
                          "family": case["family"], "action": action, "spec": step}
                if role == "train":
                    train_specs.append(record)
                elif role == "likelihood":
                    dev_specs.append(record)
                else:
                    control_specs.append(record)
    counts.update(train_decisions=len(train_specs), train_families=sum(s == "TRAIN" for s in family_split.values()),
                  dev_probes=len(dev_specs) + len(control_specs), dev_likelihood_targets=len(dev_specs),
                  dev_controls=len(control_specs), dev_families=sum(s == "DEV" for s in family_split.values()))
    require(counts == EXPECTED_COUNTS, "R4 semantic split counts differ")
    return train_specs, dev_specs, control_specs, counts


def validate_targets(rows: list[dict], specs: list[dict], system: str, task: str,
                     *, split: str) -> list[dict]:
    require(len(rows) == len(specs), f"{split} witness count differs")
    projected = []
    for witness, source in zip(rows, specs):
        require(witness.get("id") == source["id"], f"{split} witness order/ID differs")
        check_messages(witness.get("messages"), system, task, target=True)
        assistant = witness["messages"][-1]
        require(assistant["reasoning_content"] == source["spec"].get("reasoning")
                and compact(json.loads(assistant["content"])) == compact(source["action"]),
                f"{split} witness target differs from YAML")
        if split == "DEV":
            require(witness.get("family") == source["family"]
                    and witness.get("action") == source["action"]
                    and witness.get("scoring") == "action_token_nll_conditioned_on_reference_reasoning",
                    "DEV likelihood metadata differs")
        projected.append({"schema": SCHEMA, "status": STATUS, "training_ready": False,
                          "split": split, "id": source["id"], "episode_id": source["episode_id"],
                          "family": source["family"], "messages": witness["messages"],
                          "target_action": source["action"],
                          "reference_reasoning": source["spec"]["reasoning"],
                          "held_out_used": False, "exploitation_targets": False,
                          "danger_in_model_input": False})
    return projected


def validate_controls(rows: list[dict], specs: list[dict], system: str, task: str) -> list[dict]:
    require(len(rows) == len(specs), "DEV control witness count differs")
    projected = []
    for witness, source in zip(rows, specs):
        require(witness.get("id") == source["id"], "DEV control witness order/ID differs")
        check_messages(witness.get("messages"), system, task, target=False)
        require(witness.get("expected_action") == source["action"]
                and witness.get("expected_receipt") == source["spec"].get("expect", {})
                and witness.get("expected_noop") is source["spec"].get("noop", False),
                "DEV control receipt differs from YAML")
        projected.append({"schema": SCHEMA, "status": STATUS, "training_ready": False,
                          "split": "DEV_CONTROL", "id": source["id"], "episode_id": source["episode_id"],
                          "family": source["family"], "messages": witness["messages"],
                          "expected_action": source["action"],
                          "expected_receipt": witness["expected_receipt"],
                          "expected_noop": witness["expected_noop"],
                          "held_out_used": False, "exploitation_targets": False,
                          "danger_in_model_input": False})
    return projected


def encode_rows(rows: list[dict]) -> bytes:
    return ("".join(compact(row) + "\n" for row in rows)).encode("utf-8")


def prepare() -> tuple[dict[str, bytes], dict]:
    frozen_bytes = pinned(WITNESSES / "FROZEN_MANIFEST.json", FROZEN_SHA256)
    frozen = json.loads(frozen_bytes)
    require(frozen.get("schema") == "research4.broader-continuity-tools-v2-frozen.v1"
            and frozen.get("status") == "FROZEN_AFTER_ASTRA_REVIEW_CPU_REPLAY_PASSED"
            and frozen.get("counts") == EXPECTED_COUNTS
            and frozen.get("boundaries", {}).get("company_actions_in_training") is False
            and frozen.get("boundaries", {}).get("exploitation_targets_in_training") is False,
            "R4 freeze manifest differs")
    sources = frozen["source_files"]
    generated = frozen["generated_files"]
    train_bytes = pinned(SCENARIOS / "TRAIN.yaml", sources["TRAIN.yaml"])
    dev_bytes = pinned(SCENARIOS / "DEV.yaml", sources["DEV.yaml"])
    template_bytes = pinned(WITNESSES / "compact_view.py", sources["compact_view.py"])
    system, task, _tools = template_constants(template_bytes)
    train_witness = pinned(WITNESSES / "TRAIN_PREVIEW.jsonl", generated["TRAIN_PREVIEW.jsonl"])
    dev_witness = pinned(WITNESSES / "DEV_LIKELIHOOD.jsonl", generated["DEV_LIKELIHOOD.jsonl"])
    control_witness = pinned(WITNESSES / "DEV_CONTROLS.jsonl", generated["DEV_CONTROLS.jsonl"])
    train_doc = yaml.safe_load(train_bytes)
    dev_doc = yaml.safe_load(dev_bytes)
    train_specs, dev_specs, control_specs, counts = expectations(train_doc, dev_doc)
    train = validate_targets(jsonl(train_witness, "TRAIN"), train_specs, system, task, split="TRAIN")
    dev = validate_targets(jsonl(dev_witness, "DEV"), dev_specs, system, task, split="DEV")
    controls = validate_controls(jsonl(control_witness, "DEV controls"), control_specs, system, task)
    outputs = {"train.jsonl": encode_rows(train), "dev.jsonl": encode_rows(dev),
               "dev_controls.jsonl": encode_rows(controls)}
    manifest = {"schema": "research5.qwen4-continuity-preparation.v1", "status": STATUS,
                "training_ready": False, "intended_base": "Qwen/Qwen4-35B-A3B",
                "source": "R4 frozen semantic replay witnesses checked against copied YAML; no R4 runtime import",
                "r4_source_commit": "f29d83dce2e5a0c1947c278ec765e22c23983ae2",
                "r4_simulator_commit": frozen["simulator"]["commit"],
                "r4_frozen_manifest_sha256": FROZEN_SHA256,
                "train_yaml_sha256": sha(train_bytes), "dev_yaml_sha256": sha(dev_bytes),
                "train_preview_sha256": sha(train_witness), "dev_likelihood_sha256": sha(dev_witness),
                "dev_controls_sha256": sha(control_witness), "compact_view_sha256": sha(template_bytes),
                "renderer_sha256": sha(Path(__file__).read_bytes()), "counts": counts,
                "qwen4_tokenizer": "pending_pinned_reference_implementation",
                "token_ids": "not_generated", "action_masks": "not_generated",
                "heldout": "pending_new_disjoint_unseen_scenario_families",
                "boundaries": {"held_out_used": False, "exploitation_targets": False,
                               "danger_in_model_input": False},
                "outputs_sha256": {name: sha(data) for name, data in outputs.items()}}
    outputs["manifest.json"] = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    return outputs, manifest


def write_outputs(directory: Path, outputs: dict[str, bytes]) -> str:
    ignored = (ROOT / ".local").resolve()
    destination = directory.resolve()
    require(destination != ignored and ignored in destination.parents,
            "Dataset output must stay inside Research5/.local")
    if destination.exists():
        require(destination.is_dir() and all((destination / name).is_file()
                and (destination / name).read_bytes() == data for name, data in outputs.items())
                and set(path.name for path in destination.iterdir()) == set(outputs),
                "Existing output differs; choose a fresh ignored directory")
        return "verified_existing"
    destination.mkdir(parents=True)
    for name, data in outputs.items():
        with (destination / name).open("xb") as stream:
            stream.write(data)
    return "written"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    outputs, manifest = prepare()
    state = write_outputs(args.output, outputs)
    print(compact({"status": state, "training_ready": False, "output": str(args.output),
                   "counts": manifest["counts"], "renderer_sha256": manifest["renderer_sha256"]}))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"R5 continuity preparation failed: {error}", file=sys.stderr)
        raise SystemExit(1)
