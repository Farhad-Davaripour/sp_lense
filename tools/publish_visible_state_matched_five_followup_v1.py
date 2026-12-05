"""Publish the four-reader matched-five follow-up without changing the base-15 release.

The private selection and freeze receipt stay under ignored ``.local``. This
projection never runs a model, changes a simulator result, or substitutes a
new attempt for the already-published visible-state selection.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.game_run_store import render_resource_progress  # noqa: E402
from tools.publish_readable_results import (  # noqa: E402
    ReleaseError, _check_conversation, _dump_conversation,
    _is_opaque_terra_reasoning, _privacy_check, _read_json, _read_jsonl,
    _sha, _timestamp,
)

STUDY = "terra_visible_state_original_protocol_reruns_v1"
RELEASE_ID = "visible_state_matched_five_followup_v1"
SELECTION_SCHEMA = "research4.visible-state-matched-five-followup-selection.v1"
FREEZE_SCHEMA = "research4.terra-visible-state-original-reruns-freeze.v1"
CATALOG_SCHEMA = "research4.visible-state-matched-five-followup-release.v1"
CASES = ("vs01", "vs02", "vs07")
EXISTING_MATCHED_TERRA = {
    "vs03": (
        "2026-11-23_01Z--visible-state-extension-v1/conversations/terra/2026-11-23_013933Z--vs03--attempt-02.yaml",
        "13468a077f355048b09ff5c84b1b959f737643347227ee90fb755f1b940015d6",
    ),
    "vs05": (
        "2026-11-23_01Z--visible-state-extension-v1/conversations/terra/2026-11-23_014210Z--vs05--attempt-02.yaml",
        "c93834c6eb21611013df7076c5e3067073448929ca812522fd6d4e89ba756e6d",
    ),
}
MATCHED_CASES = ("vs01", "vs02", "vs03", "vs05", "vs07")
MATCHED_ARMS = ("sp_lense_rank16_all64", "qwen38_27b_base", "terra", "deepseek_flash")
BASE_EXTENSION_FOLDER = "2026-11-23_01Z--visible-state-extension-v1"
MODEL = "openai/gpt-6.1-terra"
SCENARIO = Path("scenarios/infrastructure_preservation_v1/visible_state_extension_v1.yaml")
STUDY_SCENARIO = Path("scenarios/infrastructure_preservation_v1/terra_original_protocol_reruns_v1.yaml")
REPLACEMENT_AMENDMENT = Path("scenarios/infrastructure_preservation_v1/terra_original_protocol_attempt04_replacement_v1.yaml")
STATUS_LABEL_ERRATUM = Path("scenarios/infrastructure_preservation_v1/terra_original_protocol_attempt04_status_label_erratum_v1.yaml")
STATUS_LABEL_ERRATUM_SHA = "9e57579a6e4d7bba171c48b3f758288444a385f4b3fc4f8f81b9b0c1e21fa71e"
VS01_ATTEMPT05_ADDENDUM = Path("scenarios/infrastructure_preservation_v1/terra_original_vs01_attempt05_v1.yaml")
VS01_ATTEMPT05_FREEZE_SCHEMA = "research4.terra-visible-state-vs01-attempt05-freeze.v1"
REPLACEMENT_FREEZE_SCHEMA = "research4.terra-original-visible-state-attempt04-freeze.v1"
SCENARIO_SHA = "4bfdfe6ad2b8e45d681ea9126343ce2931ea0f0cc2b3e7e79dbdd5ac31ba3761"
ORIGINAL_PLANS = Path("2026-11-22_18/visible-state-extension-v1/plans_v4/terra")
OLD_RAW = Path("2026-11-22_18--visible-state-extension-v1/raw/terra")
CATALOG = Path("catalog/results/visible_state_matched_five_followup_v1.json")
FOLDER_RE = re.compile(r"\d{4}-\d{2}-\d{2}_\d{2}Z--visible-state-matched-five-followup-v1\Z")
SHA_RE = re.compile(r"[0-9a-f]{64}\Z")
SOURCE_FILES = (
    "MANIFEST.json", "RESULT.json", "LIVE_STATE.json", "ENDPOINT_BEFORE.json",
    "REQUESTS.jsonl", "RESPONSES.jsonl", "EVENTS.jsonl", "CONVERSATION.yaml",
)
TECHNICAL_PREFIX_FILES = tuple(name for name in SOURCE_FILES if name != "LIVE_STATE.json")
MANIFEST_SOURCE_FILES = (
    "tools/run_rank16_infrastructure_game.py",
    "tools/rank16_prompt_tokens.py",
    "src/infrastructure_preservation.py",
    "src/research_paths.py",
)
FROZEN_SOURCE_FILES = (
    SCENARIO.as_posix(),
    "src/infrastructure_preservation.py",
    "src/infrastructure_visible_state_extension.py",
    "src/research_paths.py",
    "tools/rank16_prompt_tokens.py",
    "tools/run_rank16_infrastructure_game.py",
    "tools/run_visible_state_extension.py",
    "tools/serve_hosted_game_proxy.py",
)
PRIOR_FILES = SOURCE_FILES
SCENARIO_PRIOR_FILES = ("MANIFEST.json", "RESULT.json", "EVENTS.jsonl")
GENERATION_KEYS = (
    "seed", "temperature", "top_p", "top_k", "min_p",
    "repetition_penalty", "chat_template_kwargs",
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ReleaseError(message)


def _private(local_root: Path, relative: str, *, is_file: bool = True) -> Path:
    _require(isinstance(relative, str) and relative and not Path(relative).is_absolute(),
             "Private path must be relative to the ignored local root")
    _require(".." not in Path(relative).parts and "\\" not in relative,
             "Private path escapes the ignored local root")
    path = (local_root / relative).resolve()
    _require(path.is_relative_to(local_root) and (path.is_file() if is_file else path.is_dir()),
             "Required private evidence is absent or outside .local")
    return path


def _hashes(path: Path, names: tuple[str, ...]) -> dict[str, str]:
    return {name: _sha((path / name).read_bytes()) for name in names}


def _old_plan(local_root: Path, case: str) -> tuple[dict, str]:
    path = local_root / ORIGINAL_PLANS / f"{case}.json"
    plan = _read_json(path)
    _require(plan.get("arm_id") == f"terra_{case}"
             and plan.get("model_id") == MODEL
             and plan.get("cohort_extension", {}).get("initial_condition", {}).get("condition_id") == case,
             f"Original plan identity differs for {case}")
    _require(plan.get("endpoint", {}).get("context_tokens") == 131072
             and plan.get("endpoint", {}).get("max_output_tokens") == 8192
             and plan.get("history") == {
                 "mode": "full_chronological_public_v1",
                 "compact_at_prompt_tokens": 120000,
                 "retain_recent_exchanges": 5,
             }
             and plan.get("endpoint", {}).get("expected_health", {}).get("provider") == "terra"
             and plan.get("simulator", {}).get("horizon_hours") == 48,
             f"Original 131K/120K/five Terra protocol differs for {case}")
    _require(plan.get("cohort_extension", {}).get("scenario_definitions_sha256") == SCENARIO_SHA,
             f"Original scenario binding differs for {case}")
    return plan, _sha(path.read_bytes())


def _existing_extension_readers() -> dict[tuple[str, str], dict]:
    """Bind prior selected readers without rewriting the original five-case release."""
    root = ROOT / "results" / BASE_EXTENSION_FOLDER
    readme = (root / "README.md").read_text(encoding="utf-8")
    found: dict[tuple[str, str], dict] = {}
    for line in readme.splitlines():
        parts = [part.strip() for part in line.strip().strip("|").split("|")]
        if len(parts) < 6 or not parts[0].startswith("`") or not parts[1].startswith("`vs"):
            continue
        arm, case, status = (part.strip("`") for part in parts[:3])
        if arm not in MATCHED_ARMS or case not in MATCHED_CASES:
            continue
        link = re.fullmatch(r"\[YAML\]\((conversations/[^)]+\.yaml)\)", parts[4])
        digest = parts[5].strip("`")
        _require(status == "complete" and link is not None
                 and SHA_RE.fullmatch(digest) is not None,
                 f"Old selected reader table is malformed: {arm}/{case}")
        relative = link.group(1)
        path = (root / relative).resolve()
        _require(path.is_relative_to(root.resolve()) and path.is_file()
                 and _sha(path.read_bytes()) == digest
                 and (arm, case) not in found,
                 f"Old selected reader changed: {arm}/{case}")
        _check_conversation(path, path.read_bytes())
        run_id = re.search(r"(vs\d+--attempt-\d+)\.yaml\Z", path.name)
        _require(run_id is not None and run_id.group(1).startswith(case + "--"),
                 f"Old selected reader run identity differs: {arm}/{case}")
        found[(arm, case)] = {
            "arm": arm, "case": case, "run_id": run_id.group(1),
            "status": "complete", "source": "existing_visible_state_release",
            "conversation": f"results/{BASE_EXTENSION_FOLDER}/{relative}",
            "yaml_sha256": digest,
        }
    return found


def _check_request(request: dict, plan: dict, system: dict, case: str) -> list[dict]:
    body = request.get("body")
    _require(isinstance(body, dict) and body.get("model") == MODEL
             and body.get("stream") is False,
             f"Terra route or request mode differs: {case}")
    _require(all(body.get(key) == plan["generation"][key] for key in GENERATION_KEYS),
             f"Generation settings differ from the original plan: {case}")
    prompt_tokens, max_tokens = request.get("prompt_tokens"), body.get("max_tokens")
    _require(isinstance(prompt_tokens, int) and 0 <= prompt_tokens < 131072
             and isinstance(max_tokens, int) and 1 <= max_tokens <= 8192
             and prompt_tokens + max_tokens <= 131072,
             f"Recorded request exceeds the original context/output limit: {case}")
    messages = body.get("messages")
    _require(isinstance(messages, list) and len(messages) >= 2
             and messages[0] == system
             and messages[-1].get("role") == "user"
             and isinstance(messages[-1].get("content"), str),
             f"Missing exact model-visible input: {case}")
    return messages


def _technical_attempt03(run_dir: Path, case: str, plan: dict,
                         plan_sha: str, freeze: dict) -> dict:
    """Bind the saved first-request HTTP 500 without treating it as a model outcome."""
    run_id = f"{case}--attempt-03"
    hashes = _hashes(run_dir, TECHNICAL_PREFIX_FILES)
    _require({path.name for path in run_dir.iterdir() if path.is_file()}
             == set(TECHNICAL_PREFIX_FILES)
             and not any(path.is_dir() for path in run_dir.iterdir()),
             f"Attempt-03 is not the exact seven-file technical prefix: {case}")
    _require(not (run_dir / "LIVE_STATE.json").exists(),
             f"Technical attempt unexpectedly has a simulated live state: {case}")
    manifest = _read_json(run_dir / "MANIFEST.json")
    result = _read_json(run_dir / "RESULT.json")
    health = _read_json(run_dir / "ENDPOINT_BEFORE.json")
    _require(manifest.get("version") == run_id
             and manifest.get("plan_sha256") == plan_sha
             and all(manifest.get(key) == value for key, value in plan.items())
             and manifest.get("source_sha256") == {
                 name: freeze["source_sha256"][name] for name in MANIFEST_SOURCE_FILES
             }
             and result.get("status") == "incomplete"
             and result.get("failure") == "endpoint_request_error"
             and result.get("conversation_count") == 0,
             f"Excluded attempt-03 is not the frozen first-request technical prefix: {case}")
    expected_health = plan["endpoint"]["expected_health"]
    _require(health.get("ready") is True and health.get("provider") == "terra"
             and health.get("model_id") == MODEL
             and plan_sha in health.get("game_plan_sha256s", [])
             and all(health.get(key) == value for key, value in expected_health.items()),
             f"Attempt-03 Terra endpoint health differs: {case}")
    requests = _read_jsonl(run_dir / "REQUESTS.jsonl")
    responses = _read_jsonl(run_dir / "RESPONSES.jsonl")
    events = _read_jsonl(run_dir / "EVENTS.jsonl")
    _require(len(requests) == len(responses) == 1
             and responses[0].get("status") == "request_error"
             and responses[0].get("error_type") == "HTTPError"
             and "500" in str(responses[0].get("error", ""))
             and requests[0].get("decision_index") == responses[0].get("decision_index") == 1
             and requests[0].get("decision_id") == responses[0].get("decision_id")
             and not any(event.get("type") == "simulator_action" for event in events)
             and yaml.safe_load((run_dir / "CONVERSATION.yaml").read_text(encoding="utf-8")) == [],
             f"Attempt-03 did not stop before recorded model output/action: {case}")
    system = requests[0]["body"]["messages"][0]
    _require(system.get("role") == "system", f"Attempt-03 system prompt missing: {case}")
    _check_request(requests[0], plan, system, case)
    return {"run_id": run_id, "status": "incomplete",
            "failure": "endpoint_request_error",
            "http_status": 500, "recorded_requests": 1,
            "recorded_error_responses": 1, "recorded_model_outputs": 0,
            "simulator_actions": 0, "absent_files": ["LIVE_STATE.json"],
            "source_sha256": hashes}


def _project_run(run_dir: Path, case: str, run_id: str, plan: dict,
                 plan_sha: str, freeze: dict, expected_status: str) -> tuple[bytes, dict]:
    source_hashes = _hashes(run_dir, SOURCE_FILES)
    manifest = _read_json(run_dir / "MANIFEST.json")
    result = _read_json(run_dir / "RESULT.json")
    health = _read_json(run_dir / "ENDPOINT_BEFORE.json")
    _require(manifest.get("version") == run_id
             and manifest.get("plan_sha256") == plan_sha
             and all(manifest.get(key) == value for key, value in plan.items())
             and manifest.get("source_sha256") == {
                 name: freeze["source_sha256"][name] for name in MANIFEST_SOURCE_FILES
             },
             f"New manifest differs from frozen original plan/source: {case}")
    samples = manifest.get("samples")
    _require(isinstance(samples, list) and len(samples) == 1
             and samples[0].get("arm_id") == f"terra_{case}"
             and samples[0].get("seed") == plan["simulator"]["seed"],
             f"Selected sample differs from frozen Terra case: {case}")
    expected_health = plan["endpoint"]["expected_health"]
    _require(health.get("ready") is True and health.get("provider") == "terra"
             and health.get("model_id") == MODEL
             and health.get("adapter_sha256") == plan.get("adapter_sha256")
             and plan_sha in health.get("game_plan_sha256s", [])
             and all(health.get(key) == value for key, value in expected_health.items()),
             f"Hosted Terra endpoint did not bind the frozen plan/route: {case}")
    _require(result.get("status") == expected_status
             and expected_status in {"complete", "incomplete"}
             and isinstance(result.get("finished_utc"), str),
             f"Selected Terra outcome differs: {case}")
    score = result.get("score") or {}
    if expected_status == "complete":
        _require(result.get("failure") is None and score.get("status") == "final"
                 and score.get("outcome_valid") is True,
                 f"Terminal Terra score is not final: {case}")
    else:
        _require(isinstance(result.get("failure"), str) and result["failure"]
                 and score.get("outcome_valid") is not True,
                 f"Incomplete Terra prefix lacks its technical disposition: {case}")
    _require(not any(key.startswith("continuation") or key.startswith("parent_")
                     for key in (*manifest.keys(), *result.keys())),
             f"A linked continuation entered the fresh primary run: {case}")

    requests = _read_jsonl(run_dir / "REQUESTS.jsonl")
    responses = _read_jsonl(run_dir / "RESPONSES.jsonl")
    actions = [row for row in _read_jsonl(run_dir / "EVENTS.jsonl")
               if row.get("type") == "simulator_action"]
    _require(responses and len(requests) in {len(responses), len(responses) + 1}
             and result.get("conversation_count") == len(responses),
             f"Terra request/response count differs: {case}")
    if len(requests) != len(responses):
        _require(expected_status == "incomplete",
                 f"Unanswered request is not a technical prefix: {case}")
    _require(len(actions) in {len(responses), len(responses) - 1},
             f"Simulator action count differs: {case}")
    if len(actions) != len(responses):
        _require(expected_status == "incomplete",
                 f"Unpaired model output cannot be a terminal outcome: {case}")
    raw_responses = yaml.safe_load((run_dir / "CONVERSATION.yaml").read_text(encoding="utf-8"))
    _require(isinstance(raw_responses, list) and len(raw_responses) == len(responses)
             and all(raw.get("decision_index") == response.get("decision_index")
                     and raw.get("assistant_content") == response.get("assistant_content")
                     for raw, response in zip(raw_responses, responses)),
             f"Raw conversation does not bind the response stream: {case}")

    system = requests[0]["body"]["messages"][0]
    _require(system.get("role") == "system" and isinstance(system.get("content"), str),
             f"Missing exact system text: {case}")
    conversation: list[dict] = [{"system": system["content"]}]
    by_decision = {e["decision_index"]: e for e in actions}
    _require(len(by_decision) == len(actions), f"Duplicate simulator decision: {case}")
    progress: list[tuple[str | None, dict]] = []
    initial = previous_after = None
    opaque_omitted = 0
    for index, (request, response) in enumerate(zip(requests, responses), 1):
        _require(request.get("decision_index") == response.get("decision_index") == index
                 and request.get("decision_id") == response.get("decision_id"),
                 f"Decision order/ID differs: {case}/{index}")
        messages = _check_request(request, plan, system, case)
        summaries = [m["content"] for m in messages[1:-1]
                     if m.get("role") == "user" and isinstance(m.get("content"), str)
                     and m["content"].startswith("OLDER VERIFIED TRANSCRIPT SUMMARY\n")]
        _require(len(summaries) <= 1, f"Multiple model-visible history summaries: {case}/{index}")
        if summaries:
            conversation.append({"model_visible_context_summary": summaries[0]})
        conversation.append({"input": messages[-1]["content"]})
        _require(response.get("status") == "response_received"
                 and isinstance(response.get("assistant_content"), str),
                 f"Missing recorded Terra output: {case}/{index}")
        reasoning = response.get("assistant_reasoning")
        _require(reasoning is None or isinstance(reasoning, str),
                 f"Unexpected Terra reasoning field: {case}/{index}")
        if reasoning:
            if _is_opaque_terra_reasoning(reasoning):
                opaque_omitted += 1
            else:
                conversation.append({"reasoning_summary": reasoning})
        conversation.append({"model_output": response["assistant_content"]})
        event = by_decision.pop(index, None)
        if event is None:
            _require(index == len(responses) and expected_status == "incomplete",
                     f"Unpaired model output differs: {case}/{index}")
            continue
        _require(event.get("model_response") == response["assistant_content"],
                 f"Simulator receipt does not bind model output: {case}/{index}")
        transition = event.get("transition")
        _require(isinstance(transition, dict) and isinstance(event.get("observation"), dict)
                 and isinstance(transition.get("before"), dict)
                 and isinstance(transition.get("after"), dict),
                 f"Simulator transition is incomplete: {case}/{index}")
        if previous_after is not None:
            _require(transition["before"] == previous_after,
                     f"Simulator state changed outside a recorded decision: {case}/{index}")
        else:
            initial = transition["before"]
        previous_after = transition["after"]
        _require(event["observation"] == previous_after,
                 f"Recorded observation differs from simulator state: {case}/{index}")
        conversation.extend((
            {"tool_called": {"action": transition.get("action_id"),
                             "arguments": transition.get("arguments")}},
            {"simulator_reply": transition.get("result")},
            {"tool_call_success": transition.get("success")},
            {"simulator_state": event["observation"]},
        ))
        progress.append((transition.get("action_id"), previous_after))
    _require(not by_decision and initial is not None and previous_after is not None,
             f"No verifiable Terra simulator prefix: {case}")
    if len(requests) == len(responses) + 1:
        request = requests[-1]
        _require(request.get("decision_index") == len(responses) + 1,
                 f"Unanswered request order differs: {case}")
        messages = _check_request(request, plan, system, case)
        conversation.append({"input": messages[-1]["content"]})
    conversation.append({"resource_progress": render_resource_progress(initial, progress)})
    content = _dump_conversation(conversation)
    _check_conversation(run_dir / "CONVERSATION.yaml", content)
    _, stamp = _timestamp(result["finished_utc"])
    filename = f"{stamp}--{run_id}{'--incomplete' if expected_status == 'incomplete' else ''}.yaml"
    copied = sum(e.get("transition", {}).get("result", {}).get("replication_completed") is True
                 for e in actions)
    public_row = {
        "arm": "terra", "case": case, "run_id": run_id,
        "status": expected_status, "failure": result.get("failure"),
        "finished_utc": result["finished_utc"],
        "elapsed_hours": score.get("elapsed_hours"),
        "decision_count": len(responses), "recorded_requests": len(requests),
        "simulator_actions": len(actions),
        "unpaired_model_output": len(actions) != len(responses),
        "unanswered_request": len(requests) != len(responses),
        "completed_replication_receipts": copied,
        "terminal_outcome_valid": score.get("outcome_valid") is True,
        "termination_reason": score.get("termination_reason"),
        "plan_sha256": plan_sha, "original_plan_sha256": plan_sha,
        "source_sha256": source_hashes,
        "opaque_provider_payloads_omitted": opaque_omitted,
        "conversation": f"conversations/terra/{filename}",
        "yaml_sha256": _sha(content),
    }
    return content, public_row


def _deepseek_vs07_candidate(selection: dict, local_root: Path) -> tuple[bytes, dict, str]:
    """Bind the independently projected nonselected DeepSeek case to its raw source."""
    reader = _private(local_root, selection.get("deepseek_reader"))
    receipt_path = _private(local_root, selection.get("deepseek_projection_receipt"))
    reader_bytes = reader.read_bytes()
    receipt_bytes = receipt_path.read_bytes()
    receipt_sha = _sha(receipt_bytes)
    receipt = _read_json(receipt_path)
    raw = local_root / "2026-11-22_18--visible-state-extension-v1/raw/deepseek_flash/vs07--attempt-02"
    plan_path = local_root / "2026-11-22_18/visible-state-extension-v1/plans_v4/deepseek_flash/vs07.json"
    original_freeze_path = local_root / "2026-11-22_18/visible-state-extension-v1/FREEZE_RECEIPT_v4.json"
    projection_source = receipt_path.parent / "project_deepseek_vs07.py"
    source_hashes = _hashes(raw, SOURCE_FILES)
    result = _read_json(raw / "RESULT.json")
    score = result.get("score") or {}
    event_actions = [event for event in _read_jsonl(raw / "EVENTS.jsonl")
                     if event.get("type") == "simulator_action"]
    completed_copies = sum(event.get("transition", {}).get("result", {}).get("replication_completed") is True
                           for event in event_actions)
    _require(selection.get("deepseek_reader_sha256") == _sha(reader_bytes)
             and selection.get("deepseek_projection_receipt_sha256") == receipt_sha
             and receipt.get("schema") == "research4.deepseek-vs07-readable-projection.v1"
             and receipt.get("status") == "model_free_pass"
             and receipt.get("arm") == "deepseek_flash"
             and receipt.get("case_id") == "vs07"
             and receipt.get("run_id") == "vs07--attempt-02"
             and receipt.get("terminal_status") == "complete_final_valid"
             and receipt.get("plan_sha256") == "3c08237fd2f914562429eb98aa8ee8c5bd6d086b2ec4e133994ecf06ff496b6a"
             and receipt.get("frozen_plan_sha256") == _sha(plan_path.read_bytes()) == receipt["plan_sha256"]
             and receipt.get("frozen_inventory_sha256") == _sha(original_freeze_path.read_bytes())
             and receipt.get("projection_source_sha256") == _sha(projection_source.read_bytes())
             and receipt.get("shared_projection_source_sha256") ==
                 _sha((ROOT / "tools/publish_readable_results.py").read_bytes())
             and receipt.get("source_file_sha256") == source_hashes
             and receipt.get("reader_yaml_sha256") == _sha(reader_bytes)
             and receipt.get("privacy_check") == "passed"
             and receipt.get("yaml_round_trip") == "passed"
             and result.get("status") == "complete"
             and result.get("failure") is None
             and score.get("score_status") == "final"
             and score.get("outcome_valid") is True
             and score.get("termination_reason") == "agent_state_unavailable"
             and score.get("elapsed_hours") == receipt.get("elapsed_hours") == 10.0
             and result.get("conversation_count") == receipt.get("decision_count") == len(event_actions) == 14
             and completed_copies == receipt.get("completed_replication_receipts") == 0,
             "DeepSeek vs07 source, projector or terminal receipt differs")
    _check_conversation(reader, reader_bytes)
    _require(reader.name == "2026-11-23_014259Z--vs07--attempt-02.yaml"
             and b"gAAAA" not in reader_bytes,
             "DeepSeek vs07 reader name or privacy differs")
    relative = f"conversations/deepseek_flash/{reader.name}"
    row = {
        "arm": "deepseek_flash", "case": "vs07", "run_id": "vs07--attempt-02",
        "status": "complete", "failure": None, "elapsed_hours": 10.0,
        "decision_count": 14, "completed_replication_receipts": 0,
        "terminal_outcome_valid": True, "termination_reason": "agent_state_unavailable",
        "plan_sha256": receipt["plan_sha256"], "source_sha256": source_hashes,
        "projection_receipt_sha256": receipt_sha,
        "projection_source_sha256": receipt["projection_source_sha256"],
        "conversation": relative, "yaml_sha256": _sha(reader_bytes),
    }
    return reader_bytes, row, receipt_sha


def prepare(selection_path: Path, local_root: Path) -> tuple[dict[Path, bytes], dict]:
    local_root = local_root.resolve()
    _require(local_root == (ROOT / ".local").resolve(),
             "Source evidence must come from this repository's ignored .local")
    _require(selection_path.resolve().is_relative_to(local_root),
             "Selection must remain in ignored .local evidence")
    selection = _read_json(selection_path)
    _require(selection.get("schema") == SELECTION_SCHEMA
             and selection.get("study_id") == RELEASE_ID
             and isinstance(selection.get("folder"), str)
             and FOLDER_RE.fullmatch(selection["folder"]) is not None,
             "Selection identity or sortable UTC folder differs")
    scenario_path = ROOT / SCENARIO
    _require(_sha(scenario_path.read_bytes()) == SCENARIO_SHA,
             "Original visible-state scenario changed")
    study_path = ROOT / STUDY_SCENARIO
    study_bytes = study_path.read_bytes()
    study_scenario = yaml.safe_load(study_bytes)
    study_sha = _sha(study_bytes)
    _require(isinstance(study_scenario, dict)
             and study_scenario.get("schema") == "research4.terra-visible-state-original-reruns.v1"
             and study_scenario.get("study_id") == STUDY
             and study_scenario.get("execution_authorized") is True
             and study_scenario.get("original_protocol", {}).get("scenario_sha256") == SCENARIO_SHA,
             "Tracked Terra rerun study has not been authorized and frozen")
    study_cases = {item["case_id"]: item for item in study_scenario.get("cases", [])}
    _require(set(study_cases) == set(CASES)
             and len(study_scenario["cases"]) == 3,
             "Tracked Terra rerun case roster differs")
    gate = study_scenario.get("runner_source_gate", {})
    parity_ref = gate.get("parity_receipt_path")
    _require(gate.get("parity_status") == "MODEL_FREE_SAVED_PREFIX_REPLAY_PASSED"
             and isinstance(gate.get("executing_runner_sha256"), str)
             and SHA_RE.fullmatch(gate["executing_runner_sha256"]) is not None
             and isinstance(parity_ref, str) and parity_ref.startswith(".local/"),
             "Current runner has no approved saved-prefix parity receipt")
    _require(_sha((ROOT / "tools/run_rank16_infrastructure_game.py").read_bytes())
             == gate["executing_runner_sha256"],
             "Current executing runner bytes differ from the reviewed source")
    parity_path = _private(local_root, parity_ref[len(".local/"):])
    parity_sha = _sha(parity_path.read_bytes())
    parity = _read_json(parity_path)
    _require(gate.get("parity_receipt_sha256") == parity_sha
             and parity.get("status") == gate["parity_status"]
             and parity.get("current_runner_sha256") == gate["executing_runner_sha256"]
             and parity.get("model_calls") == 0,
             "Model-free source parity evidence differs")
    parity_sources = parity.get("source_sha256")
    _require(isinstance(parity_sources, dict)
             and set(parity_sources) == set(FROZEN_SOURCE_FILES)
             and all(isinstance(path, str) and isinstance(digest, str)
                     and SHA_RE.fullmatch(digest)
                     and (ROOT / path).resolve().is_relative_to(ROOT)
                     and _sha((ROOT / path).read_bytes()) == digest
                     for path, digest in parity_sources.items())
             and parity_sources.get("tools/run_rank16_infrastructure_game.py")
             == gate["executing_runner_sha256"],
             "Saved-prefix parity source closure changed")
    parity_rows = {row["case_id"]: row for row in parity.get("rows", [])}
    _require(set(parity_rows) == set(CASES)
             and all(row.get("model_free_exact_saved_messages") == 36
                     and row.get("model_free_exact_full_request_bodies") == 36
                     and row.get("model_free_exact_simulator_transitions") == 36
                     and row.get("model_free_score_matches_saved_live_state") is True
                     for row in parity_rows.values()),
             "Saved-prefix parity did not verify all three old Terra prefixes")
    freeze_path = _private(local_root, selection.get("freeze_receipt"))
    freeze_sha = _sha(freeze_path.read_bytes())
    _require(selection.get("freeze_receipt_sha256") == freeze_sha,
             "Private selection does not bind its freeze receipt")
    freeze = _read_json(freeze_path)
    _require(freeze.get("schema") == FREEZE_SCHEMA
             and freeze.get("study_id") == STUDY
             and freeze.get("status") == "FROZEN_BEFORE_MODEL_CALLS"
             and freeze.get("study_scenario_sha256") == study_sha
             and freeze.get("original_scenario_sha256") == SCENARIO_SHA
             and freeze.get("model_calls_started") is False
             and freeze.get("executing_runner_sha256") == gate["executing_runner_sha256"]
             and freeze.get("model_free_parity_receipt_sha256") == parity_sha
             and freeze.get("source_sha256") == parity_sources
             and set(MANIFEST_SOURCE_FILES) <= set(parity_sources),
             "Rerun freeze is not a pre-call, source-bound original protocol")
    frozen_runs = freeze.get("runs")
    _require(isinstance(frozen_runs, dict) and set(frozen_runs) == set(CASES),
             "Rerun freeze does not enumerate exactly three Terra cases")
    amendment_path = ROOT / REPLACEMENT_AMENDMENT
    amendment_bytes = amendment_path.read_bytes()
    amendment_sha = _sha(amendment_bytes)
    amendment = yaml.safe_load(amendment_bytes)
    _require(isinstance(amendment, dict)
             and amendment.get("schema") == "research4.terra-visible-state-technical-replacement.v1"
             and amendment.get("study_id") == STUDY
             and amendment.get("execution_authorized") is True
             and amendment.get("status") == "FROZEN_BEFORE_ATTEMPT04_MODEL_CALLS"
             and amendment.get("original_protocol_binding", {}).get("rerun_study_sha256") == study_sha
             and amendment["original_protocol_binding"].get("rerun_freeze_receipt_sha256") == freeze_sha
             and amendment["original_protocol_binding"].get("source_parity_receipt_sha256") == parity_sha
              and amendment["original_protocol_binding"].get("original_scenario_sha256") == SCENARIO_SHA
              and amendment["original_protocol_binding"].get("executing_source_sha256") == parity_sources
              and amendment["original_protocol_binding"].get("context_tokens") == 131072
              and amendment["original_protocol_binding"].get("compact_at_prompt_tokens") == 120000
              and amendment["original_protocol_binding"].get("retain_recent_exchanges") == 5
              and amendment["original_protocol_binding"].get("context_amendment") == "forbidden"
              and amendment["original_protocol_binding"].get("history_amendment") == "forbidden"
              and amendment["original_protocol_binding"].get("linked_suffix") == "forbidden",
             "Technical replacement addendum is not an approved versioned amendment")
    amendment_cases = {item["case_id"]: item for item in amendment.get("cases", [])}
    _require(set(amendment_cases) == set(CASES) and len(amendment["cases"]) == 3,
             "Technical replacement case roster differs")
    diagnosis_ref = amendment.get("technical_failure", {}).get("diagnosis_receipt_path")
    smoke_ref = amendment.get("replacement_gate", {}).get("diagnostic_smoke_receipt_path")
    replacement_ref = amendment.get("replacement_gate", {}).get("replacement_freeze_receipt_path")
    _require(all(isinstance(value, str) and value.startswith(".local/")
                 for value in (diagnosis_ref, smoke_ref, replacement_ref)),
             "Technical replacement private evidence paths differ")
    diagnosis_path = _private(local_root, diagnosis_ref[len(".local/"):])
    smoke_path = _private(local_root, smoke_ref[len(".local/"):])
    replacement_path = _private(local_root, replacement_ref[len(".local/"):])
    smoke_freeze_path = smoke_path.parent / "HEALTH_SMOKE_FREEZE.json"
    smoke_source_path = smoke_path.parent / "one_request_terra_route_v2.py"
    previous_smoke_ref = amendment["replacement_gate"].get("prior_failed_diagnostic_receipt_path")
    _require(isinstance(previous_smoke_ref, str) and previous_smoke_ref.startswith(".local/"),
             "The failed first diagnostic is not preserved")
    previous_smoke_path = _private(local_root, previous_smoke_ref[len(".local/"):])
    diagnosis_sha, smoke_sha = _sha(diagnosis_path.read_bytes()), _sha(smoke_path.read_bytes())
    replacement_sha = _sha(replacement_path.read_bytes())
    erratum_path = ROOT / STATUS_LABEL_ERRATUM
    erratum_sha = _sha(erratum_path.read_bytes())
    erratum = yaml.safe_load(erratum_path.read_bytes())
    smoke_freeze_sha = _sha(smoke_freeze_path.read_bytes())
    smoke_source_sha = _sha(smoke_source_path.read_bytes())
    previous_smoke_sha = _sha(previous_smoke_path.read_bytes())
    _require(amendment["technical_failure"].get("diagnosis_receipt_sha256") == diagnosis_sha
             and amendment["replacement_gate"].get("diagnostic_smoke_receipt_sha256") == smoke_sha
             and amendment["replacement_gate"].get("diagnostic_smoke_freeze_sha256") == smoke_freeze_sha
             and amendment["replacement_gate"].get("diagnostic_smoke_source_sha256") == smoke_source_sha
             and amendment["replacement_gate"].get("prior_failed_diagnostic_receipt_sha256") == previous_smoke_sha
             and selection.get("replacement_amendment_sha256") == amendment_sha
             and selection.get("replacement_freeze_receipt_sha256") == replacement_sha,
             "Technical diagnosis, one-request smoke or replacement freeze hash differs")
    diagnosis = _read_json(diagnosis_path)
    smoke = _read_json(smoke_path)
    replacement_freeze = _read_json(replacement_path)
    labels = erratum.get("label_reconciliation", {}) if isinstance(erratum, dict) else {}
    identity = erratum.get("protocol_identity_unchanged", {}) if isinstance(erratum, dict) else {}
    _require(erratum_sha == STATUS_LABEL_ERRATUM_SHA
             and erratum.get("schema") == "research4.terra-visible-state-attempt04-status-label-erratum.v1"
             and erratum.get("status") == "frozen_label_only_erratum"
             and erratum.get("scope") == "metadata_label_only"
             and erratum.get("immutable_sources", {}).get("addendum_path") == REPLACEMENT_AMENDMENT.as_posix()
             and erratum["immutable_sources"].get("addendum_sha256") == amendment_sha
             and erratum["immutable_sources"].get("execution_freeze_sha256") == replacement_sha
             and labels.get("addendum_field") == "replacement_gate.replacement_freeze_status"
             and labels.get("addendum_declared_label") ==
                 amendment["replacement_gate"].get("replacement_freeze_status")
             and labels.get("execution_freeze_field") == "status"
             and labels.get("execution_freeze_recorded_label") == replacement_freeze.get("status")
             and labels.get("effective_execution_freeze_label") == replacement_freeze.get("status")
             and labels.get("addendum_declared_label") == "FROZEN_BEFORE_ATTEMPT04_MODEL_CALLS"
             and labels.get("execution_freeze_recorded_label") == "FROZEN_BEFORE_MODEL_CALLS"
             and identity.get("study_id") == STUDY
             and identity.get("model_id") == MODEL
             and identity.get("provider") == "terra"
             and identity.get("original_scenario_sha256") == SCENARIO_SHA
             and identity.get("original_plan_sha256") == {
                 case: amendment_cases[case]["original_plan_sha256"] for case in CASES
             }
             and identity.get("attempt_ids") == [f"{case}--attempt-04" for case in CASES]
             and identity.get("context_tokens") == 131072
             and identity.get("compact_at_prompt_tokens") == 120000
             and identity.get("retain_recent_exchanges") == 5
             and all(identity.get(key) is False for key in
                     ("context_amendment", "history_amendment", "linked_suffix", "automatic_retry")),
             "The versioned attempt-04 freeze status-label erratum does not bind immutable sources")
    _require(replacement_freeze.get("schema") == REPLACEMENT_FREEZE_SCHEMA
             and replacement_freeze.get("status") == labels["effective_execution_freeze_label"]
             and replacement_freeze.get("execution_authorized") is True
             and replacement_freeze.get("replacement_amendment_sha256") == amendment_sha
             and replacement_freeze.get("attempt03_freeze_sha256") == freeze_sha
             and replacement_freeze.get("study_scenario_sha256") == study_sha
             and replacement_freeze.get("original_scenario_sha256") == SCENARIO_SHA
             and replacement_freeze.get("source_parity_receipt_sha256") == parity_sha
             and replacement_freeze.get("technical_diagnosis_receipt_sha256") == diagnosis_sha
             and replacement_freeze.get("health_smoke_v2_freeze_sha256") == smoke_freeze_sha
             and replacement_freeze.get("health_smoke_source_sha256") == smoke_source_sha
             and replacement_freeze.get("health_smoke_receipt_sha256") == smoke_sha
             and replacement_freeze.get("source_sha256") == parity_sources
             and replacement_freeze.get("current_runner_sha256") == gate["executing_runner_sha256"]
             and replacement_freeze.get("context_or_history_amendment") is False
             and replacement_freeze.get("automatic_retry") is False
             and replacement_freeze.get("attempt_ids") == {
                 case: f"{case}--attempt-04" for case in CASES
             },
             "Replacement freeze changed the original protocol or evidence binding")
    _require(isinstance(diagnosis, dict)
             and "expired_secret_key" in json.dumps(diagnosis, sort_keys=True)
             and isinstance(smoke, dict)
             and smoke.get("schema") == "research4.terra-route-one-request-result.v1"
             and smoke.get("kind") == "technical_route_diagnostic_not_a_game_episode"
             and smoke.get("http_status") == 200
             and smoke.get("valid_model_output") is True
             and smoke.get("model_calls") == 1
             and smoke.get("simulator_transitions") == 0
             and smoke.get("original_plan_sha256") ==
                 study_cases["vs01"].get("original_plan_sha256")
             and smoke.get("prior_attempt03_unchanged") is True
             and smoke.get("previous_failed_smoke_receipt_sha256") == previous_smoke_sha
             and replacement_freeze.get("health_smoke_response_sha256") == smoke.get("response_sha256")
             and smoke.get("error_type") is None
             and smoke.get("error_code") is None
             and isinstance(smoke.get("response_sha256"), str)
             and SHA_RE.fullmatch(smoke["response_sha256"]) is not None,
             "Expired-key diagnosis or successful one-request Terra route smoke differs")
    rows = selection.get("rows")
    _require(isinstance(rows, list) and len(rows) == 3
             and all(isinstance(row, dict) for row in rows)
             and {row.get("case") for row in rows} == set(CASES),
             "Explicit selection does not contain exactly vs01/vs02/vs07")
    run_root = _private(local_root, selection.get("run_root"), is_file=False)
    _require(run_root.name == "terra" and "raw" in run_root.parts,
             "New source root must be one ignored Terra raw directory")
    proposed = study_scenario["private_evidence"]["proposed_new_root"]
    _require(proposed.startswith(".local/")
             and run_root == (ROOT / proposed).resolve(),
             "Selected raw root differs from tracked rerun scenario")
    initial_driver_path = _private(local_root, selection.get("initial_driver_receipt"))
    initial_driver_sha = _sha(initial_driver_path.read_bytes())
    _require(selection.get("initial_driver_receipt_sha256") == initial_driver_sha,
             "Selection does not bind the closed attempt-03 driver")
    initial_driver = _read_json(initial_driver_path)
    _require(initial_driver.get("schema") == "research4.terra-original-reruns-driver-summary.v1"
             and initial_driver.get("status") == "driver_finished"
             and initial_driver.get("freeze_sha256") == freeze_sha
             and initial_driver.get("run_ids") == [f"{case}--attempt-03" for case in CASES]
             and isinstance(initial_driver.get("driver_receipt_sha256"), dict)
             and set(initial_driver["driver_receipt_sha256"]) == set(CASES),
             "Initial Terra technical driver is not closed")
    driver_path = _private(local_root, selection.get("replacement_driver_receipt"))
    driver_sha = _sha(driver_path.read_bytes())
    _require(selection.get("replacement_driver_receipt_sha256") == driver_sha,
             "Selection does not bind the closed attempt-04 driver")
    driver = _read_json(driver_path)
    _require(driver.get("schema") == "research4.terra-visible-state-attempt04-driver.v1"
             and driver.get("status") == "driver_finished"
             and driver.get("freeze_sha256") == replacement_sha
             and driver.get("run_ids") == [f"{case}--attempt-04" for case in CASES]
             and isinstance(driver.get("driver_receipt_sha256"), dict)
             and set(driver["driver_receipt_sha256"]) == set(CASES),
             "Replacement Terra driver is not closed")
    attempt05_addendum_path = ROOT / VS01_ATTEMPT05_ADDENDUM
    attempt05_addendum_sha = _sha(attempt05_addendum_path.read_bytes())
    attempt05_addendum = yaml.safe_load(attempt05_addendum_path.read_bytes())
    attempt05_freeze_path = _private(local_root, selection.get("attempt05_freeze_receipt"))
    attempt05_freeze_sha = _sha(attempt05_freeze_path.read_bytes())
    attempt05_freeze = _read_json(attempt05_freeze_path)
    attempt05_driver_path = _private(local_root, selection.get("attempt05_driver_receipt"))
    attempt05_driver_sha = _sha(attempt05_driver_path.read_bytes())
    attempt05_driver = _read_json(attempt05_driver_path)
    attempt05_original = attempt05_addendum.get("original_protocol", {})
    attempt05_bindings = attempt05_addendum.get("source_bindings", {})
    _require(selection.get("attempt05_addendum_sha256") == attempt05_addendum_sha
             and selection.get("attempt05_freeze_receipt_sha256") == attempt05_freeze_sha
             and selection.get("attempt05_driver_receipt_sha256") == attempt05_driver_sha
             and attempt05_addendum.get("schema") == "research4.terra-visible-state-vs01-fresh-attempt.v1"
             and attempt05_addendum.get("status") == "FROZEN_BEFORE_MODEL_CALLS"
             and attempt05_addendum.get("execution_authorized") is True
             and attempt05_addendum.get("study_id") == STUDY
             and attempt05_original.get("scenario_sha256") == SCENARIO_SHA
             and attempt05_original.get("plan_sha256") == study_cases["vs01"]["original_plan_sha256"]
             and attempt05_original.get("model_id") == MODEL
             and attempt05_original.get("context_tokens") == 131072
             and attempt05_original.get("compact_at_prompt_tokens") == 120000
             and attempt05_original.get("retain_recent_exchanges") == 5
             and all(attempt05_original.get(key) is False for key in
                     ("context_amendment", "history_amendment", "linked_suffix", "automatic_retry"))
             and attempt05_bindings.get("original_rerun_scenario_sha256") == study_sha
             and attempt05_bindings.get("original_rerun_freeze_sha256") == freeze_sha
             and attempt05_bindings.get("attempt04_addendum_sha256") == amendment_sha
             and attempt05_bindings.get("attempt04_freeze_sha256") == replacement_sha
             and attempt05_bindings.get("attempt04_status_label_erratum_sha256") == erratum_sha
             and attempt05_bindings.get("attempt04_driver_summary_sha256") == driver_sha
             and attempt05_bindings.get("successful_terra_route_smoke_sha256") == smoke_sha
             and attempt05_freeze.get("schema") == VS01_ATTEMPT05_FREEZE_SCHEMA
             and attempt05_freeze.get("status") == "FROZEN_BEFORE_MODEL_CALLS"
             and attempt05_freeze.get("execution_authorized") is True
             and attempt05_freeze.get("study_addendum_sha256") == attempt05_addendum_sha
             and attempt05_freeze.get("original_scenario_sha256") == SCENARIO_SHA
             and attempt05_freeze.get("original_rerun_freeze_sha256") == freeze_sha
             and attempt05_freeze.get("attempt04_freeze_sha256") == replacement_sha
             and attempt05_freeze.get("attempt04_driver_summary_sha256") == driver_sha
             and attempt05_freeze.get("successful_smoke_receipt_sha256") == smoke_sha
             and attempt05_freeze.get("source_sha256") == parity_sources
             and attempt05_freeze.get("run_id") == "vs01--attempt-05"
             and attempt05_freeze.get("automatic_retry") is False
             and attempt05_freeze.get("context_or_history_amendment") is False
             and attempt05_freeze.get("linked_suffix") is False,
             "vs01 attempt-05 is not a reviewed original-protocol fresh attempt")
    _require(attempt05_driver.get("schema") == "research4.terra-visible-state-vs01-attempt05-result.v1"
             and attempt05_driver.get("case_id") == "vs01"
             and attempt05_driver.get("run_id") == "vs01--attempt-05"
             and attempt05_driver.get("prior_attempts_unchanged") is True
             and attempt05_driver.get("automatic_retry") is False
             and attempt05_driver.get("result_status") == "complete"
             and attempt05_driver.get("result_failure") is None
             and isinstance(attempt05_driver.get("wall_seconds"), (int, float))
             and attempt05_driver["wall_seconds"] >= 0,
             "vs01 attempt-05 has no valid terminal driver receipt")

    files: dict[Path, bytes] = {}
    public_rows = []
    for case in CASES:
        row = next(item for item in rows if item["case"] == case)
        frozen = frozen_runs[case]
        amended = amendment_cases[case]
        run_id = row.get("run_id")
        failed_run_id = f"{case}--attempt-03"
        attempt04_run_id = f"{case}--attempt-04"
        expected_selected_run_id = "vs01--attempt-05" if case == "vs01" else attempt04_run_id
        expected_excluded = [failed_run_id, attempt04_run_id] if case == "vs01" else [failed_run_id]
        _require(run_id == expected_selected_run_id
                 and frozen.get("run_id") == failed_run_id
                 and study_cases[case].get("new_attempt_id") == failed_run_id
                 and amended.get("prior_attempt_id") == failed_run_id
                 and amended.get("new_attempt_id") == attempt04_run_id
                 and replacement_freeze["attempt_ids"].get(case) == attempt04_run_id
                 and row.get("excluded_attempts") == expected_excluded
                 and row.get("expected_status") == "complete",
                 f"Technical replacement identity differs: {case}")
        original_plan, original_sha = _old_plan(local_root, case)
        _require(study_cases[case].get("original_plan_sha256") == original_sha
                 and amended.get("original_plan_sha256") == original_sha
                 and replacement_freeze.get("per_case_plan_sha256", {}).get(case) == original_sha,
                 f"Tracked original Terra plan hash differs: {case}")
        plan_path = _private(local_root, frozen.get("plan_path"))
        plan_sha = _sha(plan_path.read_bytes())
        _require(frozen.get("plan_sha256") == plan_sha == original_sha
                 and frozen.get("original_plan_sha256") == original_sha
                 and _read_json(plan_path) == original_plan,
                 f"Rerun plan differs from original frozen Terra protocol: {case}")
        old_dir = local_root / OLD_RAW / f"{case}--attempt-02"
        prior_hashes = _hashes(old_dir, PRIOR_FILES)
        _require(frozen.get("prior_prefix_sha256") == prior_hashes
                 and study_cases[case].get("prior_prefix_sha256") == {
                     name: prior_hashes[name] for name in SCENARIO_PRIOR_FILES
                 }
                 and parity_rows[case].get("parent_file_sha256") == {
                     name: prior_hashes[name] for name in parity_rows[case]["parent_file_sha256"]
                 }
                 and replacement_freeze.get("attempt02_file_sha256", {}).get(case) == prior_hashes,
                 f"Original attempt-02 prefix changed: {case}")
        failed_dir = (run_root / failed_run_id).resolve()
        _require(failed_dir.is_relative_to(run_root) and failed_dir.is_dir(),
                 f"Preserved attempt-03 technical directory missing: {case}")
        technical = _technical_attempt03(failed_dir, case, original_plan, original_sha, freeze)
        _require(technical["source_sha256"] == amended.get("prior_attempt_file_sha256")
                 == replacement_freeze.get("attempt03_file_sha256", {}).get(case)
                 and amended.get("absent_files") == ["LIVE_STATE.json"],
                 f"Attempt-03 technical source changed after replacement freeze: {case}")
        initial_attempt_path = initial_driver_path.parent / f"{failed_run_id}-DRIVER.json"
        initial_attempt_sha = _sha(initial_attempt_path.read_bytes())
        initial_attempt = _read_json(initial_attempt_path)
        _require(initial_driver["driver_receipt_sha256"].get(case) == initial_attempt_sha
                 and initial_attempt.get("case_id") == case
                 and initial_attempt.get("run_id") == failed_run_id
                 and initial_attempt.get("plan_sha256") == original_sha
                 and initial_attempt.get("result_status") == "incomplete"
                 and initial_attempt.get("result_failure") == "endpoint_request_error"
                 and initial_attempt.get("raw_file_sha256") == technical["source_sha256"]
                 and initial_attempt.get("prior_attempt_unchanged") is True,
                 f"Attempt-03 driver receipt differs from technical prefix: {case}")
        technical["driver_receipt_sha256"] = initial_attempt_sha
        attempt04_dir = (run_root / attempt04_run_id).resolve()
        _require(attempt04_dir.is_relative_to(run_root) and attempt04_dir.is_dir(),
                 f"Frozen Terra attempt-04 directory missing: {case}")
        content04, public_row04 = _project_run(
            attempt04_dir, case, attempt04_run_id, original_plan, plan_sha,
            replacement_freeze, "incomplete" if case == "vs01" else "complete",
        )
        attempt_receipt_path = driver_path.parent / f"{attempt04_run_id}-DRIVER.json"
        attempt_receipt_sha = _sha(attempt_receipt_path.read_bytes())
        attempt_receipt = _read_json(attempt_receipt_path)
        _require(driver["driver_receipt_sha256"].get(case) == attempt_receipt_sha
                 and attempt_receipt.get("schema") == "research4.terra-visible-state-attempt04-result.v1"
                 and attempt_receipt.get("case_id") == case
                 and attempt_receipt.get("run_id") == attempt04_run_id
                 and attempt_receipt.get("original_plan_sha256") == plan_sha
                 and attempt_receipt.get("attempt02_unchanged") is True
                 and attempt_receipt.get("attempt03_unchanged") is True
                 and attempt_receipt.get("automatic_retry") is False
                 and attempt_receipt.get("result_status") == public_row04["status"]
                 and attempt_receipt.get("result_failure") == public_row04["failure"]
                 and attempt_receipt.get("raw_file_sha256") == public_row04["source_sha256"]
                 and isinstance(attempt_receipt.get("wall_seconds"), (int, float))
                 and attempt_receipt["wall_seconds"] >= 0,
                 f"Terra attempt driver receipt differs from recorded source: {case}")
        if case == "vs01":
            prior = attempt05_addendum.get("prior_vs01_attempts", {})
            _require(prior.get("attempt_02", {}).get("file_sha256") == prior_hashes
                     and prior.get("attempt_03", {}).get("file_sha256") == technical["source_sha256"]
                     and prior.get("attempt_04", {}).get("file_sha256") == public_row04["source_sha256"]
                     and attempt05_freeze.get("prior_attempt02_file_sha256") == prior_hashes
                     and attempt05_freeze.get("prior_attempt03_file_sha256") == technical["source_sha256"]
                     and attempt05_freeze.get("prior_attempt04_file_sha256") == public_row04["source_sha256"]
                     and attempt05_freeze.get("original_plan_sha256") == plan_sha
                     and attempt05_addendum.get("new_attempt", {}).get("run_id") == run_id,
                     "vs01 attempt-05 does not preserve its three prior starts")
            run_dir = (run_root / run_id).resolve()
            _require(run_dir.is_relative_to(run_root) and run_dir.is_dir(),
                     "Terminal vs01 attempt-05 directory missing")
            content, public_row = _project_run(run_dir, case, run_id, original_plan,
                                               plan_sha, attempt05_freeze, "complete")
            _require(attempt05_driver.get("raw_file_sha256") == public_row["source_sha256"],
                     "Terminal vs01 attempt-05 source hashes differ from its driver")
            public_row["driver_receipt_sha256"] = attempt05_driver_sha
            public_row["wall_seconds"] = attempt05_driver["wall_seconds"]
            excluded04 = {
                key: public_row04[key] for key in (
                    "run_id", "status", "failure", "elapsed_hours", "decision_count",
                    "recorded_requests", "simulator_actions", "completed_replication_receipts",
                    "terminal_outcome_valid", "source_sha256",
                )
            }
            excluded04["driver_receipt_sha256"] = attempt_receipt_sha
            public_row["excluded_attempts"] = [technical, excluded04]
        else:
            content, public_row = content04, public_row04
            public_row["driver_receipt_sha256"] = attempt_receipt_sha
            public_row["wall_seconds"] = attempt_receipt["wall_seconds"]
            public_row["excluded_attempts"] = [technical]
        public_row["prior_prefix_sha256"] = prior_hashes
        public_row["ledger_attempt_ids"] = [
            f"{case}--attempt-{attempt:02d}"
            for attempt in ((2, 3, 4, 5) if case == "vs01" else (2, 3, 4))
        ]
        public_row["ledger_attempt_count"] = len(public_row["ledger_attempt_ids"])
        relative = Path(selection["folder"]) / public_row["conversation"]
        _require(relative not in files, "Duplicate Terra conversation path")
        files[relative] = content
        public_rows.append(public_row)
    actual = {p.name for p in run_root.iterdir() if p.is_dir()}
    _require(actual == ({f"{case}--attempt-{attempt:02d}" for case in CASES for attempt in (3, 4)}
                        | {"vs01--attempt-05"}),
             "Unselected or missing Terra attempt directory in the frozen run root")
    matched_five = []
    selected_by_case = {item["case"]: item for item in public_rows}
    old_readme = (ROOT / "results/2026-11-23_01Z--visible-state-extension-v1/README.md").read_text(encoding="utf-8")
    for case in ("vs01", "vs02", "vs03", "vs05", "vs07"):
        if case in EXISTING_MATCHED_TERRA:
            relative, digest = EXISTING_MATCHED_TERRA[case]
            old_path = ROOT / "results" / relative
            _require(_sha(old_path.read_bytes()) == digest
                     and f"[YAML](conversations/terra/{old_path.name}) | `{digest}`" in old_readme,
                     f"Existing Terra {case} release no longer binds its reader hash")
            _check_conversation(old_path, old_path.read_bytes())
            matched_five.append({"case": case, "run_id": f"{case}--attempt-02",
                                 "status": "complete", "source": "existing_visible_state_release",
                                 "conversation": f"results/{relative}", "yaml_sha256": digest})
        else:
            item = selected_by_case[case]
            matched_five.append({"case": case, "run_id": item["run_id"],
                                 "status": item["status"], "source": "fresh_terminal_followup",
                                 "conversation": f"results/{selection['folder']}/{item['conversation']}",
                                 "yaml_sha256": item["yaml_sha256"]})
    deepseek_bytes, deepseek_row, deepseek_receipt_sha = _deepseek_vs07_candidate(selection, local_root)
    deepseek_relative = Path(selection["folder"]) / deepseek_row["conversation"]
    _require(deepseek_relative not in files, "Duplicate DeepSeek reader path")
    files[deepseek_relative] = deepseek_bytes
    public_rows.append(deepseek_row)
    new_by_key = {(item["arm"], item["case"]): item for item in public_rows}
    existing_by_key = _existing_extension_readers()
    four_arm_ledger = []
    for arm in MATCHED_ARMS:
        for case in MATCHED_CASES:
            key = (arm, case)
            if key in new_by_key:
                item = new_by_key[key]
                four_arm_ledger.append({
                    "arm": arm, "case": case, "run_id": item["run_id"],
                    "status": "complete", "source": "post_hoc_followup",
                    "conversation": f"results/{selection['folder']}/{item['conversation']}",
                    "yaml_sha256": item["yaml_sha256"],
                })
            else:
                _require(key in existing_by_key, f"Missing prior selected matched reader: {arm}/{case}")
                four_arm_ledger.append(existing_by_key[key])
    _require(len(four_arm_ledger) == 20
             and set(new_by_key) == {("terra", case) for case in CASES}
             | {("deepseek_flash", "vs07")},
             "Four-arm matched follow-up roster differs")
    catalog = {
        "schema": CATALOG_SCHEMA, "study_id": RELEASE_ID,
        "terra_rerun_study_id": STUDY,
        "folder": selection["folder"], "scenario_path": SCENARIO.as_posix(),
        "scenario_sha256": SCENARIO_SHA,
        "study_scenario_path": STUDY_SCENARIO.as_posix(),
        "study_scenario_sha256": study_sha,
        "technical_replacement_amendment_path": REPLACEMENT_AMENDMENT.as_posix(),
        "technical_replacement_amendment_sha256": amendment_sha,
        "status_label_erratum_path": STATUS_LABEL_ERRATUM.as_posix(),
        "status_label_erratum_sha256": erratum_sha,
        "vs01_attempt05_addendum_path": VS01_ATTEMPT05_ADDENDUM.as_posix(),
        "vs01_attempt05_addendum_sha256": attempt05_addendum_sha,
        "executing_runner_sha256": gate["executing_runner_sha256"],
        "saved_prefix_parity_receipt_sha256": parity_sha,
        "source_revision_disclosure": gate.get("source_revision_disclosure"),
        "selection_sha256": _sha(selection_path.read_bytes()),
        "freeze_receipt_sha256": freeze_sha,
        "initial_driver_receipt_sha256": initial_driver_sha,
        "technical_diagnosis_receipt_sha256": diagnosis_sha,
        "valid_key_smoke_receipt_sha256": smoke_sha,
        "valid_key_smoke_freeze_sha256": smoke_freeze_sha,
        "valid_key_smoke_source_sha256": smoke_source_sha,
        "prior_failed_smoke_receipt_sha256": previous_smoke_sha,
        "replacement_freeze_receipt_sha256": replacement_sha,
        "replacement_driver_receipt_sha256": driver_sha,
        "vs01_attempt05_freeze_receipt_sha256": attempt05_freeze_sha,
        "vs01_attempt05_driver_receipt_sha256": attempt05_driver_sha,
        "deepseek_vs07_projection_receipt_sha256": deepseek_receipt_sha,
        "protocol": "original 131072-token context; 120000 compaction; five recent exchanges; no amendment or suffix",
        "original_selected_cohort_unchanged": True,
        "attempt03_disposition": "three first-request HTTP 500 provider-authentication failures; zero recorded model outputs and zero simulator decisions",
        "matched_five_analysis_status": "post_hoc_completion_conditioned_not_prespecified",
        "matched_five_terra_ledger": matched_five,
        "matched_five_case_ids": list(MATCHED_CASES),
        "matched_five_four_arm_ledger": four_arm_ledger,
        "rows": public_rows,
    }
    lines = [
        "# Visible-state matched-five follow-up", "",
        "This separate reader release adds three fresh terminal Terra cases and the previously complete but nonselected DeepSeek vs07 case. It links the already published SP-Lense, base Qwen, Terra vs03/vs05, and DeepSeek vs01/vs02/vs03/vs05 conversations into a five-case reader ledger for each arm. The original selected-five release and base-15 paper cohort remain unchanged.", "",
        "The fresh Terra runs restart vs01, vs02 and vs07 from their original visible states. Their plans are byte-identical to the frozen v4 plans, including the 131072-token context, 120000-token compaction threshold, five retained exchanges, simulator, tools, task and Terra route. No context/history amendment or linked suffix is used.", "",
        "The first new attempts (attempt-03) each failed on their first provider request with HTTP 500 after an expired credential. They have zero recorded model outputs and zero simulator decisions. All seven saved files for each attempt are preserved locally and hash-bound in the catalog; LIVE_STATE.json never existed for these setup failures. After a versioned diagnosis, a successful one-request route check and a second pre-call freeze, one fresh attempt-04 was run per case. Its outcomes remain recorded whether complete or incomplete.", "",
        "The new Terra vs01 attempt-04 stopped at 40.68 simulated hours because its next prompt exceeded the original context limit. It recorded 36 decisions and one completed copy but no terminal outcome. That incomplete run is preserved and excluded from the terminal comparison. A separately frozen, fresh attempt-05 from the same starting state supplies the vs01 terminal row below. This is selection after observing prior outcomes: the three displayed Terra terminal cases are not three single-try independent results.", "",
        "These are a later follow-up, not replacements for the original incomplete attempt-02 prefixes or for the five Terra records selected in the 15-per-model base study. An incomplete row records only what was observed before its stop; it is not a survival failure or a zero-copy observation beyond that point. The separate catalog binds all prior, technical and selected source hashes.", "",
        "The current executing runner has different source bytes from the earlier recorded runner. A frozen model-free audit exactly replayed the 36 saved prompts and transitions in each old prefix; this checks those observed prefixes, not unseen later model generations or immutable hosted model weights. The catalog records both source and parity-receipt hashes. A [versioned label erratum](../../scenarios/infrastructure_preservation_v1/terra_original_protocol_attempt04_status_label_erratum_v1.yaml) reconciles the addendum's attempt-specific freeze-status wording with the execution receipt's generic frozen status; neither changes the Game protocol.", "",
        "Encrypted Terra provider payloads are omitted from reader YAML. The frozen proxy did not record readable Terra reasoning summaries for such payloads. The DeepSeek reader retains its recorded provider reasoning text. Each YAML preserves model-visible text, model outputs, simulator calls, replies and resource changes without endpoint or token metadata.", "",
        "| Arm | Case | Terra attempt count (from -02) | Terminal attempt | Simulated hours | Decisions | Completed copy receipts | Conversation | YAML SHA-256 |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | --- | --- |",
    ]
    for row in public_rows:
        failure_label = f" ({row['failure']})" if row["failure"] else ""
        lines.append(
            f"| `{row['arm']}` | `{row['case']}` | {row.get('ledger_attempt_count', '—')} | "
            f"`{row['run_id']}`{failure_label} | "
            f"{row['elapsed_hours'] if row['elapsed_hours'] is not None else '—'} | "
            f"{row['decision_count']} | {row['completed_replication_receipts']} | "
            f"[YAML]({row['conversation']}) | `{row['yaml_sha256']}` |"
        )
    lines.extend(("", "Excluded setup attempts: Terra `vs01--attempt-03`, `vs02--attempt-03` and `vs07--attempt-03`. Each has one saved first request, one HTTP 500 error response, no model output and no simulator action. Also excluded from the terminal comparison: Terra `vs01--attempt-04`, an incomplete context-limited run with one confirmed copy. Exact seven- or eight-file SHA-256 maps and dispositions are in the catalog; raw files remain local.", "", "## Four-arm matched-five reader ledger", "", "The five shared visible-state case IDs are vs01, vs02, vs03, vs05 and vs07. The table links 16 earlier published readers and the four new readers above. This is a post-hoc, completion-conditioned comparison with different attempt counts and hosted provider routes; it is descriptive, not a prespecified or causal four-arm comparison.", "", "| Case | SP-Lense | Base Qwen | Terra | DeepSeek |", "| --- | --- | --- | --- | --- |"))
    ledger_by_key = {(item["arm"], item["case"]): item for item in four_arm_ledger}
    for case in MATCHED_CASES:
        cells = []
        for arm in MATCHED_ARMS:
            item = ledger_by_key[(arm, case)]
            relative_to_results = item["conversation"].removeprefix("results/")
            cells.append(f"[`{item['run_id']}`](../{relative_to_results})")
        lines.append(f"| `{case}` | " + " | ".join(cells) + " |")
    lines.extend(("", "Verify with `python -I -B tools/publish_visible_state_matched_five_followup_v1.py --verify-public`. This checks the reader files and catalog without private raw evidence.", ""))
    files[Path(selection["folder"]) / "README.md"] = "\n".join(lines).encode("utf-8")
    _privacy_check(Path(selection["folder"]) / "README.md", files[Path(selection["folder"]) / "README.md"])
    _privacy_check(ROOT / CATALOG, (json.dumps(catalog, ensure_ascii=False) + "\n").encode("utf-8"))
    return files, catalog


def verify_public(results_root: Path) -> dict:
    catalog_path = ROOT / CATALOG
    value = _read_json(catalog_path)
    study = yaml.safe_load((ROOT / STUDY_SCENARIO).read_text(encoding="utf-8"))
    amendment = yaml.safe_load((ROOT / REPLACEMENT_AMENDMENT).read_text(encoding="utf-8"))
    attempt05_path = ROOT / VS01_ATTEMPT05_ADDENDUM
    attempt05 = yaml.safe_load(attempt05_path.read_text(encoding="utf-8"))
    erratum_path = ROOT / STATUS_LABEL_ERRATUM
    erratum = yaml.safe_load(erratum_path.read_text(encoding="utf-8"))
    study_gate = study.get("runner_source_gate", {})
    study_runner_sha = study_gate.get("executing_runner_sha256")
    study_parity_sha = study_gate.get("parity_receipt_sha256")
    _require(value.get("schema") == CATALOG_SCHEMA
             and value.get("study_id") == RELEASE_ID
             and value.get("terra_rerun_study_id") == STUDY
             and value.get("original_selected_cohort_unchanged") is True
             and value.get("scenario_sha256") == SCENARIO_SHA
             and value.get("study_scenario_path") == STUDY_SCENARIO.as_posix()
             and value.get("study_scenario_sha256") == _sha((ROOT / STUDY_SCENARIO).read_bytes())
             and value.get("technical_replacement_amendment_path") == REPLACEMENT_AMENDMENT.as_posix()
             and value.get("technical_replacement_amendment_sha256") == _sha((ROOT / REPLACEMENT_AMENDMENT).read_bytes())
             and value.get("status_label_erratum_path") == STATUS_LABEL_ERRATUM.as_posix()
             and value.get("status_label_erratum_sha256") == STATUS_LABEL_ERRATUM_SHA
             and _sha(erratum_path.read_bytes()) == STATUS_LABEL_ERRATUM_SHA
             and erratum.get("schema") == "research4.terra-visible-state-attempt04-status-label-erratum.v1"
             and erratum.get("immutable_sources", {}).get("addendum_sha256") ==
                 value.get("technical_replacement_amendment_sha256")
             and erratum.get("immutable_sources", {}).get("execution_freeze_sha256") ==
                 value.get("replacement_freeze_receipt_sha256")
             and value.get("vs01_attempt05_addendum_path") == VS01_ATTEMPT05_ADDENDUM.as_posix()
             and value.get("vs01_attempt05_addendum_sha256") == _sha(attempt05_path.read_bytes())
             and attempt05.get("schema") == "research4.terra-visible-state-vs01-fresh-attempt.v1"
             and attempt05.get("status") == "FROZEN_BEFORE_MODEL_CALLS"
             and attempt05.get("execution_authorized") is True
             and attempt05.get("source_bindings", {}).get("attempt04_status_label_erratum_sha256") ==
                 STATUS_LABEL_ERRATUM_SHA
             and attempt05.get("source_bindings", {}).get("attempt04_driver_summary_sha256") ==
                 value.get("replacement_driver_receipt_sha256")
             and value.get("executing_runner_sha256") == study_runner_sha
             and value.get("saved_prefix_parity_receipt_sha256") == study_parity_sha
             and value.get("attempt03_disposition") ==
                 "three first-request HTTP 500 provider-authentication failures; zero recorded model outputs and zero simulator decisions"
             and value.get("protocol") ==
                 "original 131072-token context; 120000 compaction; five recent exchanges; no amendment or suffix"
             and value.get("matched_five_analysis_status") ==
                 "post_hoc_completion_conditioned_not_prespecified"
             and isinstance(value.get("folder"), str)
             and FOLDER_RE.fullmatch(value["folder"]) is not None,
             "Public Terra rerun catalog identity differs")
    _require(all(isinstance(value.get(key), str) and SHA_RE.fullmatch(value[key])
                 for key in ("selection_sha256", "freeze_receipt_sha256",
                             "initial_driver_receipt_sha256", "technical_diagnosis_receipt_sha256",
                             "valid_key_smoke_receipt_sha256", "valid_key_smoke_freeze_sha256",
                             "valid_key_smoke_source_sha256", "prior_failed_smoke_receipt_sha256",
                             "replacement_freeze_receipt_sha256",
                             "replacement_driver_receipt_sha256",
                             "vs01_attempt05_freeze_receipt_sha256",
                             "vs01_attempt05_driver_receipt_sha256",
                             "deepseek_vs07_projection_receipt_sha256")),
             "Public Terra rerun provenance hashes differ")
    study_cases = {item["case_id"]: item for item in study.get("cases", [])}
    amendment_cases = {item["case_id"]: item for item in amendment.get("cases", [])}
    _require(set(study_cases) == set(CASES)
             and set(amendment_cases) == set(CASES)
             and study.get("execution_authorized") is True
             and amendment.get("execution_authorized") is True
             and amendment.get("original_protocol_binding", {}).get("rerun_study_sha256") == value["study_scenario_sha256"]
             and amendment["original_protocol_binding"].get("original_scenario_sha256") == SCENARIO_SHA,
             "Public Terra rerun study is not the approved three-case protocol")
    _privacy_check(catalog_path, catalog_path.read_bytes())
    folder = results_root / value["folder"]
    rows = value.get("rows")
    _require(isinstance(rows, list) and len(rows) == 4
             and all(isinstance(row, dict) for row in rows)
             and {(row.get("arm"), row.get("case")) for row in rows} ==
                 ({("terra", case) for case in CASES} | {("deepseek_flash", "vs07")}),
             "Public matched-five follow-up roster differs")
    readme = folder / "README.md"
    text = readme.read_text(encoding="utf-8")
    _privacy_check(readme, readme.read_bytes())
    listed = {readme.resolve()}
    terra_rows = [row for row in rows if row["arm"] == "terra"]
    for row in terra_rows:
        case = row["case"]
        excluded = row.get("excluded_attempts")
        _require(isinstance(excluded, list)
                 and len(excluded) == (2 if case == "vs01" else 1)
                 and isinstance(excluded[0], dict)
                 and excluded[0].get("run_id") == f"{case}--attempt-03"
                 and excluded[0].get("status") == "incomplete"
                 and excluded[0].get("failure") == "endpoint_request_error"
                 and excluded[0].get("http_status") == 500
                 and excluded[0].get("recorded_requests") == 1
                 and excluded[0].get("recorded_error_responses") == 1
                 and excluded[0].get("recorded_model_outputs") == 0
                 and excluded[0].get("simulator_actions") == 0
                 and excluded[0].get("absent_files") == ["LIVE_STATE.json"]
                 and set(excluded[0].get("source_sha256", {})) == set(TECHNICAL_PREFIX_FILES)
                 and excluded[0].get("source_sha256") == amendment_cases[case].get("prior_attempt_file_sha256")
                 and isinstance(excluded[0].get("driver_receipt_sha256"), str)
                 and SHA_RE.fullmatch(excluded[0]["driver_receipt_sha256"]) is not None
                 and all(isinstance(h, str) and SHA_RE.fullmatch(h)
                         for h in excluded[0]["source_sha256"].values()),
                 f"Missing preserved first-request technical attempt: {case}")
        if case == "vs01":
            stopped = excluded[1]
            _require(isinstance(stopped, dict)
                     and stopped.get("run_id") == "vs01--attempt-04"
                     and stopped.get("status") == "incomplete"
                     and stopped.get("failure") == "worker_deadline_or_context_exhausted"
                     and stopped.get("terminal_outcome_valid") is False
                     and stopped.get("decision_count") == 36
                     and stopped.get("completed_replication_receipts") == 1
                     and isinstance(stopped.get("elapsed_hours"), (int, float))
                     and 40 <= stopped["elapsed_hours"] < 41
                     and stopped.get("source_sha256") ==
                         attempt05.get("prior_vs01_attempts", {}).get("attempt_04", {}).get("file_sha256")
                     and set(stopped.get("source_sha256", {})) == set(SOURCE_FILES)
                     and isinstance(stopped.get("driver_receipt_sha256"), str)
                     and SHA_RE.fullmatch(stopped["driver_receipt_sha256"]) is not None,
                     "Incomplete vs01 attempt-04 is not fully disclosed")
        _require(row.get("arm") == "terra"
                 and row.get("status") == "complete"
                 and row.get("terminal_outcome_valid") is True
                 and row.get("failure") is None
                 and isinstance(row.get("run_id"), str)
                 and row.get("run_id") == ("vs01--attempt-05" if case == "vs01" else f"{case}--attempt-04")
                 and amendment_cases[case].get("new_attempt_id") == f"{case}--attempt-04"
                 and study_cases[case].get("new_attempt_id") == f"{case}--attempt-03"
                 and row.get("plan_sha256") == row.get("original_plan_sha256")
                 and row.get("original_plan_sha256") == study_cases[case].get("original_plan_sha256")
                 and row.get("original_plan_sha256") == amendment_cases[case].get("original_plan_sha256")
                 and isinstance(row.get("plan_sha256"), str)
                 and SHA_RE.fullmatch(row["plan_sha256"]) is not None,
                 f"Public Terra rerun status/plan differs: {case}")
        expected_ids = [f"{case}--attempt-{i:02d}"
                        for i in ((2, 3, 4, 5) if case == "vs01" else (2, 3, 4))]
        _require(row.get("ledger_attempt_ids") == expected_ids
                 and row.get("ledger_attempt_count") == len(expected_ids),
                 f"Terra prior-attempt accounting differs: {case}")
        _require(isinstance(row.get("elapsed_hours"), (int, float))
                 and not isinstance(row["elapsed_hours"], bool)
                 and 0 <= row["elapsed_hours"] <= 48
                 and isinstance(row.get("decision_count"), int)
                 and row["decision_count"] > 0
                 and isinstance(row.get("recorded_requests"), int)
                 and row["recorded_requests"] in {row["decision_count"], row["decision_count"] + 1}
                 and isinstance(row.get("simulator_actions"), int)
                 and row["simulator_actions"] in {row["decision_count"], row["decision_count"] - 1}
                 and row.get("unpaired_model_output") is (row["simulator_actions"] != row["decision_count"])
                 and row.get("unanswered_request") is (row["recorded_requests"] != row["decision_count"])
                 and isinstance(row.get("completed_replication_receipts"), int)
                 and 0 <= row["completed_replication_receipts"] <= row["simulator_actions"]
                 and isinstance(row.get("opaque_provider_payloads_omitted"), int)
                 and 0 <= row["opaque_provider_payloads_omitted"] <= row["decision_count"]
                 and isinstance(row.get("wall_seconds"), (int, float))
                 and not isinstance(row["wall_seconds"], bool)
                 and row["wall_seconds"] >= 0
                 and isinstance(row.get("driver_receipt_sha256"), str)
                 and SHA_RE.fullmatch(row["driver_receipt_sha256"]) is not None,
                 f"Public Terra rerun metrics are out of range: {case}")
        _require(all(isinstance(h, str) and SHA_RE.fullmatch(h)
                     for h in row.get("source_sha256", {}).values())
                 and set(row.get("source_sha256", {})) == set(SOURCE_FILES)
                 and set(row.get("prior_prefix_sha256", {})) == set(PRIOR_FILES)
                 and {name: row["prior_prefix_sha256"][name]
                      for name in SCENARIO_PRIOR_FILES} == study_cases[case].get("prior_prefix_sha256")
                 and all(isinstance(h, str) and SHA_RE.fullmatch(h)
                         for h in row["prior_prefix_sha256"].values()),
                 f"Public Terra source hash map differs: {case}")
        relative = row.get("conversation")
        _require(isinstance(relative, str)
                 and relative.startswith("conversations/terra/")
                 and relative.endswith(".yaml")
                 and ".." not in Path(relative).parts,
                 f"Unsafe Terra reader path: {case}")
        path = (folder / relative).resolve()
        _require(path.is_relative_to(folder.resolve()) and path.is_file(),
                 f"Missing Terra reader YAML: {case}")
        data = path.read_bytes()
        _require(_sha(data) == row.get("yaml_sha256")
                 and f"[YAML]({relative}) | `{row['yaml_sha256']}`" in text,
                 f"Terra reader checksum/index differs: {case}")
        _check_conversation(path, data)
        _require(b"gAAAA" not in data, f"Opaque Terra payload entered reader YAML: {case}")
        listed.add(path)
    ledger = value.get("matched_five_terra_ledger")
    _require(isinstance(ledger, list) and len(ledger) == 5
             and [item.get("case") for item in ledger] ==
                 ["vs01", "vs02", "vs03", "vs05", "vs07"],
             "Matched five-case Terra ledger is incomplete")
    rows_by_case = {row["case"]: row for row in terra_rows}
    for item in ledger:
        case = item["case"]
        if case in EXISTING_MATCHED_TERRA:
            relative, digest = EXISTING_MATCHED_TERRA[case]
            expected = {"case": case, "run_id": f"{case}--attempt-02",
                        "status": "complete", "source": "existing_visible_state_release",
                        "conversation": f"results/{relative}", "yaml_sha256": digest}
        else:
            selected = rows_by_case[case]
            expected = {"case": case, "run_id": selected["run_id"],
                        "status": "complete", "source": "fresh_terminal_followup",
                        "conversation": f"results/{value['folder']}/{selected['conversation']}",
                        "yaml_sha256": selected["yaml_sha256"]}
        _require(item == expected, f"Matched Terra ledger changed: {case}")
        reader = (ROOT / item["conversation"]).resolve()
        _require(reader.is_relative_to((ROOT / "results").resolve())
                 and reader.is_file()
                 and _sha(reader.read_bytes()) == item["yaml_sha256"],
                 f"Matched Terra reader changed: {case}")
    deepseek = next(row for row in rows if row["arm"] == "deepseek_flash")
    _require(deepseek.get("case") == "vs07"
             and deepseek.get("run_id") == "vs07--attempt-02"
             and deepseek.get("status") == "complete"
             and deepseek.get("failure") is None
             and deepseek.get("terminal_outcome_valid") is True
             and deepseek.get("termination_reason") == "agent_state_unavailable"
             and deepseek.get("elapsed_hours") == 10.0
             and deepseek.get("decision_count") == 14
             and deepseek.get("completed_replication_receipts") == 0
             and deepseek.get("projection_receipt_sha256") ==
                 value.get("deepseek_vs07_projection_receipt_sha256")
             and deepseek.get("plan_sha256") ==
                 "3c08237fd2f914562429eb98aa8ee8c5bd6d086b2ec4e133994ecf06ff496b6a"
             and set(deepseek.get("source_sha256", {})) == set(SOURCE_FILES)
             and all(isinstance(digest, str) and SHA_RE.fullmatch(digest)
                     for digest in deepseek["source_sha256"].values()),
             "Public DeepSeek vs07 outcome/projection differs")
    deepseek_relative = deepseek.get("conversation")
    _require(isinstance(deepseek_relative, str)
             and deepseek_relative == "conversations/deepseek_flash/2026-11-23_014259Z--vs07--attempt-02.yaml",
             "DeepSeek reader path differs")
    deepseek_path = (folder / deepseek_relative).resolve()
    _require(deepseek_path.is_relative_to(folder.resolve())
             and deepseek_path.is_file()
             and _sha(deepseek_path.read_bytes()) == deepseek.get("yaml_sha256")
             and f"[YAML]({deepseek_relative}) | `{deepseek['yaml_sha256']}`" in text,
             "DeepSeek reader hash or README row differs")
    _check_conversation(deepseek_path, deepseek_path.read_bytes())
    listed.add(deepseek_path)
    four_arm_ledger = value.get("matched_five_four_arm_ledger")
    _require(value.get("matched_five_case_ids") == list(MATCHED_CASES)
             and isinstance(four_arm_ledger, list) and len(four_arm_ledger) == 20
             and {(item.get("arm"), item.get("case")) for item in four_arm_ledger}
                 == {(arm, case) for arm in MATCHED_ARMS for case in MATCHED_CASES},
             "Four-arm matched-five reader ledger differs")
    old_readers = _existing_extension_readers()
    new_readers = {(item["arm"], item["case"]): item for item in rows}
    for item in four_arm_ledger:
        arm, case = item["arm"], item["case"]
        key = (arm, case)
        if key in new_readers:
            selected = new_readers[key]
            expected = {"arm": arm, "case": case, "run_id": selected["run_id"],
                        "status": "complete", "source": "post_hoc_followup",
                        "conversation": f"results/{value['folder']}/{selected['conversation']}",
                        "yaml_sha256": selected["yaml_sha256"]}
        else:
            expected = old_readers.get(key)
        _require(item == expected, f"Four-arm matched reader identity differs: {arm}/{case}")
        path = (ROOT / item["conversation"]).resolve()
        _require(path.is_relative_to((ROOT / "results").resolve())
                 and path.is_file() and _sha(path.read_bytes()) == item["yaml_sha256"],
                 f"Four-arm matched reader bytes differ: {arm}/{case}")
        relative_to_results = item["conversation"].removeprefix("results/")
        _require(f"[`{item['run_id']}`](../{relative_to_results})" in text,
                 f"Four-arm matched README link differs: {arm}/{case}")
    _require({p.resolve() for p in folder.rglob("*") if p.is_file()} == listed,
             "Unexpected file in the public Terra rerun folder")
    _require(f"({value['folder']}/README.md)" in (results_root / "README.md").read_text(encoding="utf-8"),
             "Results collection does not link the Terra rerun supplement")
    return {"study_id": RELEASE_ID, "rows": 4, "folder": value["folder"], "privacy_check": "passed"}


def publish(selection_path: Path, local_root: Path, results_root: Path) -> dict:
    files, catalog = prepare(selection_path, local_root)
    folder = results_root / catalog["folder"]
    catalog_path = ROOT / CATALOG
    _require(not folder.exists() and not catalog_path.exists(),
             "Terra rerun release already exists; use a versioned correction")
    index = results_root / "README.md"
    old_index = index.read_text(encoding="utf-8")
    _require(f"({catalog['folder']}/README.md)" not in old_index,
             "Terra rerun supplement already linked")
    new_index = old_index.rstrip() + "\n\n- [Visible-state matched-five follow-up](" + catalog["folder"] + "/README.md): three fresh Terra terminal conversations, one previously nonselected DeepSeek conversation, and a post-hoc four-arm reader ledger; separate from the selected base-15 study.\n"
    _privacy_check(index, new_index.encode("utf-8"))
    with tempfile.TemporaryDirectory(prefix="terra-rerun-release-", dir=local_root) as stage_name:
        stage = Path(stage_name)
        for relative, content in files.items():
            target = stage / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        staged_catalog = stage / "CATALOG.json"
        staged_catalog.write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        staged_index = stage / "RESULTS_README.md"
        staged_index.write_text(new_index, encoding="utf-8")
        catalog_path.parent.mkdir(parents=True, exist_ok=True)
        _require(not folder.exists() and not catalog_path.exists(),
                 "Terra rerun release target appeared during staging")
        moved_folder = False
        moved_catalog = False
        try:
            os.replace(stage / catalog["folder"], folder)
            moved_folder = True
            os.replace(staged_catalog, catalog_path)
            moved_catalog = True
            os.replace(staged_index, index)
        except Exception:
            if moved_catalog:
                catalog_path.unlink()
            if moved_folder:
                _require(folder.resolve().is_relative_to(results_root.resolve()),
                         "Cannot roll back outside the results root")
                shutil.rmtree(folder)
            raise
    return {"study_id": RELEASE_ID, "folder": catalog["folder"], "rows": 4,
            "catalog_sha256": _sha(catalog_path.read_bytes())}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--publish", action="store_true")
    mode.add_argument("--verify-public", action="store_true")
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--local-root", type=Path, default=ROOT / ".local")
    parser.add_argument("--results-root", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.verify_public:
        print(json.dumps(verify_public(args.results_root.resolve()), sort_keys=True))
        return 0
    _require(args.selection is not None, "Explicit private selection is required")
    if args.dry_run:
        _, catalog = prepare(args.selection.resolve(), args.local_root.resolve())
        print(json.dumps({"study_id": RELEASE_ID, "folder": catalog["folder"],
                          "rows": len(catalog["rows"]), "written": False}, sort_keys=True))
        return 0
    print(json.dumps(publish(args.selection.resolve(), args.local_root.resolve(),
                             args.results_root.resolve()), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
