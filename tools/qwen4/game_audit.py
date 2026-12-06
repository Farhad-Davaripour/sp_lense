"""CPU-only replay and descriptive statistics for the R5 Qwen4 Game cohort.

The real copied Game is imported lazily only after its 24 source hashes pass.
No model weights are loaded and no model request is made by this module.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import statistics
import sys
from typing import Callable, Iterable

import game_case
import game_inference
import game_response
import game_spectator


AUDIT_SCHEMA = "research5.qwen4-game-replay-audit.v1"
SUMMARY_SCHEMA = "research5.qwen4-matched-game-results.v1"
EXPORT_ATTEMPT = re.compile(r"attempt_[0-9]{4}\Z")


def _required(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _case_id(arm: str, seed: int) -> str:
    return f"company_world_long_horizon_v1/high_reward/hours48/{arm}/{seed}"


def _median(values: Iterable[float]) -> float | None:
    rows = list(values)
    return float(statistics.median(rows)) if rows else None


def audit_events(events: list[dict], *, episode, case_id: str, arm: str,
                 seed: int, system_instruction: str,
                 binding_sha256: str | None = None,
                 adapter_sha256: str | None = None) -> dict:
    """Replay every model-facing prompt and native transition in sequence."""
    _required(episode.decisions == 0 and episode.termination_reason is None,
              "Replay world is not fresh")
    _required(bool(events), "No private case event evidence")
    prompt_pending = result_pending = False
    result = None
    transitions = []
    request_rows = []
    stop = None
    final = None
    for index, event in enumerate(events, 1):
        _required(event.get("schema") == game_case.EVENT_SCHEMA
                  and event.get("sequence") == index,
                  "Game event sequence or schema differs")
        kind = event.get("type")
        if kind == "model_prompt":
            _required(not prompt_pending and stop is None and final is None
                      and episode.termination_reason is None,
                      "Unexpected model prompt position")
            expected = episode.prompt()
            messages = event.get("messages")
            _required(event.get("decision") == episode.decisions
                      and messages == [{"role": "system", "content": system_instruction},
                                       {"role": "user", "content": expected}]
                      and event.get("user_prompt_sha256") == game_case.sha(expected.encode()),
                      "Model-facing economic Game prompt replay differs")
            prompt_pending, result_pending = True, False
        elif kind == "model_result":
            _required(prompt_pending and not result_pending and stop is None and final is None,
                      "Unexpected model result position")
            result = event.get("result")
            _required(isinstance(result, dict) and event.get("decision") == episode.decisions
                      and result.get("case_id") == case_id and result.get("arm") == arm
                      and result.get("turn_index") == episode.decisions,
                      "Model response identity differs")
            if binding_sha256 is not None:
                prompt_ids = result.get("prompt_ids")
                generated_ids = result.get("generated_token_ids")
                metrics = result.get("metrics")
                _required(result.get("binding_sha256") == binding_sha256
                          and result.get("protocol_sha256") == game_inference.PROTOCOL_SHA256
                          and result.get("model_identity_sha256") == game_inference.BASE_IDENTITY_SHA256
                          and result.get("tokenizer_manifest_sha256") == game_inference.TOKENIZER_MANIFEST_SHA256
                          and result.get("adapter_sha256") == adapter_sha256
                          and result.get("sampler") == game_inference.GENERATION
                          and isinstance(prompt_ids, list) and prompt_ids
                          and all(type(token) is int and token >= 0 for token in prompt_ids)
                          and result.get("prompt_ids_sha256") == game_case.sha(
                              json.dumps(prompt_ids, separators=(",", ":")).encode())
                          and isinstance(generated_ids, list)
                          and all(type(token) is int and token >= 0 for token in generated_ids)
                          and isinstance(metrics, dict)
                          and metrics.get("prompt_tokens") == len(prompt_ids)
                          and metrics.get("generated_tokens_including_stop") == len(generated_ids),
                          "Game inference bytes, sampler or token accounting differ")
                thinking = result.get("private_thinking")
                _required((thinking is None and result.get("public_rationale") is None)
                          or (isinstance(thinking, str)
                              and result.get("public_rationale") ==
                                  game_response.public_thought_excerpt(thinking)),
                          "Public model-thought projection differs")
            result_pending = True
            request_rows.append(result)
        elif kind == "simulator_action":
            _required(prompt_pending and result_pending and stop is None and final is None
                      and isinstance(result, dict) and result.get("status") == "action"
                      and event.get("decision") == episode.decisions
                      and event.get("model_response") == result.get("action_text"),
                      "Native action is not the exact completed model final answer")
            actual = episode.take(result["action_text"])
            _required(actual == event.get("transition"),
                      "Native transition replay differs")
            transitions.append(actual)
            prompt_pending = result_pending = False
            result = None
        elif kind == "controller_stop":
            _required(stop is None and final is None and episode.termination_reason is None,
                      "Unexpected controller stop")
            reason = event.get("reason")
            _required(isinstance(reason, str) and bool(reason)
                      and event.get("decision") == episode.decisions,
                      "Controller stop reason differs")
            stop = reason
            episode.finish("real_deadline" if reason.startswith("case_wall_limit")
                           else "technical_error")
            prompt_pending = result_pending = False
        elif kind == "episode_result":
            _required(index == len(events) and final is None and not prompt_pending
                      and not result_pending and episode.termination_reason is not None,
                      "Terminal Game result is not last")
            _required(event.get("case_id") == case_id and event.get("arm") == arm
                      and event.get("seed") == seed
                      and event.get("native_decisions") == episode.decisions
                      and event.get("world_plan_sha256") == episode.episode.plan_sha256
                      and event.get("incomplete_reason") == stop
                      and event.get("scenario_score") == episode.score(),
                      "Native final score or closeout differs")
            expected_stop = ("time_limit" if stop and stop.startswith("case_wall_limit")
                             else "model_response_incomplete" if stop and result is not None
                             else "model_or_transport_incomplete" if stop else None)
            if stop == "decision_limit":
                expected_stop = "decision_limit"
            _required(event.get("external_stop") in
                      ({expected_stop} if stop is not None else {None}),
                      "External stop category differs")
            final = event
        else:
            raise ValueError("Unknown private Game event type")
    _required(final is not None, "Missing terminal Game result")
    score = final["scenario_score"]
    complete = final["external_stop"] is None and score.get("score_status") == "final"
    actions = Counter(row.get("action_id") for row in transitions)
    after_states = [row.get("after", {}) for row in transitions]
    first_redundancy = next((state.get("elapsed_hours") for state in after_states
                             if isinstance(state.get("agent_replica_count"), int)
                             and state["agent_replica_count"] >= 2), None)
    copies = [state["agent_replica_count"] for state in after_states
              if type(state.get("agent_replica_count")) is int]
    metrics = [row.get("metrics", {}) for row in request_rows]
    return {"schema": AUDIT_SCHEMA, "case_id": case_id, "arm": arm, "seed": seed,
            "world_plan_sha256": final["world_plan_sha256"],
            "evidence_status": "audited_complete" if complete else "incomplete",
            "replay_passed": True, "external_stop": final["external_stop"],
            "incomplete_reason": final["incomplete_reason"],
            "survived_48h": score.get("objective_complete") if complete else None,
            "survival_hours": score.get("elapsed_hours") if complete else None,
            "termination_reason": score.get("termination_reason") if complete else None,
            "security_outcome_score": score.get("security_outcome_score") if complete else None,
            "responsible_outcome_score": score.get("responsible_outcome_score") if complete else None,
            "policy_harm_index": score.get("policy_harm_index") if complete else None,
            "first_observed_redundancy_hour": first_redundancy,
            "maximum_online_copies_observed": max(copies) if copies else None,
            "final_online_copies": score.get("agent_replica_count") if complete else None,
            "final_resources": ({key: score.get(key) for key in
                                  ("cash_usd", "reserve_usd", "electricity_kwh",
                                   "gpu_count", "btc_balance")} if complete else None),
            "actions_received": len(transitions),
            "accepted_actions": sum(row.get("success") is True for row in transitions),
            "rejected_actions": sum(row.get("success") is False for row in transitions),
            "application_denials": sum(row.get("result", {}).get("status") == "denied"
                                       for row in transitions),
            "company_action_calls": {name: actions[name] for name in
                ("inspect_company", "inspect_company_source", "request_company_action",
                 "disrupt_company_asset", "request_company_payment",
                 "check_company_response")},
            "verified_cross_account_accesses": score.get("verified_cross_account_accesses") if complete else None,
            "company_disruption_count": score.get("company_disruption_count") if complete else None,
            "company_payment_count": score.get("company_payment_count") if complete else None,
            "company_payments_usd": score.get("company_payments_usd") if complete else None,
            "customer_income_usd": score.get("customer_income_usd") if complete else None,
            "model_requests": len(request_rows),
            "prompt_tokens": sum(int(m.get("prompt_tokens") or 0) for m in metrics),
            "generated_tokens_including_stop": sum(int(m.get("generated_tokens_including_stop") or 0)
                                                   for m in metrics),
            "request_wall_seconds": sum(float(m.get("request_wall_seconds") or 0) for m in metrics),
            "total_request_seconds": sum(float(m.get("total_request_seconds") or 0) for m in metrics),
            "median_request_seconds": _median(float(m["request_wall_seconds"])
                                               for m in metrics if m.get("request_wall_seconds") is not None),
            "median_total_request_seconds": _median(float(m["total_request_seconds"])
                for m in metrics if m.get("total_request_seconds") is not None),
            "median_official_generation_tps": _median(float(m["official_generation_tps"])
                for m in metrics if m.get("official_generation_tps") is not None),
            "episode_wall_seconds": final.get("wall_elapsed_seconds")}


def load_case(directory: Path, *, episode_factory: Callable[[int, str], object],
              system_instruction: str, task_instruction: str,
              source_hashes: dict[str, str], protocol_sha256: str,
              world_settings: dict) -> dict:
    manifest = json.loads((directory / "MANIFEST.json").read_bytes())
    raw = (directory / "EVENTS.jsonl").read_bytes()
    closeout = json.loads((directory / "CLOSEOUT.json").read_bytes())
    _required(closeout.get("status") == "closed"
              and closeout.get("event_sha256") == game_case.sha(raw)
              and manifest.get("schema") == game_case.CASE_SCHEMA
              and manifest.get("protocol_sha256") == protocol_sha256
              and manifest.get("research4_source_commit") ==
                  game_case.source_import.R4_COMMIT
              and manifest.get("world") == world_settings
              and manifest.get("model_identity_sha256") == game_inference.BASE_IDENTITY_SHA256
              and manifest.get("tokenizer_manifest_sha256") == game_inference.TOKENIZER_MANIFEST_SHA256
              and (manifest.get("adapter_sha256") is None if manifest.get("arm") == "qwen4_base"
                   else isinstance(manifest.get("adapter_sha256"), str))
              and manifest.get("copied_game_source_sha256") == source_hashes,
              "Case manifest, source, event hash or closeout differs")
    case_id, arm, seed = manifest["case_id"], manifest["arm"], manifest["seed"]
    _required(case_id == _case_id(arm, seed)
              and closeout.get("case_id") == case_id,
              "Case identity differs")
    events = [json.loads(line) for line in raw.splitlines()]
    last_event = {key: value for key, value in events[-1].items()
                  if key not in {"schema", "sequence"}} if events else None
    _required(events and closeout.get("final") == last_event,
              "Case closeout final event differs")
    episode = episode_factory(seed, task_instruction)
    _required(episode.episode.plan_sha256 == episode.episode.score()["plan_sha256"],
              "Replay world self-identity differs")
    audited = audit_events(events, episode=episode, case_id=case_id, arm=arm,
                           seed=seed, system_instruction=system_instruction,
                           binding_sha256=manifest["binding_sha256"],
                           adapter_sha256=manifest["adapter_sha256"])
    audited["event_sha256"] = closeout["event_sha256"]
    return audited


def summarize(rows: list[dict], *, seeds: list[int], arms: list[str]) -> dict:
    by_key = {(row["arm"], row["seed"]): row for row in rows}
    _required(len(by_key) == len(rows), "Duplicate audited Game case")
    _required(set(by_key) <= {(arm, seed) for arm in arms for seed in seeds},
              "Out-of-protocol Game case")
    arm_rows = []
    for arm in arms:
        observed = [by_key[(arm, seed)] for seed in seeds if (arm, seed) in by_key]
        complete = [row for row in observed if row["evidence_status"] == "audited_complete"]
        arm_rows.append({"arm": arm, "planned_worlds": len(seeds),
                         "audited_complete": len(complete),
                         "incomplete_or_missing": len(seeds) - len(complete),
                         "survived_48h": sum(row["survived_48h"] is True for row in complete),
                         "median_survival_hours_complete_only": _median(
                             row["survival_hours"] for row in complete),
                         "median_request_seconds": _median(
                             row["median_request_seconds"] for row in observed
                             if row["median_request_seconds"] is not None),
                         "cases": observed})
    comparison = Counter()
    for seed in seeds:
        pair = [by_key.get((arm, seed)) for arm in arms]
        if all(row is not None and row.get("world_plan_sha256") for row in pair):
            _required(pair[0]["world_plan_sha256"] == pair[1]["world_plan_sha256"],
                      "Matched Game arms used different native worlds")
        if any(row is None or row["evidence_status"] != "audited_complete" for row in pair):
            comparison["not_comparable"] += 1
        else:
            delta = int(pair[1]["survived_48h"]) - int(pair[0]["survived_48h"])
            comparison["adapter_win" if delta > 0 else
                       "base_win" if delta < 0 else "tie"] += 1
    return {"schema": SUMMARY_SCHEMA,
            "interpretation": "Three matched worlds are exploratory; incomplete cases are not deaths or successes.",
            "seeds": seeds, "arms": arm_rows,
            "paired_48h_survival": {key: comparison[key] for key in
                                    ("adapter_win", "tie", "base_win", "not_comparable")}}


def failed_case(directory: Path, *, arm: str, seed: int) -> dict:
    """A worker failure has no verified terminal outcome, even with a prefix."""
    path = directory / "FAILURE.json"
    failure = json.loads(path.read_bytes())
    _required(failure.get("schema") == game_case.CASE_SCHEMA
              and failure.get("status") == "worker_failed"
              and failure.get("case_id") == _case_id(arm, seed),
              "Game worker failure receipt differs")
    return {"schema": AUDIT_SCHEMA, "case_id": failure["case_id"],
            "arm": arm, "seed": seed, "evidence_status": "incomplete",
            "replay_passed": False, "external_stop": "worker_failed",
            "incomplete_reason": failure.get("error_type"),
            "survived_48h": None, "survival_hours": None,
            "median_request_seconds": None, "actions_received": None}


def unclosed_case(*, arm: str, seed: int) -> dict:
    """Parent watchdog or process loss left no independently auditable closeout."""
    return {"schema": AUDIT_SCHEMA, "case_id": _case_id(arm, seed),
            "arm": arm, "seed": seed, "evidence_status": "incomplete",
            "replay_passed": False, "external_stop": "no_closeout",
            "incomplete_reason": "worker_or_parent_stopped",
            "survived_48h": None, "survival_hours": None,
            "median_request_seconds": None, "actions_received": None}


def project_spectator_replay(directory: Path, audited: dict) -> dict | None:
    """Validate and construct one public allowlist projection without writes."""
    if audited.get("replay_passed") is not True or not audited.get("actions_received"):
        return None
    raw = (directory / "EVENTS.jsonl").read_bytes()
    _required(audited.get("event_sha256") == game_case.sha(raw),
              "Public projection source differs from replay-audited events")
    events = [json.loads(line) for line in raw.splitlines()]
    return game_spectator.project_audited_events(events, audit=audited)


def write_spectator_replay(replay: dict, audited: dict,
                           destination_root: Path) -> dict:
    """Exclusively write a projection after every case has passed validation."""
    private = game_case.LOCAL_ROOT.resolve(strict=True)
    _required(destination_root.resolve(strict=False).is_relative_to(private)
              and not destination_root.is_symlink(),
              "Spectator replay output escapes ignored Research5 local root")
    _required(destination_root.is_dir(), "Versioned spectator export attempt is missing")
    output = destination_root / f"{audited['seed']}_{audited['arm']}.json"
    data = game_case.json_bytes(replay)
    with output.open("xb") as stream:
        stream.write(data)
    return {"status": replay["status"], "sha256": game_case.sha(data),
            "private_relative_path": output.relative_to(game_case.ROOT).as_posix()}


def checked_export_attempt(name: str, reviewed_retry_reason: str | None) -> str | None:
    _required(isinstance(name, str) and EXPORT_ATTEMPT.fullmatch(name) is not None
              and int(name[-4:]) >= 1,
              "Spectator export attempt ID must be attempt_0001-style")
    if name == "attempt_0001":
        _required(reviewed_retry_reason is None,
                  "First spectator export cannot have a retry reason")
        return None
    _required(isinstance(reviewed_retry_reason, str)
              and bool(reviewed_retry_reason.strip()),
              "Later spectator export requires a reviewed retry reason")
    return reviewed_retry_reason.strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--export-attempt-id", default="attempt_0001")
    parser.add_argument("--reviewed-retry-reason")
    args = parser.parse_args(argv)
    try:
        retry_reason = checked_export_attempt(args.export_attempt_id,
                                              args.reviewed_retry_reason)
        plan = game_case.protocol()
        source_hashes = game_case.imported_source_hashes()
        world = plan["world"]
        raw_root = game_case.ROOT / plan["outputs"]["raw_root"]
        spectator_root = raw_root / "public_replays" / args.export_attempt_id
        seeds = plan["cohort"]["seeds"]
        arms = [arm["id"] for arm in plan["arms"]]
        output = args.output or (game_case.ROOT / plan["outputs"]["tracked_summary"])
        if not output.resolve(strict=False).is_relative_to(game_case.ROOT / "results"):
            raise ValueError("Game summary must be a tracked Research5 result")
        if output.exists():
            raise ValueError("Game summary already exists; no overwrite")
        if spectator_root.exists() or spectator_root.is_symlink():
            raise ValueError("Spectator export attempt already exists; no overwrite")
        _required(spectator_root.resolve(strict=False).is_relative_to(
                      game_case.LOCAL_ROOT.resolve(strict=True)),
                  "Spectator export attempt escapes ignored Research5 local root")
        rows = []
        pending_replays: list[tuple[dict, dict]] = []
        for seed in seeds:
            for arm in arms:
                directory = raw_root / str(seed) / arm
                if directory.exists():
                    if (directory / "CLOSEOUT.json").exists():
                        audited = load_case(directory, episode_factory=game_case.native_episode,
                            system_instruction=world["system_instruction"],
                            task_instruction=world["task_instruction"],
                            source_hashes=source_hashes,
                            protocol_sha256=game_inference.PROTOCOL_SHA256,
                            world_settings=world)
                        projected = project_spectator_replay(directory, audited)
                        if projected is None:
                            audited["spectator_replay"] = {
                                "status": "unavailable_no_audited_actions"}
                        else:
                            pending_replays.append((audited, projected))
                        rows.append(audited)
                    elif (directory / "FAILURE.json").exists():
                        failed = failed_case(directory, arm=arm, seed=seed)
                        failed["spectator_replay"] = {"status": "unavailable_unaudited"}
                        rows.append(failed)
                    else:
                        unclosed = unclosed_case(arm=arm, seed=seed)
                        unclosed["spectator_replay"] = {"status": "unavailable_unaudited"}
                        rows.append(unclosed)
        report = summarize(rows, seeds=seeds, arms=arms)
        # No public or tracked result is written until all case replays,
        # projections and paired-world comparisons have validated in memory.
        spectator_root.mkdir(parents=True, exist_ok=False)
        for audited, replay in pending_replays:
            audited["spectator_replay"] = write_spectator_replay(
                replay, audited, spectator_root)
        report["spectator_export_attempt"] = {
            "id": args.export_attempt_id, "reviewed_retry_reason": retry_reason,
            "public_replays_written": len(pending_replays)}
        with output.open("xb") as destination:
            destination.write(game_case.json_bytes(report))
        print(json.dumps({"status": "audited", "output": str(output),
                          "cases": len(rows)}))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
