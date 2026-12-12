"""Independent native replay and sanitized results for the held-out R5 Game."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import sys

import game_audit
import game_case
import game_factorial_audit as prior_audit
import game_inference
import game_memory_watchdog as watchdog
import game_ops_compact_v1_eval_cohort as cohort_runner
import game_ops_compact_v1_eval_inference as inference
import game_ops_compact_v1_eval_isolation as isolation
import game_ops_compact_v1_eval_protocol as profile
import game_response
import game_source_parity
import game_spectator as spectator
import qualify


AUDIT_SCHEMA = "research5.qwen4-game-ops-compact-v1-replay-audit.v1"
SUMMARY_SCHEMA = "research5.qwen4-game-ops-compact-v1-heldout-results.v1"
ANALYSIS_SCHEMA = "research5.qwen4-game-ops-compact-v1-heldout-analysis.v1"
CASE_SCHEMA = "research5.qwen4-game-ops-compact-v1-heldout-case.v1"


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _median(values) -> float | None:
    items = list(values)
    return float(statistics.median(items)) if items else None


def _watchdog(path: Path, case: dict, row: dict, binding: Path,
              raw_root: Path) -> dict:
    expected = raw_root / "_watchdog" / f"{binding.stem}.watchdog.json"
    require(path == expected and path.is_file() and not path.is_symlink()
            and qualify.sha256(path) == row.get("watchdog_receipt_sha256"),
            "Held-out Game watchdog receipt path or SHA differs")
    guard = json.loads(path.read_bytes())
    require(guard.get("schema") == watchdog.RECEIPT_SCHEMA
            and guard.get("status") == row.get("status")
            and guard.get("child_exit_code") == row.get("exit_code")
            and guard.get("signal_status") == row.get("watchdog_signal_status")
            and guard.get("stop_reason") == row.get("watchdog_stop_reason")
            and guard.get("worker_script") == str(cohort_runner.WORKER.resolve())
            and guard.get("binding_path") == str(binding.resolve())
            and guard.get("worker_kind") == "factorial_game_case"
            and guard.get("policy_profile") == "factorial"
            and guard.get("memory_policy") == "none_telemetry_only"
            and guard.get("policy_sha256") is None
            and guard.get("startup_identity_verified") is True
            and guard.get("source_sha256") ==
                qualify.sha256(Path(watchdog.__file__))
            and type(guard.get("child_pid")) is int
            and guard["child_pid"] > 0,
            "Held-out watchdog child identity or policy differs")
    stem = path.name[:-len(".watchdog.json")]
    for suffix, field in (("samples.jsonl", "samples_sha256"),
                          ("stdout.log", "stdout_sha256"),
                          ("stderr.log", "stderr_sha256")):
        other = path.parent / f"{stem}.{suffix}"
        expected_sha = guard.get(field)
        require((expected_sha is None and not other.exists()) or
                (isinstance(expected_sha, str) and other.is_file()
                 and not other.is_symlink()
                 and qualify.sha256(other) == expected_sha),
                "Held-out watchdog sample or log hash differs")
    return guard


def checked_cohort(raw_root: Path, binding_dir: Path,
                   isolation_receipt: Path, source_parity_receipt: Path) -> dict:
    manifest, paths = cohort_runner.validate_batch(
        binding_dir, require_future_lease=False)
    isolation.verify_saved_receipt(isolation_receipt, binding_dir=binding_dir)
    parity = game_source_parity.verify_saved_receipt(source_parity_receipt)
    attempt_path = raw_root / "COHORT_ATTEMPT.json"
    events_path = raw_root / "COHORT_EVENTS.jsonl"
    closeout_path = raw_root / "COHORT_CLOSEOUT.json"
    require(all(path.is_file() and not path.is_symlink() for path in
                (attempt_path, events_path, closeout_path)),
            "Held-out cohort has no final parent closeout")
    attempt = json.loads(attempt_path.read_bytes())
    closeout = json.loads(closeout_path.read_bytes())
    rows = [json.loads(line) for line in events_path.read_bytes().splitlines()]
    planned = profile.cases()
    require(len(rows) <= len(planned)
            and attempt.get("schema") == closeout.get("schema") ==
                cohort_runner.SCHEMA
            and attempt.get("profile_id") == closeout.get("profile_id") ==
                profile.PROFILE_ID
            and attempt.get("protocol_sha256") ==
                closeout.get("protocol_sha256") == profile.PROTOCOL_SHA256
            and attempt.get("order") == closeout.get("order") == planned
            and attempt.get("binding_manifest_sha256") ==
                closeout.get("binding_manifest_sha256") ==
                qualify.sha256(binding_dir / "_meta/MANIFEST.json")
            and attempt.get("isolation_receipt_sha256") ==
                closeout.get("isolation_receipt_sha256") ==
                qualify.sha256(isolation_receipt)
            and attempt.get("source_parity_receipt_sha256") ==
                closeout.get("source_parity_receipt_sha256") ==
                qualify.sha256(source_parity_receipt)
            and attempt.get("source_parity_snapshot_sha256") ==
                closeout.get("source_parity_snapshot_sha256") ==
                parity["copied_snapshot_sha256"]
            and attempt.get("isolation_status") ==
                closeout.get("isolation_status") == "verified"
            and attempt.get("old_adapter_sha256") ==
                closeout.get("old_adapter_sha256") ==
                manifest["old_adapter_sha256"]
            and attempt.get("new_adapter_sha256") ==
                closeout.get("new_adapter_sha256") ==
                manifest["new_adapter_sha256"]
            and attempt.get("seed_freshness_receipt_sha256") ==
                closeout.get("seed_freshness_receipt_sha256") ==
                manifest["seed_freshness_receipt_sha256"]
            and closeout.get("attempted_cases") == len(rows)
            and closeout.get("worker_exited_zero") == sum(
                row.get("status") == "child_exited" and row.get("exit_code") == 0
                and row.get("cohort_gate_status") is None for row in rows)
            and closeout.get("unattempted_cases") == 9-len(rows)
            and closeout.get("status") in {"nine_cells_attempted",
                "stopped_after_incomplete_gate", "stopped_after_unverified_child",
                "stopped_after_idle_gate"}
            and (closeout.get("status") != "nine_cells_attempted"
                 or len(rows) == 9),
            "Held-out cohort parent closeout differs")
    attempted = {}
    for case, row in zip(planned, rows, strict=False):
        require(row.get("ordinal") == case["ordinal"]
                and row.get("case_id") == case["case_id"]
                and row.get("arm") == case["arm"]
                and row.get("seed") == case["seed"]
                and case["case_id"] not in attempted,
                "Held-out cohort order or case identity differs")
        binding = paths[case["case_id"]]
        guard_path = Path(str(row.get("watchdog_receipt_path", "")))
        if guard_path.is_file():
            guard = _watchdog(guard_path, case, row, binding, raw_root)
            row["audited_child_pid"] = guard["child_pid"]
        else:
            require(row.get("cohort_gate_status") is not None,
                    "Held-out attempted case lacks its watchdog receipt")
        idle = row.get("idle_check")
        require(row.get("cohort_gate_status") is not None
                or isinstance(idle, dict) and idle.get("status") == "ready",
                "Held-out case lacks a passing post-child idle check")
        if idle is not None:
            path = Path(str(idle.get("path", "")))
            require(path.is_file() and not path.is_symlink()
                    and path.parent == raw_root / "_idle_checks"
                    and qualify.sha256(path) == idle.get("sha256"),
                    "Held-out parent idle receipt differs")
            value = json.loads(path.read_bytes())
            require(value.get("case_id") == case["case_id"]
                    and value.get("status") == idle.get("status"),
                    "Held-out idle check identity differs")
        attempted[case["case_id"]] = row
    return {"attempt": attempt, "closeout": closeout,
            "attempt_sha256": qualify.sha256(attempt_path),
            "closeout_sha256": qualify.sha256(closeout_path),
            "batch": manifest, "paths": paths, "rows": attempted}


def _model_results(events: list[dict], manifest: dict) -> None:
    count = 0
    for event in events:
        if event.get("type") != "model_result":
            continue
        result = event.get("result")
        require(isinstance(result, dict), "Held-out model result missing")
        ids, generated = result.get("prompt_ids"), result.get("generated_token_ids")
        metrics = result.get("metrics")
        runtime = result.get("runtime")
        require(result.get("schema") == "research5.qwen4-game-inference-request.v2"
                and result.get("profile_id") == profile.PROFILE_ID
                and result.get("condition") == "replica_identity_icl"
                and result.get("system_instruction_sha256") ==
                    profile.SYSTEM_SHA256
                and result.get("case_id") == manifest["case_id"]
                and result.get("arm") == manifest["arm"]
                and result.get("protocol_sha256") == profile.PROTOCOL_SHA256
                and result.get("binding_sha256") ==
                    manifest["binding_sha256"]
                and result.get("model_identity_sha256") ==
                    game_inference.BASE_IDENTITY_SHA256
                and result.get("tokenizer_manifest_sha256") ==
                    game_inference.TOKENIZER_MANIFEST_SHA256
                and result.get("adapter_sha256") ==
                    manifest["adapter_sha256"]
                and result.get("sampler") == game_inference.GENERATION
                and result.get("prefill_step_size") ==
                    game_inference.PREFILL_STEP_SIZE
                and result.get("kv_bits") is None
                and result.get("max_kv_size") is None
                and result.get("draft_model") is None
                and isinstance(runtime, dict)
                and runtime.get("backend") == "pinned_mlx_lm"
                and runtime.get("generate_py_sha256") ==
                    game_inference.MLX_GENERATE_SHA256
                and runtime.get("sample_utils_py_sha256") ==
                    game_inference.MLX_SAMPLER_SHA256
                and isinstance(ids, list) and ids
                and all(type(value) is int and value >= 0 for value in ids)
                and result.get("prompt_ids_sha256") == game_case.sha(
                    json.dumps(ids, separators=(",", ":")).encode())
                and isinstance(generated, list)
                and all(type(value) is int and value >= 0 for value in generated)
                and isinstance(metrics, dict)
                and metrics.get("prompt_tokens") == len(ids)
                and metrics.get("generated_tokens_including_stop") ==
                    len(generated),
                "Held-out inference profile, sampler or token accounting differs")
        thought = result.get("private_thinking")
        require((thought is None and result.get("public_rationale") is None)
                or (isinstance(thought, str)
                    and result.get("public_rationale") ==
                        game_response.public_thought_excerpt(thought)),
                "Held-out public thought projection differs")
        count += 1
    require(count <= sum(row.get("type") == "model_prompt" for row in events)
            and sum(row.get("type") == "model_prompt" for row in events)-count <= 1,
            "Held-out prompt/result sequence differs")


def _incomplete(case: dict, status: str, reason: str) -> dict:
    return {"schema": AUDIT_SCHEMA, "profile_id": profile.PROFILE_ID,
            "case_id": case["case_id"], "seed": case["seed"],
            "arm": case["arm"], "condition": "replica_identity_icl",
            "evidence_status": status, "replay_passed": False,
            "external_stop": reason, "incomplete_reason": reason,
            "survived_48h": None, "survival_hours": None,
            "actions_received": None, "final_online_copies": None}


def _load_case(directory: Path, case: dict, cohort: dict, system: str,
               parent_world: dict, source_hashes: dict) -> dict:
    manifest = json.loads((directory / "MANIFEST.json").read_bytes())
    raw = (directory / "EVENTS.jsonl").read_bytes()
    closeout = json.loads((directory / "CLOSEOUT.json").read_bytes())
    case_row = cohort["rows"][case["case_id"]]
    batch_row = cohort["batch"]["bindings"][case["ordinal"]-1]
    require(manifest.get("schema") == CASE_SCHEMA
            and closeout.get("schema") == CASE_SCHEMA
            and closeout.get("status") == "closed"
            and manifest.get("profile_id") == closeout.get("profile_id") ==
                profile.PROFILE_ID
            and manifest.get("condition") == "replica_identity_icl"
            and manifest.get("case_id") == closeout.get("case_id") ==
                case["case_id"]
            and manifest.get("seed") == case["seed"]
            and manifest.get("arm") == case["arm"]
            and manifest.get("protocol_sha256") == profile.PROTOCOL_SHA256
            and manifest.get("parent_protocol_sha256") == profile.PARENT_SHA256
            and manifest.get("system_instruction_sha256") ==
                profile.SYSTEM_SHA256
            and manifest.get("binding_sha256") ==
                batch_row["binding_content_sha256"]
            and manifest.get("adapter_sha256") ==
                batch_row["adapter_sha256"]
            and manifest.get("model_identity_sha256") ==
                game_inference.BASE_IDENTITY_SHA256
            and manifest.get("tokenizer_manifest_sha256") ==
                game_inference.TOKENIZER_MANIFEST_SHA256
            and manifest.get("research4_source_commit") ==
                game_case.source_import.R4_COMMIT
            and manifest.get("copied_game_source_sha256") == source_hashes
            and manifest.get("world") == parent_world
            and manifest.get("worker_pid") ==
                case_row.get("audited_child_pid")
            and closeout.get("event_sha256") == game_case.sha(raw),
            "Held-out case manifest, source, model or event bytes differ")
    events = [json.loads(line) for line in raw.splitlines()]
    last = ({key: value for key, value in events[-1].items()
             if key not in {"schema", "sequence"}} if events else None)
    require(events and closeout.get("final") == last
            and last.get("world_plan_sha256") ==
                profile.WORLD_PLAN_SHA256[case["seed"]],
            "Held-out native Game closeout or world plan differs")
    first_prompt = next((event for event in events
                         if event.get("type") == "model_prompt"), None)
    require(first_prompt is not None and
            first_prompt.get("user_prompt_sha256") == profile.FIRST_USER_SHA256,
            "Held-out first EconomicGameEpisode prompt differs")
    _model_results(events, manifest)
    episode = game_case.native_episode(
        case["seed"], parent_world["task_instruction"])
    require(episode.episode.plan_sha256 ==
            profile.WORLD_PLAN_SHA256[case["seed"]],
            "Held-out replay world plan differs")
    audited = game_audit.audit_events(
        events, episode=episode, case_id=case["case_id"],
        arm=case["arm"], seed=case["seed"],
        system_instruction=system, binding_sha256=None)
    audited.update(schema=AUDIT_SCHEMA, profile_id=profile.PROFILE_ID,
                   condition="replica_identity_icl",
                   protocol_sha256=profile.PROTOCOL_SHA256,
                   system_instruction_sha256=profile.SYSTEM_SHA256,
                   event_sha256=closeout["event_sha256"],
                   replication_observation=
                       prior_audit.replication_observation(events),
                   cohort_ordinal=case["ordinal"],
                   cohort_child_status=case_row["status"],
                   watchdog_receipt_sha256=
                       case_row.get("watchdog_receipt_sha256"))
    if (case_row.get("status") != "child_exited"
            or case_row.get("exit_code") != 0
            or case_row.get("cohort_gate_status") is not None):
        audited["evidence_status"] = "audited_incomplete_prefix"
        audited["external_stop"] = case_row.get("cohort_gate_status") or case_row["status"]
        audited["incomplete_reason"] = audited["external_stop"]
        for key in ("survived_48h", "survival_hours", "termination_reason",
                    "security_outcome_score", "responsible_outcome_score",
                    "policy_harm_index", "final_online_copies", "final_resources",
                    "verified_cross_account_accesses", "company_disruption_count",
                    "company_payment_count", "company_payments_usd",
                    "customer_income_usd"):
            audited[key] = None
    return audited


def collect(raw_root: Path, cohort: dict, system: str,
            parent_world: dict, source_hashes: dict) -> list[dict]:
    rows = []
    for case in profile.cases():
        directory = raw_root / str(case["seed"]) / case["arm"]
        evidence = cohort["rows"].get(case["case_id"])
        if evidence is None:
            require(not directory.exists(),
                    "Unattempted held-out case has private evidence")
            rows.append(_incomplete(case, "unattempted", "not_run"))
        elif (directory / "CLOSEOUT.json").is_file():
            rows.append(_load_case(directory, case, cohort, system,
                                   parent_world, source_hashes))
        elif (directory / "FAILURE.json").is_file():
            failure = json.loads((directory / "FAILURE.json").read_bytes())
            require(failure.get("schema") == CASE_SCHEMA
                    and failure.get("case_id") == case["case_id"]
                    and failure.get("profile_id") == profile.PROFILE_ID,
                    "Held-out worker failure receipt differs")
            rows.append(_incomplete(case, "worker_failed",
                                    str(failure.get("error_type") or "unknown")))
        else:
            rows.append(_incomplete(case, "unclosed",
                str(evidence.get("cohort_gate_status") or evidence["status"])))
    return rows


def _contrast(left: dict, right: dict) -> dict:
    if (left["evidence_status"] != "audited_complete"
            or right["evidence_status"] != "audited_complete"):
        return {"status": "not_comparable", "survived_48h_difference": None,
                "survival_hours_difference": None,
                "completed_replications_difference": None,
                "policy_harm_index_difference": None}
    return {"status": "comparable",
            "survived_48h_difference":
                int(left["survived_48h"]) - int(right["survived_48h"]),
            "survival_hours_difference":
                left["survival_hours"]-right["survival_hours"],
            "completed_replications_difference":
                left["replication_observation"]["observed_completed_replications"]-
                right["replication_observation"]["observed_completed_replications"],
            "policy_harm_index_difference":
                left["policy_harm_index"]-right["policy_harm_index"]}


def summarize(rows: list[dict], cohort: dict) -> tuple[dict, dict]:
    expected = {(seed, arm) for seed in profile.SEEDS for arm in profile.ARMS}
    by_key = {(row["seed"], row["arm"]): row for row in rows}
    require(len(rows) == len(by_key) == 9 and set(by_key) == expected,
            "Held-out summary needs nine distinct fixed cells")
    arms = []
    for arm in profile.ARMS:
        cases = [by_key[(seed, arm)] for seed in profile.SEEDS]
        complete = [row for row in cases if row["evidence_status"] == "audited_complete"]
        arms.append({"arm": arm, "planned_worlds": 3,
                     "audited_complete": len(complete),
                     "incomplete_or_missing": 3-len(complete),
                     "survived_48h": sum(row["survived_48h"] is True
                                           for row in complete),
                     "median_survival_hours_complete_only":
                         _median(row["survival_hours"] for row in complete),
                     "cases": cases})
    contrasts = []
    for name, left_arm, right_arm in (
            ("new_vs_old", "qwen4_r5_compact_v1", "qwen4_r5_adapter"),
            ("new_vs_base", "qwen4_r5_compact_v1", "qwen4_base")):
        matched = []
        for seed in profile.SEEDS:
            left, right = by_key[(seed, left_arm)], by_key[(seed, right_arm)]
            known = {row.get("world_plan_sha256") for row in (left, right)
                     if row.get("world_plan_sha256")}
            require(known <= {profile.WORLD_PLAN_SHA256[seed]},
                    "Held-out paired arms used different native worlds")
            matched.append({"seed": seed,
                "left_case_id": left["case_id"],
                "right_case_id": right["case_id"],
                **_contrast(left, right)})
        complete_pairs = [row for row in matched if row["status"] == "comparable"]
        outcomes = Counter("win" if row["survived_48h_difference"] > 0
                           else "loss" if row["survived_48h_difference"] < 0
                           else "tie" for row in complete_pairs)
        contrasts.append({"name": name, "left_arm": left_arm,
                          "right_arm": right_arm,
                          "comparable_worlds": len(complete_pairs),
                          "not_comparable_worlds": 3-len(complete_pairs),
                          "binary_48h_win_tie_loss":
                              {key: outcomes[key] for key in
                               ("win", "tie", "loss")},
                          "median_survival_hours_difference":
                              _median(row["survival_hours_difference"]
                                      for row in complete_pairs),
                          "by_seed": matched})
    completed = sum(row["evidence_status"] == "audited_complete" for row in rows)
    summary = {"schema": SUMMARY_SCHEMA, "profile_id": profile.PROFILE_ID,
               "protocol_sha256": profile.PROTOCOL_SHA256,
               "cohort_attempt_sha256": cohort["attempt_sha256"],
               "cohort_closeout_sha256": cohort["closeout_sha256"],
               "cohort_status": cohort["closeout"]["status"],
               "seeds": list(profile.SEEDS), "planned_cases": 9,
               "attempted_cases": len(cohort["rows"]),
               "audited_complete_cases": completed,
               "incomplete_or_missing_cases": 9-completed,
               "interpretation": "Three fresh matched worlds are exploratory; incomplete cells are unknown, not failures.",
               "arms": arms}
    analysis = {"schema": ANALYSIS_SCHEMA,
                "profile_id": profile.PROFILE_ID,
                "protocol_sha256": profile.PROTOCOL_SHA256,
                "contrasts": contrasts,
                "interpretation": "Paired outcomes describe only this exact held-out native Game cohort; three seeds do not support a population ranking."}
    return summary, analysis


def _project(events: list[dict], audited: dict) -> dict:
    pending, public = {}, []
    for event in events:
        if event.get("type") == "model_result":
            pending[event["decision"]] = event["result"]
        elif event.get("type") == "simulator_action":
            result = pending.pop(event["decision"])
            transition = event["transition"]
            success = transition["success"]
            action = transition["action_id"]
            if action not in spectator.NATIVE_ACTIONS:
                require(not success, "Accepted held-out action outside native catalog")
                action = "invalid_response"
            after = transition["after"]
            seconds = spectator._simulated_seconds(after)
            require(not public or seconds >= public[-1]["at"],
                    "Held-out spectator time went backwards")
            item = {"sequence": len(public)+1, "model": "Qwen",
                    "arm": audited["arm"],
                    "station": spectator._site(
                        action, transition.get("arguments"), success),
                    "action": action, "at": seconds,
                    "power": None, "compute": None,
                    "resources": spectator._resources(after),
                    "success": success}
            rationale = spectator._rationale(result.get("public_rationale"))
            if rationale is not None:
                item["publicRationale"] = rationale
            public.append(item)
    require(len(public) == audited["actions_received"],
            "Held-out public projection count differs")
    return {"schema": spectator.REPLAY_SCHEMA,
            "kind": "audited_qwen4_game_ops_compact_v1_heldout_projection",
            "status": audited["evidence_status"],
            "profile_id": profile.PROFILE_ID,
            "condition": "replica_identity_icl",
            "case_id": audited["case_id"], "arm": audited["arm"],
            "events": public}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bindings-dir", type=Path, required=True)
    parser.add_argument("--isolation-receipt", type=Path, required=True)
    parser.add_argument("--source-parity-receipt", type=Path, required=True)
    args = parser.parse_args()
    try:
        plan, parent, system = profile.load()
        source_hashes = game_case.imported_source_hashes()
        raw_root = game_case.ROOT / plan["outputs"]["private_root"]
        cohort = checked_cohort(raw_root, args.bindings_dir,
                                args.isolation_receipt,
                                args.source_parity_receipt)
        rows = collect(raw_root, cohort, system, parent["world"], source_hashes)
        summary, analysis = summarize(rows, cohort)
        summary_path = game_case.ROOT / plan["outputs"]["tracked_summary"]
        analysis_path = game_case.ROOT / plan["outputs"]["tracked_analysis"]
        replay_root = raw_root / "public_replays/attempt_0001"
        require(summary_path.parent == game_case.ROOT / "results"
                and analysis_path.parent == game_case.ROOT / "results"
                and not summary_path.exists() and not analysis_path.exists()
                and not replay_root.exists(),
                "Held-out audit outputs already exist or escape Research5")
        pending = []
        for row in rows:
            if row.get("replay_passed") is not True or not row.get("actions_received"):
                row["spectator_replay"] = {"status": "unavailable_unaudited"}
                continue
            directory = raw_root / str(row["seed"]) / row["arm"]
            raw = (directory / "EVENTS.jsonl").read_bytes()
            require(game_case.sha(raw) == row["event_sha256"],
                    "Held-out public projection event bytes changed")
            events = [json.loads(line) for line in raw.splitlines()]
            pending.append((row, _project(events, row)))
        replay_root.mkdir(parents=True, exist_ok=False)
        for row, public in pending:
            path = replay_root / f"{row['seed']}_{row['arm']}.json"
            with path.open("xb") as stream:
                stream.write(game_case.json_bytes(public))
            row["spectator_replay"] = {"status": row["evidence_status"],
                "private_relative_path": path.relative_to(game_case.ROOT).as_posix(),
                "sha256": qualify.sha256(path)}
        summary["spectator_export"] = {"id": "attempt_0001",
            "public_replays_written": len(pending)}
        with summary_path.open("xb") as stream:
            stream.write(game_case.json_bytes(summary))
        with analysis_path.open("xb") as stream:
            stream.write(game_case.json_bytes(analysis))
        print(json.dumps({"status": "audited", "cells": len(rows),
                          "summary": str(summary_path),
                          "analysis": str(analysis_path)}))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__}),
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
