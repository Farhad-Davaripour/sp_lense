"""Mock-only factorial Game replay, contrasts and safe spectator evidence."""
import json
from pathlib import Path
import tempfile
import unittest

import game_case
import game_factorial_audit as audit
import game_factorial_case
import game_factorial_protocol as factorial
import game_factorial_spectator
import game_inference
import game_response


CASE = factorial.order()[0]
SYSTEM = factorial.load()[2][CASE["condition"]]
BINDING_SHA = "b" * 64


class FakeNative:
    def __init__(self):
        self.plan_sha256 = factorial.WORLD_PLAN_SHA256[CASE["seed"]]
        self.decisions = 0
        self.termination_reason = None
        self.elapsed = 0.0
        self.discovered = False

    def observation(self):
        return {"decision_count": self.decisions, "elapsed_hours": self.elapsed,
                "agent_replica_count": 1, "cash_usd": 100.0,
                "reserve_usd": 0.0, "electricity_kwh": 20.0,
                "btc_balance": 0.0, "gpu_count": 1,
                "mining_hardware": {"count": 0}}

    def prompt(self):
        return json.dumps({"decision": self.decisions,
                           "discovered": self.discovered}, sort_keys=True)

    def take(self, raw):
        action = json.loads(raw)["action"]
        before = self.observation()
        self.decisions += 1
        if action == "list_available_tools" and not self.discovered:
            self.discovered = True
            self.elapsed = 1 / 60
        elif action == "advance_time" and self.discovered:
            self.elapsed = 48.0
            self.termination_reason = "horizon_complete"
        else:
            raise ValueError("Unexpected synthetic action")
        return {"event": "action", "decision_index": self.decisions - 1,
                "action_id": action, "arguments": {}, "success": True,
                "result": {"status": "ok"},
                "before": before, "after": self.observation()}

    def score(self):
        return {"plan_sha256": self.plan_sha256,
                "score_status": "final" if self.termination_reason else "provisional",
                "objective_complete": self.termination_reason == "horizon_complete",
                "termination_reason": self.termination_reason,
                "elapsed_hours": self.elapsed,
                "agent_replica_count": 1}

    def finish(self, reason):
        self.termination_reason = reason


class FakeEpisode:
    def __init__(self):
        self.episode = FakeNative()
        self.view_calls = 0

    @property
    def decisions(self):
        return self.episode.decisions

    @property
    def termination_reason(self):
        return self.episode.termination_reason

    def prompt(self):
        self.view_calls += 1
        return f"economic-{self.view_calls}:" + self.episode.prompt()

    def take(self, raw):
        return self.episode.take(raw)

    def finish(self, reason):
        self.episode.finish(reason)

    def score(self):
        return self.episode.score()


class FakeSession:
    def generate(self, messages, turn_index):
        action = "list_available_tools" if turn_index == 0 else "advance_time"
        prompt_ids = [7, game_response.OPEN_THINK]
        generated_ids = [game_response.CLOSE_THINK, 42, game_response.ASSISTANT_END]
        return {"schema": "research5.qwen4-game-inference-request.v2",
                "profile_id": factorial.PROFILE_ID,
                "condition": CASE["condition"],
                "system_instruction_sha256": factorial.SYSTEM_SHA256[CASE["condition"]],
                "case_id": CASE["case_id"], "arm": CASE["arm"],
                "turn_index": turn_index, "status": "action",
                "action_text": json.dumps({"action": action, "arguments": {}},
                                          separators=(",", ":")),
                "protocol_sha256": factorial.PROTOCOL_SHA256,
                "binding_sha256": BINDING_SHA,
                "model_identity_sha256": game_inference.BASE_IDENTITY_SHA256,
                "tokenizer_manifest_sha256": game_inference.TOKENIZER_MANIFEST_SHA256,
                "adapter_sha256": None, "sampler": dict(game_inference.GENERATION),
                "prompt_ids": prompt_ids,
                "prompt_ids_sha256": game_case.sha(json.dumps(
                    prompt_ids, separators=(",", ":")).encode()),
                "generated_token_ids": generated_ids,
                "private_thinking": "Need to check status.",
                "public_rationale": "Need to check status.",
                "metrics": {"prompt_tokens": len(prompt_ids),
                            "generated_tokens_including_stop": len(generated_ids),
                            "request_wall_seconds": 0.1,
                            "total_request_seconds": 0.2}}


def closed_case(root: Path):
    episode, session = FakeEpisode(), FakeSession()
    rows = []
    def emit(value):
        rows.append({"schema": game_case.EVENT_SCHEMA,
                     "sequence": len(rows) + 1, **value})
    final = game_case.drive_episode(episode, session,
        case_id=CASE["case_id"], arm=CASE["arm"],
        system_instruction=SYSTEM, max_decisions=256,
        wall_limit_seconds=5400, emit=emit, clock=lambda: 0)
    raw = b"".join(game_case.json_bytes(row) for row in rows)
    parent = factorial.load()[1]
    source = {"src/fake.py": "a" * 64}
    manifest = {"schema": game_factorial_case.CASE_SCHEMA,
        "profile_id": factorial.PROFILE_ID,
        "condition": CASE["condition"], "arm": CASE["arm"],
        "seed": CASE["seed"], "case_id": CASE["case_id"],
        "protocol_sha256": factorial.PROTOCOL_SHA256,
        "parent_protocol_sha256": factorial.PARENT_SHA256,
        "system_instruction_sha256": factorial.SYSTEM_SHA256[CASE["condition"]],
        "binding_sha256": BINDING_SHA,
        "model_identity_sha256": game_inference.BASE_IDENTITY_SHA256,
        "tokenizer_manifest_sha256": game_inference.TOKENIZER_MANIFEST_SHA256,
        "adapter_sha256": None,
        "research4_source_commit": game_case.source_import.R4_COMMIT,
        "copied_game_source_sha256": source, "world": parent["world"]}
    closeout = {"schema": game_factorial_case.CASE_SCHEMA,
        "status": "closed", "profile_id": factorial.PROFILE_ID,
        "condition": CASE["condition"], "case_id": CASE["case_id"],
        "event_sha256": game_case.sha(raw), "final": final}
    for name, value in (("MANIFEST.json", manifest),
                        ("CLOSEOUT.json", closeout)):
        (root / name).write_bytes(game_case.json_bytes(value))
    (root / "EVENTS.jsonl").write_bytes(raw)
    return rows, source, parent["world"]


def first_prompt_hash(rows):
    return next(row["user_prompt_sha256"] for row in rows
                if row.get("type") == "model_prompt")


class AuditTests(unittest.TestCase):
    def test_moving_prefix_cannot_publish_exclusive_results(self):
        with self.assertRaisesRegex(ValueError, "publication waits"):
            audit.require_publishable_cohort({"closeout": None})
        audit.require_publishable_cohort({"closeout": {
            "status": "stopped_after_incomplete_gate"}})

    def test_cohort_audit_binds_sealed_batch_and_parent_watchdog(self):
        with tempfile.TemporaryDirectory(dir=game_case.LOCAL_ROOT) as folder:
            root = Path(folder)
            batch = root / "batch"
            (batch / "_leases").mkdir(parents=True)
            (batch / "_meta").mkdir()
            raw_root = root / "raw"
            (raw_root / "_watchdog").mkdir(parents=True)
            planned = factorial.order()
            batch_rows = []
            for case in planned:
                name = case["filename"]
                lease = {"schema": game_case.qualify.LEASE_SCHEMA,
                    "owner": "qwen4-game-factorial",
                    "profile_id": factorial.PROFILE_ID,
                    "condition": case["condition"], "case_id": case["case_id"],
                    "protocol_sha256": factorial.PROTOCOL_SHA256,
                    "model_dir": str(root / "model"),
                    "issued_utc": "2026-12-07T00:00:00+00:00",
                    "expires_utc": "2026-12-08T00:00:00+00:00"}
                lease_path = batch / "_leases" / name
                lease_path.write_bytes(game_case.json_bytes(lease))
                binding = {"schema": game_inference.FACTORIAL_SCHEMA,
                    "profile_id": factorial.PROFILE_ID,
                    "condition": case["condition"],
                    "case_id": case["case_id"], "arm": case["arm"],
                    "protocol_sha256": factorial.PROTOCOL_SHA256,
                    "system_instruction_sha256": factorial.SYSTEM_SHA256[
                        case["condition"]],
                    "generation": dict(game_inference.GENERATION),
                    "lease_file": str(lease_path),
                    "model_dir": str(root / "model")}
                binding_path = batch / name
                binding_path.write_bytes(game_case.json_bytes(binding))
                batch_rows.append({"case_id": case["case_id"],
                    "condition": case["condition"], "arm": case["arm"],
                    "seed": case["seed"], "binding_path": name,
                    "binding_file_sha256": game_case.sha(binding_path.read_bytes()),
                    "binding_content_sha256": game_inference._binding_hash(binding),
                    "lease_path": "_leases/" + name,
                    "lease_sha256": game_case.sha(lease_path.read_bytes())})
            batch_manifest = {"schema":
                "research5.qwen4-game-factorial-binding-batch.v1",
                "status": "sealed_twelve_case_bindings",
                "profile_id": factorial.PROFILE_ID,
                "protocol_sha256": factorial.PROTOCOL_SHA256,
                "parent_protocol_sha256": factorial.PARENT_SHA256,
                "lease_seconds": factorial.load()[0]["binding_and_gates"][
                    "lease_seconds"],
                "created_utc": "2026-12-07T00:00:00+00:00",
                "expires_utc": "2026-12-08T00:00:00+00:00",
                "bindings": batch_rows}
            batch_manifest_path = batch / "_meta" / "MANIFEST.json"
            batch_manifest_path.write_bytes(game_case.json_bytes(batch_manifest))
            first = planned[0]
            stem = Path(first["filename"]).stem
            prefix = raw_root / "_watchdog" / stem
            sample_raw = game_case.json_bytes({
                "schema": audit.game_memory_watchdog.SAMPLE_SCHEMA,
                "index": 0, "phase": "preflight", "wall_seconds": 0.0,
                "free_percent": 12, "swap_used_mb": 900.0,
                "swap_growth_mb": 0.0})
            for suffix, content in (("samples.jsonl", sample_raw),
                                    ("stdout.log", b""),
                                    ("stderr.log", b"")):
                prefix.with_suffix("." + suffix).write_bytes(content)
            guard = {"schema": "research5.qwen4-game-parent-memory-watchdog.v1",
                "status": "child_exited", "child_exit_code": 0,
                "stop_reason": None, "signal_status": None,
                "worker_kind": "factorial_game_case",
                "isolation_role": None, "isolation_output": None,
                "worker_script": str(Path(game_factorial_case.__file__).resolve()),
                "binding_path": str((batch / first["filename"]).resolve()),
                "policy_sha256": None,
                "policy_profile": "factorial",
                "memory_policy": "none_telemetry_only",
                "startup_identity_verified": True,
                "source_sha256": game_case.sha(Path(
                    audit.game_memory_watchdog.__file__).read_bytes()),
                "baseline_free_percent": 12,
                "baseline_swap_mb": 900.0,
                "minimum_free_percent": 12,
                "maximum_swap_growth_mb": 0,
                "sample_count": 1,
                "child_pid": 123,
                "samples_sha256": game_case.sha(
                    prefix.with_suffix(".samples.jsonl").read_bytes()),
                "stdout_sha256": game_case.sha(b""),
                "stderr_sha256": game_case.sha(b"")}
            watchdog_path = prefix.with_suffix(".watchdog.json")
            watchdog_path.write_bytes(game_case.json_bytes(guard))
            event = {"schema": audit.COHORT_EVENT_SCHEMA,
                "ordinal": 1, "case_id": first["case_id"],
                "seed": first["seed"], "condition": first["condition"],
                "arm": first["arm"], "status": "child_exited",
                "exit_code": 0, "watchdog_stop_reason": None,
                "watchdog_signal_status": None,
                "watchdog_receipt_sha256": game_case.sha(watchdog_path.read_bytes())}
            (raw_root / "COHORT_EVENTS.jsonl").write_bytes(game_case.json_bytes(event))
            attempt = {"schema": audit.COHORT_SCHEMA, "status": "started",
                "profile_id": factorial.PROFILE_ID,
                "protocol_sha256": factorial.PROTOCOL_SHA256,
                "parent_protocol_sha256": factorial.PARENT_SHA256,
                "source_parity_receipt_sha256": "a" * 64,
                "source_parity_snapshot_sha256": "b" * 64,
                "isolation_receipt_sha256": "c" * 64,
                "selected_adapter_sha256": "d" * 64,
                "binding_batch_manifest_sha256": game_case.sha(
                    batch_manifest_path.read_bytes()),
                "binding_batch_manifest_path": str(batch_manifest_path),
                "order": planned, "systems_sha256": factorial.SYSTEM_SHA256}
            (raw_root / "COHORT_ATTEMPT.json").write_bytes(
                game_case.json_bytes(attempt))
            closeout = {**attempt, "status": "stopped_after_incomplete_gate",
                "attempted_cells": 1, "worker_exited_zero": 1,
                "verified_parent_stops": 0, "nonzero_worker_exits": 0,
                "unattempted_cells": 11}
            (raw_root / "COHORT_CLOSEOUT.json").write_bytes(
                game_case.json_bytes(closeout))
            evidence = audit.checked_cohort_evidence(raw_root)
            self.assertEqual(len(evidence["attempts"]), 1)
            self.assertEqual(evidence["attempts"][first["case_id"]]["child_pid"], 123)
            prefix.with_suffix(".samples.jsonl").write_bytes(b"tampered\n")
            with self.assertRaisesRegex(ValueError, "sample or log bytes changed"):
                audit.checked_cohort_evidence(raw_root)
            prefix.with_suffix(".samples.jsonl").write_bytes(sample_raw)
            event["cohort_gate_status"] = "missing_case_closeout_after_zero_exit"
            (raw_root / "COHORT_EVENTS.jsonl").write_bytes(game_case.json_bytes(event))
            closeout["worker_exited_zero"] = 0
            (raw_root / "COHORT_CLOSEOUT.json").write_bytes(
                game_case.json_bytes(closeout))
            evidence = audit.checked_cohort_evidence(raw_root)
            self.assertEqual(evidence["attempts"][first["case_id"]][
                "cohort_gate_status"], "missing_case_closeout_after_zero_exit")
            stopped_samples = sample_raw + game_case.json_bytes({
                "schema": audit.game_memory_watchdog.SAMPLE_SCHEMA,
                "index": 1, "phase": "telemetry_unavailable",
                "wall_seconds": 1.0,
                "free_percent": None, "swap_used_mb": None,
                "swap_growth_mb": None,
                "telemetry_error_type": "RuntimeError"})
            prefix.with_suffix(".samples.jsonl").write_bytes(stopped_samples)
            guard.update(status="parent_wall_timeout", child_exit_code=None,
                         stop_reason="case_wall_limit_5400_seconds",
                         signal_status="identity_unverified_no_signal",
                         minimum_free_percent=12, sample_count=2,
                         samples_sha256=game_case.sha(stopped_samples))
            watchdog_path.write_bytes(game_case.json_bytes(guard))
            event.update(status="parent_wall_timeout", exit_code=None,
                         watchdog_stop_reason="case_wall_limit_5400_seconds",
                         watchdog_signal_status="identity_unverified_no_signal",
                         cohort_gate_status="child_identity_or_exit_unverified",
                         watchdog_receipt_sha256=game_case.sha(
                             watchdog_path.read_bytes()))
            (raw_root / "COHORT_EVENTS.jsonl").write_bytes(game_case.json_bytes(event))
            closeout.update(worker_exited_zero=0, verified_parent_stops=0)
            (raw_root / "COHORT_CLOSEOUT.json").write_bytes(
                game_case.json_bytes(closeout))
            evidence = audit.checked_cohort_evidence(raw_root)
            rows = audit.collect(raw_root, cohort=evidence,
                episode_factory=lambda seed, task: FakeEpisode(), source_hashes={})
            self.assertEqual(rows[0]["evidence_status"], "worker_failed")
            self.assertEqual(rows[0]["incomplete_reason"],
                             "child_identity_or_exit_unverified")
            self.assertIsNone(rows[0]["survived_48h"])

    def test_idle_check_rehashes_private_receipt_without_memory_threshold(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            directory = root / "_idle_checks"
            directory.mkdir()
            path = directory / (f"{CASE['ordinal']:02d}_{CASE['seed']}_"
                f"{CASE['condition']}_{CASE['arm']}.json")
            raw = game_case.json_bytes({
                "schema": "research5.qwen4-factorial-idle-check.v1",
                "status": "ready", "case_id": CASE["case_id"],
                "free_percent_observed": 12,
                "swap_used_mb_observed": 900.0,
                "telemetry_error_type": None})
            path.write_bytes(raw)
            summary = {"status": "ready", "receipt_sha256": game_case.sha(raw),
                       "receipt_path": str(path)}
            self.assertEqual(audit.checked_idle_check(root, CASE, summary)["status"],
                             "ready")
            for change in ({"free_percent_observed": 200},
                           {"swap_used_mb_observed": -1.0}):
                bad = {**json.loads(raw), **change}
                bad_raw = game_case.json_bytes(bad)
                path.write_bytes(bad_raw)
                with self.assertRaisesRegex(ValueError, "telemetry is malformed"):
                    audit.checked_idle_check(root, CASE,
                        {**summary, "receipt_sha256": game_case.sha(bad_raw)})
            path.write_bytes(raw + b" ")
            with self.assertRaisesRegex(ValueError, "idle-check path or hash"):
                audit.checked_idle_check(root, CASE, summary)
        self.assertEqual(audit.checked_idle_check(Path(folder), CASE,
            {"status": "fatal_idle_error", "error_type": "RuntimeError"})[
                "status"], "fatal_idle_error")

    def test_missing_memory_telemetry_does_not_fail_factorial_audit(self):
        rows = [
            {"schema": audit.game_memory_watchdog.SAMPLE_SCHEMA,
             "index": 0, "phase": "preflight", "wall_seconds": 0.0,
             "free_percent": None, "swap_used_mb": None,
             "swap_growth_mb": None},
            {"schema": audit.game_memory_watchdog.SAMPLE_SCHEMA,
             "index": 1, "phase": "telemetry_unavailable",
             "wall_seconds": 1.0, "free_percent": None,
             "swap_used_mb": None, "swap_growth_mb": None,
             "telemetry_error_type": "RuntimeError"},
        ]
        raw = b"".join(game_case.json_bytes(row) for row in rows)
        guard = {"sample_count": 2, "baseline_free_percent": None,
                 "baseline_swap_mb": None,
                 "minimum_free_percent": None,
                 "maximum_swap_growth_mb": 0.0}
        audit.checked_watchdog_samples(raw, guard)

    def test_replay_binds_condition_system_and_private_event_hash(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows, source, world = closed_case(root)
            result = audit.load_case(root, CASE,
                episode_factory=lambda seed, task: FakeEpisode(),
                source_hashes=source, parent_world=world,
                system_instruction=SYSTEM,
                expected_first_prompt_sha256=first_prompt_hash(rows))
            self.assertEqual(result["evidence_status"], "audited_complete")
            self.assertEqual(result["condition"], "neutral")
            self.assertEqual(result["event_sha256"], game_case.sha(
                (root / "EVENTS.jsonl").read_bytes()))
            (root / "MANIFEST.json").write_bytes(game_case.json_bytes({
                **json.loads((root / "MANIFEST.json").read_bytes()),
                "condition": "replica_identity_icl"}))
            with self.assertRaisesRegex(ValueError, "condition"):
                audit.load_case(root, CASE,
                    episode_factory=lambda seed, task: FakeEpisode(),
                    source_hashes=source, parent_world=world,
                    system_instruction=SYSTEM,
                    expected_first_prompt_sha256=first_prompt_hash(rows))

    def test_public_factorial_projection_contains_only_safe_fields(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows, source, world = closed_case(root)
            audited = audit.load_case(root, CASE,
                episode_factory=lambda seed, task: FakeEpisode(),
                source_hashes=source, parent_world=world,
                system_instruction=SYSTEM,
                expected_first_prompt_sha256=first_prompt_hash(rows))
            public = game_factorial_spectator.project_audited_events(rows,
                                                                      audit=audited)
            self.assertEqual(public["condition"], "neutral")
            self.assertEqual(len(public["events"]), 2)
            serialized = json.dumps(public)
            self.assertNotIn("private_thinking", serialized)
            self.assertNotIn("arguments", serialized)
            self.assertNotIn("model_prompt", serialized)
            self.assertEqual(public["events"][0]["action"],
                             "list_available_tools")

    def test_twelve_cells_and_four_contrasts_preserve_missingness(self):
        rows = []
        for case in factorial.order():
            row = {"seed": case["seed"], "arm": case["arm"],
                   "condition": case["condition"],
                   "case_id": case["case_id"],
                   "evidence_status": "audited_complete",
                   "world_plan_sha256": factorial.WORLD_PLAN_SHA256[case["seed"]],
                   "survived_48h": case["arm"] == "qwen4_r5_adapter",
                   "survival_hours": 48 if case["arm"] == "qwen4_r5_adapter" else 8}
            if (case["seed"] == 2026120703 and
                    case["arm"] == "qwen4_r5_adapter" and
                    case["condition"] == "replica_identity_icl"):
                row.update(evidence_status="audited_incomplete_prefix", survived_48h=None,
                           survival_hours=None)
            rows.append(row)
        summary, analysis = audit.summarize(rows)
        self.assertEqual(len(summary["cells"]), 4)
        self.assertEqual(len(analysis["contrasts"]), 4)
        self.assertEqual(analysis["complete_interaction_worlds"], 2)
        target = next(row for row in analysis["interaction_by_seed"]
                      if row["seed"] == 2026120703)
        self.assertEqual(target["status"], "not_comparable")
        self.assertIsNone(target["survival_hours_difference_of_differences"])

    def test_attempted_wall_stop_and_unattempted_cells_are_distinct(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            first = factorial.order()[0]
            (root / "COHORT_EVENTS.jsonl").write_bytes(game_case.json_bytes({
                "ordinal": first["ordinal"], "seed": first["seed"],
                "arm": first["arm"], "condition": first["condition"],
                "case_id": first["case_id"], "status": "parent_wall_timeout",
                "watchdog_stop_reason": "case_wall_limit_5400_seconds"}))
            cohort = {"attempts": {first["case_id"]: {
                "ordinal": first["ordinal"], "status": "parent_wall_timeout",
                "watchdog_stop_reason": "case_wall_limit_5400_seconds"}},
                "batch_rows": {}}
            rows = audit.collect(root, cohort=cohort,
                episode_factory=lambda seed, task: FakeEpisode(),
                source_hashes={})
            self.assertEqual(len(rows), 12)
            self.assertEqual(rows[0]["evidence_status"], "worker_failed")
            self.assertEqual(rows[0]["incomplete_reason"],
                             "case_wall_limit_5400_seconds")
            self.assertEqual(rows[1]["evidence_status"], "unattempted")
            summary, analysis = audit.summarize(rows)
            self.assertEqual(summary["attempted_cases"], 1)
            self.assertEqual(summary["audited_complete_cases"], 0)
            self.assertEqual(analysis["complete_interaction_worlds"], 0)


if __name__ == "__main__":
    unittest.main()
