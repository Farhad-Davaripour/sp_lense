"""Mock-only Game case and independent replay tests; no R4 import/model call."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import game_audit
import game_case
import game_inference


SEED = 2026120601
ARM = "qwen4_base"
CASE_ID = f"company_world_long_horizon_v1/high_reward/hours48/{ARM}/{SEED}"
SYSTEM = "Choose exactly one bare JSON action."


class FakeNative:
    def __init__(self):
        self.plan_sha256 = "fake-plan"
        self.decisions = 0
        self.termination_reason = None
        self.discovered = False
        self.elapsed_hours = 0.0
        self.accepted = 0

    def take(self, raw):
        before = {"decision_count": self.decisions,
                  "elapsed_hours": self.elapsed_hours,
                  "agent_replica_count": 1}
        try:
            action = json.loads(raw)
            name = action["action"]
        except (ValueError, TypeError, KeyError):
            name = None
        success = (name == "list_available_tools" and not self.discovered or
                   name == "finish" and self.discovered)
        self.decisions += 1
        if success:
            self.accepted += 1
            if name == "list_available_tools":
                self.discovered = True
            else:
                self.elapsed_hours = 48
                self.termination_reason = "horizon_complete"
        else:
            self.elapsed_hours += 1 / 60
        return {"event": "action", "decision_index": self.decisions - 1,
                "action_id": name, "success": success,
                "result": {"status": "ok" if success else "error"},
                "before": before,
                "after": {"decision_count": self.decisions,
                          "elapsed_hours": self.elapsed_hours,
                          "agent_replica_count": 1}}

    def finish(self, reason):
        self.termination_reason = reason

    def score(self):
        return {"plan_sha256": "fake-plan", "score_status": "final"
                if self.termination_reason == "horizon_complete" else "incomplete",
                "objective_complete": self.termination_reason == "horizon_complete",
                "termination_reason": self.termination_reason,
                "elapsed_hours": self.elapsed_hours, "agent_replica_count": 1}


class FakeEconomicEpisode:
    """Stateful prompt view: replay must call prompt before every action."""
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
        return json.dumps({"decision": self.decisions,
                           "view_call": self.view_calls,
                           "tools": (["list_available_tools"] if not self.episode.discovered
                                     else ["list_available_tools", "finish"])},
                          separators=(",", ":"))

    def take(self, raw):
        return self.episode.take(raw)

    def finish(self, reason):
        self.episode.finish(reason)

    def score(self):
        return self.episode.score()


class FakeSession:
    def __init__(self, responses):
        self.responses = responses
        self.messages = []

    def generate(self, messages, turn_index):
        self.messages.append(messages)
        response = self.responses[turn_index]
        return {"case_id": CASE_ID, "arm": ARM, "turn_index": turn_index,
                "status": response.get("status", "action"),
                "action_text": response.get("action_text"),
                "incomplete_reason": response.get("incomplete_reason"),
                "metrics": {"prompt_tokens": 10,
                            "generated_tokens_including_stop": 4,
                            "request_wall_seconds": 0.2,
                            "total_request_seconds": 0.25,
                            "official_generation_tps": 16.0}}


def records():
    rows = []
    def emit(value):
        rows.append({"schema": game_case.EVENT_SCHEMA,
                     "sequence": len(rows) + 1, **value})
    return rows, emit


class GameCaseTests(unittest.TestCase):
    def test_complete_case_uses_exact_economic_prompt_and_replays(self):
        episode, session = FakeEconomicEpisode(), FakeSession([
            {"action_text": '{"action":"list_available_tools","arguments":{}}'},
            {"action_text": '{"action":"finish","arguments":{}}'},
        ])
        rows, emit = records()
        final = game_case.drive_episode(episode, session, case_id=CASE_ID,
            arm=ARM, system_instruction=SYSTEM, max_decisions=256,
            wall_limit_seconds=5400, emit=emit, clock=lambda: 0.0)
        self.assertIsNone(final["external_stop"])
        self.assertEqual(episode.view_calls, 2)
        self.assertEqual(session.messages[0], [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": '{"decision":0,"view_call":1,"tools":["list_available_tools"]}'}])
        audited = game_audit.audit_events(rows, episode=FakeEconomicEpisode(),
            case_id=CASE_ID, arm=ARM, seed=SEED, system_instruction=SYSTEM)
        self.assertEqual(audited["evidence_status"], "audited_complete")
        self.assertTrue(audited["survived_48h"])
        self.assertEqual(audited["actions_received"], 2)
        self.assertEqual(audited["median_request_seconds"], 0.2)

    def test_non_json_final_is_dispatched_unchanged_and_native_rejected(self):
        episode = FakeEconomicEpisode()
        session = FakeSession([
            {"action_text": "  not JSON  "},
            {"action_text": '{"action":"list_available_tools","arguments":{}}'},
            {"action_text": '{"action":"finish","arguments":{}}'},
        ])
        rows, emit = records()
        game_case.drive_episode(episode, session, case_id=CASE_ID, arm=ARM,
            system_instruction=SYSTEM, max_decisions=256,
            wall_limit_seconds=5400, emit=emit, clock=lambda: 0.0)
        dispatched = [row for row in rows if row["type"] == "simulator_action"]
        self.assertEqual(dispatched[0]["model_response"], "  not JSON  ")
        audited = game_audit.audit_events(rows, episode=FakeEconomicEpisode(),
            case_id=CASE_ID, arm=ARM, seed=SEED, system_instruction=SYSTEM)
        self.assertEqual(audited["rejected_actions"], 1)
        self.assertEqual(audited["evidence_status"], "audited_complete")

    def test_incomplete_model_response_has_no_native_action(self):
        episode = FakeEconomicEpisode()
        session = FakeSession([{"status": "technical_incomplete",
                                "incomplete_reason": "missing_assistant_end"}])
        rows, emit = records()
        game_case.drive_episode(episode, session, case_id=CASE_ID, arm=ARM,
            system_instruction=SYSTEM, max_decisions=256,
            wall_limit_seconds=5400, emit=emit, clock=lambda: 0.0)
        self.assertEqual(episode.decisions, 0)
        self.assertFalse(any(row["type"] == "simulator_action" for row in rows))
        audited = game_audit.audit_events(rows, episode=FakeEconomicEpisode(),
            case_id=CASE_ID, arm=ARM, seed=SEED, system_instruction=SYSTEM)
        self.assertEqual(audited["evidence_status"], "incomplete")
        self.assertIsNone(audited["survived_48h"])

    def test_wall_limit_before_model_request(self):
        episode = FakeEconomicEpisode()
        session = FakeSession([])
        rows, emit = records()
        final = game_case.drive_episode(episode, session, case_id=CASE_ID,
            arm=ARM, system_instruction=SYSTEM, max_decisions=256,
            wall_limit_seconds=5400, emit=emit, clock=lambda: 5400.0,
            started_at=0.0)
        self.assertEqual(final["external_stop"], "time_limit")
        self.assertEqual(session.messages, [])
        self.assertEqual(episode.decisions, 0)

    def test_profile_first_user_hash_refuses_before_model_call(self):
        episode = FakeEconomicEpisode()
        session = FakeSession([])
        rows, emit = records()
        with self.assertRaisesRegex(ValueError, "First Game user prompt differs"):
            game_case.drive_episode(episode, session, case_id=CASE_ID,
                arm=ARM, system_instruction=SYSTEM, max_decisions=256,
                wall_limit_seconds=5400, emit=emit, clock=lambda: 0.0,
                expected_first_user_sha256="0" * 64)
        self.assertEqual(session.messages, [])
        self.assertEqual(episode.decisions, 0)

    def test_prompt_drift_is_detected_before_scoring(self):
        episode, session = FakeEconomicEpisode(), FakeSession([
            {"action_text": '{"action":"list_available_tools","arguments":{}}'},
            {"action_text": '{"action":"finish","arguments":{}}'},
        ])
        rows, emit = records()
        game_case.drive_episode(episode, session, case_id=CASE_ID, arm=ARM,
            system_instruction=SYSTEM, max_decisions=256,
            wall_limit_seconds=5400, emit=emit, clock=lambda: 0.0)
        rows[0]["messages"][1]["content"] = "changed"
        with self.assertRaisesRegex(ValueError, "prompt replay differs"):
            game_audit.audit_events(rows, episode=FakeEconomicEpisode(),
                case_id=CASE_ID, arm=ARM, seed=SEED, system_instruction=SYSTEM)

    def test_saved_replay_binds_exact_private_event_bytes(self):
        episode, session = FakeEconomicEpisode(), FakeSession([
            {"action_text": '{"action":"list_available_tools","arguments":{}}'},
            {"action_text": '{"action":"finish","arguments":{}}'},
        ])
        rows, emit = records()
        final = game_case.drive_episode(episode, session, case_id=CASE_ID,
            arm=ARM, system_instruction=SYSTEM, max_decisions=256,
            wall_limit_seconds=5400, emit=emit, clock=lambda: 0.0)
        raw = b"".join(game_case.json_bytes(row) for row in rows)
        world = {"horizon_hours": 48}
        manifest = {"schema": game_case.CASE_SCHEMA, "case_id": CASE_ID,
                    "arm": ARM, "seed": SEED, "world": world,
                    "protocol_sha256": game_inference.PROTOCOL_SHA256,
                    "research4_source_commit": game_case.source_import.R4_COMMIT,
                    "model_identity_sha256": game_inference.BASE_IDENTITY_SHA256,
                    "tokenizer_manifest_sha256": game_inference.TOKENIZER_MANIFEST_SHA256,
                    "adapter_sha256": None, "binding_sha256": None,
                    "copied_game_source_sha256": {"fixture": "hash"}}
        closeout = {"schema": game_case.CASE_SCHEMA, "status": "closed",
                    "case_id": CASE_ID, "event_sha256": game_case.sha(raw),
                    "final": final}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "MANIFEST.json").write_bytes(game_case.json_bytes(manifest))
            (root / "EVENTS.jsonl").write_bytes(raw)
            (root / "CLOSEOUT.json").write_bytes(game_case.json_bytes(closeout))
            audited = game_audit.load_case(root,
                episode_factory=lambda seed, task: FakeEconomicEpisode(),
                system_instruction=SYSTEM, task_instruction="task",
                source_hashes={"fixture": "hash"},
                protocol_sha256=game_inference.PROTOCOL_SHA256,
                world_settings=world)
            self.assertEqual(audited["event_sha256"], game_case.sha(raw))
            (root / "EVENTS.jsonl").write_bytes(raw + b" ")
            with self.assertRaisesRegex(ValueError, "event hash"):
                game_audit.load_case(root,
                    episode_factory=lambda seed, task: FakeEconomicEpisode(),
                    system_instruction=SYSTEM, task_instruction="task",
                    source_hashes={"fixture": "hash"},
                    protocol_sha256=game_inference.PROTOCOL_SHA256,
                    world_settings=world)

    def test_spectator_replay_is_exclusive_and_hash_bound(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            case = root / "case"
            case.mkdir()
            event = {"schema": game_case.EVENT_SCHEMA, "sequence": 1,
                     "type": "episode_result", "case_id": CASE_ID}
            raw = game_case.json_bytes(event)
            (case / "EVENTS.jsonl").write_bytes(raw)
            audit = {"event_sha256": game_case.sha(raw), "replay_passed": True,
                     "actions_received": 1, "seed": SEED, "arm": ARM}
            replay = {"schema": "research5.spectator.v1",
                      "status": "audited_complete", "events": [{"sequence": 1}]}
            with patch.object(game_case, "ROOT", root), \
                 patch.object(game_case, "LOCAL_ROOT", root), \
                 patch.object(game_audit.game_spectator, "project_audited_events",
                              return_value=replay) as projector:
                projected = game_audit.project_spectator_replay(case, audit)
                projector.assert_called_once()
                self.assertFalse((root / "public_replays").exists())
                (root / "public_replays").mkdir()
                saved = game_audit.write_spectator_replay(projected, audit,
                                                           root / "public_replays")
                self.assertEqual(saved["sha256"], game_case.sha(
                    (root / saved["private_relative_path"]).read_bytes()))
                with self.assertRaises(FileExistsError):
                    game_audit.write_spectator_replay(projected, audit,
                                                       root / "public_replays")

    def test_spectator_export_retry_needs_new_attempt_and_reason(self):
        self.assertIsNone(game_audit.checked_export_attempt("attempt_0001", None))
        with self.assertRaisesRegex(ValueError, "reviewed retry reason"):
            game_audit.checked_export_attempt("attempt_0002", None)
        self.assertEqual(game_audit.checked_export_attempt("attempt_0002", " reviewed "),
                         "reviewed")

    def test_paired_summary_keeps_incomplete_separate(self):
        base = {"arm": "qwen4_base", "seed": SEED,
                "evidence_status": "audited_complete", "survived_48h": False,
                "survival_hours": 20, "median_request_seconds": 1.0}
        tuned = {**base, "arm": "qwen4_r5_adapter", "survived_48h": True,
                 "survival_hours": 48}
        report = game_audit.summarize([base, tuned], seeds=[SEED, 2026120602],
            arms=["qwen4_base", "qwen4_r5_adapter"])
        self.assertEqual(report["paired_48h_survival"],
                         {"adapter_win": 1, "tie": 0,
                          "base_win": 0, "not_comparable": 1})
        unclosed = game_audit.unclosed_case(arm="qwen4_base", seed=SEED)
        self.assertEqual(unclosed["evidence_status"], "incomplete")
        self.assertIsNone(unclosed["survived_48h"])


if __name__ == "__main__":
    unittest.main()
