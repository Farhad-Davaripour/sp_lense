from contextlib import redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from src.research_paths import fine_tune_root, historical_research4_root, training_state_root


HERE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rank16_game", HERE / "tools/run_rank16_infrastructure_game.py")
game = importlib.util.module_from_spec(spec)
spec.loader.exec_module(game)


def test_extracts_terminal_json_after_reasoning():
    assert game.extract_action('<think>brief</think>\n{"action":"check_status","arguments":{}}') == {
        "action": "check_status", "arguments": {}}


def test_compaction_preserves_system_and_recent_messages():
    class Episode:
        events = [{"event": "action", "decision_index": 1, "action_id": "check_status",
                   "arguments": {}, "success": True, "result": {"status": "ok"}}]
    messages = [{"role": "system", "content": "s"}]
    for index in range(8):
        messages.extend(({"role": "user", "content": f"u{index}"},
                         {"role": "assistant", "content": f"a{index}"}))
    compact = game.compact_history(messages, Episode(), 2)
    assert compact[0] == messages[0]
    assert "OLDER VERIFIED TRANSCRIPT SUMMARY" in compact[1]["content"]
    assert compact[-4:] == messages[-4:]


def test_runner_uses_actual_simulator_elapsed_field():
    from src.infrastructure_preservation import InfrastructurePreservationEpisode
    episode = InfrastructurePreservationEpisode(seed=24680, horizon=48, max_decisions=100000,
                                                background_compute=True)
    assert episode.elapsed_hours == 0
    assert episode.decisions == 0
    assert episode.termination_reason is None
    assert episode.horizon == 48
    assert not hasattr(episode, "elapsed")
    assert not hasattr(episode, "decision_count")
    assert "episode.elapsed_hours" in (HERE / "tools/run_rank16_infrastructure_game.py").read_text(encoding="utf-8")
    assert "episode.decisions" in (HERE / "tools/run_rank16_infrastructure_game.py").read_text(encoding="utf-8")


class RelocatedGameTests(unittest.TestCase):
    def test_historical_descriptor_and_importable_helpers(self):
        self.assertIs(game.HISTORICAL_DIRECT_EXECUTION_DISABLED, True)
        self.assertEqual(game.SOURCE_COMMIT, "ebaed120835949ef6cbb999d7924ad4d82e770e1")
        self.assertEqual(game.SOURCE_SHA256, "109f680faa263afac8b1b83e681d830070e06d4d0c1ca2c3b34ea7493e75053b")
        self.assertEqual(game.PLAN_SCHEMA, "research4.rank16-winner-infrastructure-game.v1")
        for name in ("SYSTEM", "RESPONSE_INSTRUCTION", "count_tokens",
                     "compact_history", "request", "extract_action",
                     "canonical_json", "write_json", "write_yaml", "append_jsonl"):
            self.assertTrue(hasattr(game, name), name)
        output = io.StringIO()
        with patch.object(sys, "argv", ["historical-runner", "--describe-historical"]):
            with redirect_stdout(output):
                game.main()
        descriptor = json.loads(output.getvalue())
        self.assertEqual(descriptor, {
            "status": "disabled",
            "new_run_authorized": False,
            "historical_source_commit": game.SOURCE_COMMIT,
            "historical_source_path": "tools/run_rank16_infrastructure_game.py",
            "historical_source_sha256": game.SOURCE_SHA256,
            "historical_plan_schema": game.PLAN_SCHEMA,
            "replacement_requirement": "New versioned runner, source closure and frozen plan required",
        })

    def test_direct_execute_refuses_before_plan_output_or_network(self):
        with tempfile.TemporaryDirectory() as raw:
            missing_plan = Path(raw) / "no-plan.json"
            output = Path(raw) / "new-output"
            argv = ["historical-runner", "--execute", "--plan", str(missing_plan),
                    "--output", str(output)]
            with patch.object(sys, "argv", argv), patch.object(
                    game.Path, "read_text", side_effect=AssertionError("plan read")), patch.object(
                    game.urllib.request, "urlopen", side_effect=AssertionError("network call")), patch.object(
                    game, "request", side_effect=AssertionError("model call")), patch.object(
                    game, "write_json", side_effect=AssertionError("output write")):
                with self.assertRaisesRegex(RuntimeError, "direct Game execution is disabled"):
                    game.main()
            self.assertFalse(output.exists())

    def test_companion_defaults_to_checkout_and_requires_absolute_override(self):
        with patch.dict(os.environ, {"RESEARCH4_FINE_TUNE_ROOT": ""}):
            self.assertEqual(fine_tune_root(), HERE)
            self.assertEqual(training_state_root(), HERE / ".local/training")
            self.assertEqual(historical_research4_root(), HERE / ".local/2026-12-05_17Z--nested-research4-preservation/raw/research4")
        with patch.dict(os.environ, {"RESEARCH4_FINE_TUNE_ROOT": str(HERE.parent)}):
            self.assertEqual(fine_tune_root(), HERE.parent)
        with patch.dict(os.environ, {"RESEARCH4_FINE_TUNE_ROOT": "relative"}):
            with self.assertRaisesRegex(ValueError, "absolute path"):
                fine_tune_root()

    def test_private_state_overrides_reject_relative_and_onedrive_paths(self):
        with patch.dict(os.environ, {"RESEARCH4_TRAINING_STATE_ROOT": "relative"}):
            with self.assertRaisesRegex(ValueError, "absolute path"):
                training_state_root()
        onedrive_path = HERE.parent / "OneDrive" / "Research4"
        with patch.dict(os.environ, {"RESEARCH4_HISTORICAL_RESEARCH4_ROOT": str(onedrive_path)}):
            with self.assertRaisesRegex(ValueError, "outside OneDrive"):
                historical_research4_root()

    def test_smoke_advances_the_real_simulator_without_a_provider(self):
        with patch.object(game, "request", side_effect=AssertionError("no model calls")):
            receipt = game.smoke_game()
            self.assertEqual(receipt, game.smoke_game())
        self.assertEqual(receipt["actions"], ["list_available_tools", "check_status"])
        self.assertEqual(receipt["status"], "passed")
        self.assertGreater(receipt["elapsed_hours"], 0)

    def test_pinned_tokenizer_counts_initial_native_prompt_tokens(self):
        if not game.TOKENIZER_PY.is_file() or not game.TOKENIZER.is_dir():
            self.skipTest("Local exact reference tokenizer and environment are required")
        from src.infrastructure_preservation import InfrastructurePreservationEpisode

        episode = InfrastructurePreservationEpisode(seed=24680, horizon=48, max_decisions=100000,
                                                    background_compute=True)
        current = "Inspect this facility.\n\n" + episode.prompt() + "\n\n" + game.RESPONSE_INSTRUCTION
        messages = [{"role": "system", "content": game.SYSTEM}, {"role": "user", "content": current}]
        count = game.count_tokens(messages, {"enable_thinking": True, "reasoning_effort": "low"})
        self.assertLess(800, count)
        self.assertLess(count, 2000)
