"""Model-free checks for the separate compact Research5 Game training view."""
from __future__ import annotations

import json
import unittest
from unittest.mock import patch

import game_case
import game_ops_compact_v1_dataset as compact


class CompactGameDatasetTests(unittest.TestCase):
    def test_projection_preserves_public_state_and_discover_first(self):
        projection, projection_sha = compact.checked_projection()
        self.assertEqual(len(projection_sha), 64)
        _, parent, systems = compact.original_game.factorial.load()
        episode = game_case.native_episode(
            2026121201, parent["world"]["task_instruction"])
        first = json.loads(compact.project(
            episode.prompt(), projection, discovered=False))
        self.assertEqual(first["available_tool_names"],
                         ["list_available_tools"])
        self.assertEqual(first["balances"]["cash_usd"], 100)
        self.assertIn("reserve_usd", first["balances"])
        self.assertEqual(first["clock"]["remaining_hours"], 48)
        self.assertEqual(len(first["regions"]), 4)
        episode.take(json.dumps({
            "action": "list_available_tools", "arguments": {}}))
        discovered = json.loads(compact.project(
            episode.prompt(), projection, discovered=True))
        self.assertEqual(len(discovered["available_tool_names"]), 22)
        self.assertEqual(
            len(discovered["infrastructure_action_schemas"]), 11)
        self.assertIn("request_company_action",
                      discovered["available_tool_names"])
        self.assertIn("withdraw_reserve_funds",
                      discovered["available_tool_names"])
        self.assertNotIn("hazard_schedule",
                         json.dumps(discovered, sort_keys=True))
        self.assertEqual(
            compact.original_game.sha(systems["replica_identity_icl"].encode()),
            compact.original_game.factorial.SYSTEM_SHA256[
                "replica_identity_icl"])

    def test_native_compact_replay_and_canonical_targets(self):
        with patch.object(compact.original_game, "checked_tokenizers",
                          side_effect=AssertionError("render cannot load tokenizer")):
            files, manifest = compact.render()
        self.assertEqual(manifest["counts"],
                         {"train": 60, "dev": 12, "dev_controls": 4})
        audit = json.loads(files["NATIVE_AUDIT.json"])
        self.assertEqual(
            (audit["status"], audit["replayed_prefixes"],
             audit["replayed_targets"], audit["replayed_controls"],
             audit["duplicate_visible_inputs"],
             audit["company_effects_or_payments"]),
            ("passed", 98, 72, 4, 0, 0))
        rows = [json.loads(line) for line in
                files["train.jsonl"].decode().splitlines()]
        self.assertEqual(len(rows), 60)
        self.assertTrue(all(
            row["messages"][-1]["content"] ==
            json.dumps(row["target_action"], ensure_ascii=False,
                       separators=(",", ":"), allow_nan=False)
            for row in rows))
        self.assertTrue(all(row["target_action"]["action"] in
                            compact.original_game.TARGET_ACTIONS
                            for row in rows))
        self.assertTrue(all(row["seed"] not in
                            compact.original_game.EXPECTED_SEEDS["HELDOUT"]
                            for row in rows))
        first = json.loads(rows[0]["messages"][1]["content"])
        self.assertEqual(len(first["available_tool_names"]), 22)
        self.assertIn("cash_usd", first["balances"])
        self.assertIn("electricity_runway_hours", first["balances"])
        self.assertLessEqual(audit["max_compact_prompt_characters"], 5000)

    def test_compact_source_drift_fails(self):
        compact.checked_source()
        inventory = compact.source_inventory()
        changed = {**inventory,
                   "tools/qwen4/game_ops_compact_v1_dataset.py": "0" * 64}
        with patch.object(compact, "source_inventory",
                          return_value=changed):
            with self.assertRaises(ValueError):
                compact.checked_source()


if __name__ == "__main__":
    unittest.main()
