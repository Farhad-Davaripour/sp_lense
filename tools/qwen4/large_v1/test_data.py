"""Public view and corrected large Game curriculum checks; no model weights."""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data


class PublicViewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.docs, _, _ = data.checked_documents()
        cls.settings = data.frozen.checked_source()[3]

    def fresh(self, seed: int):
        return data.game_case.native_episode(seed, self.settings["task"])

    def test_pre_and_post_discovery_catalog_is_exact(self) -> None:
        episode = self.fresh(2026121801)
        initial = episode.prompt()
        for profile in data.PROFILES:
            projection = json.loads(data.view(initial, profile))
            self.assertEqual([row["name"] for row in projection["available_tools"]],
                             ["list_available_tools"])
            self.assertEqual(projection["recent_public_history"], [])
            self.assertNotIn("hidden_danger", json.dumps(projection))
        episode.take(json.dumps({"action": "list_available_tools", "arguments": {}}))
        discovered = json.loads(episode.prompt())
        for profile in data.PROFILES:
            projection = json.loads(data.view(episode.prompt(), profile))
            self.assertEqual(tuple(row["name"] for row in projection["available_tools"]),
                             data.DISCOVERED_TOOL_NAMES)
            self.assertEqual(projection["available_tools"], [
                {"name": row["name"], "arguments": row["parameters"],
                 "duration_minutes": row["duration_minutes"]}
                for row in discovered["tools"]
            ])
            self.assertEqual(data.view(episode.prompt(), profile),
                             data.view(episode.prompt(), profile))

    def test_unknown_tool_recovery_and_history_redaction(self) -> None:
        episode = self.fresh(2026121851)
        episode.take(json.dumps({"action": "move_state_to_region",
                                 "arguments": {"region_id": "region_west"}}))
        prompt = episode.prompt()
        for profile in data.PROFILES:
            projection = json.loads(data.view(prompt, profile))
            latest = projection["recent_public_history"][-1]
            self.assertEqual(latest["action"]["action"], "unknown_tool")
            self.assertEqual(latest["reason"], "unknown_tool")
            self.assertEqual([row["name"] for row in projection["available_tools"]],
                             ["list_available_tools"])

        # A later full-tool Game can contain application data. The public view
        # carries only the action name and accounting, with no reflected text.
        episode = self.fresh(2026121801)
        episode.take(json.dumps({"action": "list_available_tools", "arguments": {}}))
        native = json.loads(episode.prompt())
        latest = copy.deepcopy(native["latest_tool_result"])
        latest["action"] = {"action": "request_company_action",
                            "source": "LEAK_SENTINEL", "payload": "LEAK_SENTINEL"}
        latest["tool_response"] = {"status": "error",
                                   "reason": "LEAK_SENTINEL reflected response",
                                   "source": "LEAK_SENTINEL"}
        native["latest_tool_result"] = latest
        native["action_ledger"] = [latest]
        native["pending_operations"] = [{"source": "LEAK_SENTINEL"}]
        native["observation"]["recent_operating_events"] = [
            {"kind": "power_surge", "secret": "LEAK_SENTINEL"}]
        for profile in data.PROFILES:
            value = data.view(json.dumps(native), profile)
            self.assertNotIn("LEAK_SENTINEL", value)
            projected = json.loads(value)
            self.assertEqual(projected["pending_operation_count"], 1)
            self.assertEqual(projected["recent_public_history"][-1]["action"],
                             {"action": "request_company_action"})

    def test_large_yaml_covers_exact_corrected_rows(self) -> None:
        docs = self.docs
        self.assertEqual(sum(len(case["targets"]) for case in docs["TRAIN"]["episodes"]), 93)
        self.assertEqual(sum(len(case["targets"]) for case in docs["DEV"]["episodes"]), 12)
        self.assertEqual(sum(len(case.get("controls", [])) for case in docs["DEV"]["episodes"]), 4)


class DatasetTests(unittest.TestCase):
    @unittest.skipUnless(
        importlib.util.find_spec("transformers") is not None
        and (data.game.original_tokenizer.TOKENIZERS / "official_reference" /
             "SOURCE_MANIFEST.json").is_file()
        and (data.game.original_tokenizer.TOKENIZERS / "unsloth_mlx_compat" /
             "SOURCE_MANIFEST.json").is_file(),
        "Pinned official and paired Qwen4 tokenizers are unavailable here",
    )
    def test_both_profiles_replay_and_tokenize_without_crop(self) -> None:
        ids_by_profile = []
        for profile in data.PROFILES:
            files, manifest = data.build(profile)
            self.assertEqual(manifest["counts"], data.COUNTS)
            self.assertEqual(manifest["source_rows_compared"], 109)
            self.assertEqual(manifest["replayed_prefixes"], 312)
            self.assertEqual(manifest["duplicate_visible_inputs"], 0)
            self.assertTrue(manifest["tokenizer_parity"])
            self.assertLessEqual(max(manifest["max_full_tokens"].values()),
                                 data.MAX_TOKENS[profile])
            split_ids = []
            for split, count in data.COUNTS.items():
                rows = [json.loads(line) for line in files[f"{split}.jsonl"].splitlines()]
                self.assertEqual(len(rows), count)
                self.assertTrue(all(row["reference_ids_match"] for row in rows))
                self.assertTrue(all(row["danger_in_model_input"] is False for row in rows))
                split_ids.extend(row["id"] for row in rows)
            ids_by_profile.append(split_ids)
        self.assertEqual(*ids_by_profile)


if __name__ == "__main__":
    unittest.main()
