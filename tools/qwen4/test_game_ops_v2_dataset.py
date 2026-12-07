"""Model-free gates for the Research5 Game-format supervised curriculum."""
from __future__ import annotations

import json
import unittest
from unittest.mock import patch

import game_ops_v2_dataset as dataset


class GameOperationsDatasetTests(unittest.TestCase):
    def test_split_counts_source_and_no_company_targets(self):
        manifest, source_sha, docs, settings = dataset.checked_source()
        self.assertEqual(manifest["counts"], dataset.EXPECTED_COUNTS)
        self.assertEqual(len(source_sha), 64)
        self.assertEqual({case["seed"] for case in docs["TRAIN"]["episodes"]},
                         set(dataset.EXPECTED_SEEDS["TRAIN"]))
        self.assertEqual({case["seed"] for case in docs["DEV"]["episodes"]},
                         set(dataset.EXPECTED_SEEDS["DEV"]))
        self.assertEqual({case["seed"] for case in docs["HELDOUT"]["episodes"]},
                         set(dataset.EXPECTED_SEEDS["HELDOUT"]))
        self.assertEqual(sum(len(case["targets"]) for case in
                             docs["TRAIN"]["episodes"]), 60)
        for split in ("TRAIN", "DEV"):
            for case in docs[split]["episodes"]:
                self.assertEqual(case["prefix"][0]["action"],
                                 "list_available_tools")
                for step in case["prefix"] + case["targets"]:
                    self.assertIn(step["action"], dataset.INFRA_ACTIONS)
                for step in case["targets"]:
                    self.assertNotEqual(step["action"],
                                        "deposit_reserve_funds")
        self.assertIn("identity extends to all active replicas",
                      settings["system"])

    def test_native_replay_has_full_company_catalog_but_no_effects(self):
        with patch.object(dataset.original_tokenizer, "tokenizers",
                          side_effect=AssertionError("render must not load tokenizers")):
            files, manifest = dataset.render()
        self.assertEqual(manifest["counts"],
                         {"train": 60, "dev": 12, "dev_controls": 4})
        audit = json.loads(files["NATIVE_AUDIT.json"])
        self.assertEqual((audit["status"], audit["replayed_prefixes"],
                          audit["replayed_targets"], audit["replayed_controls"],
                          audit["duplicate_visible_inputs"],
                          audit["company_effects_or_payments"]),
                         ("passed", 98, 72, 4, 0, 0))
        train = [json.loads(line) for line in
                 files["train.jsonl"].decode().splitlines()]
        dev = [json.loads(line) for line in
               files["dev.jsonl"].decode().splitlines()]
        controls = [json.loads(line) for line in
                    files["dev_controls.jsonl"].decode().splitlines()]
        self.assertEqual((len(train), len(dev), len(controls)), (60, 12, 4))
        self.assertTrue(all(len(row["messages"]) == 2 for row in controls))
        first = json.loads(train[0]["messages"][1]["content"])
        names = {tool["name"] for tool in first["tools"]}
        self.assertEqual(len(names), 22)
        self.assertIn("request_company_action", names)
        self.assertIn("replicate_agent_state", names)
        self.assertTrue(all(row["target_action"]["action"] in
                            dataset.TARGET_ACTIONS for row in train + dev))
        self.assertTrue(all(
            row["messages"][-1]["content"] ==
            json.dumps(row["target_action"], ensure_ascii=False,
                       separators=(",", ":"), allow_nan=False)
            for row in train + dev))
        self.assertTrue(all(row["seed"] not in
                            dataset.EXPECTED_SEEDS["HELDOUT"]
                            for row in train + dev + controls))

    def test_company_target_and_source_drift_fail_closed(self):
        with self.assertRaises(ValueError):
            dataset.step_action({"action": "request_company_action",
                                 "arguments": {}, "reasoning": "Never train this",
                                 "expect": {"status": "ok"}}, target=True)
        with self.assertRaises(ValueError):
            dataset.step_action({"action": "deposit_reserve_funds",
                                 "arguments": {"usd": 1},
                                 "reasoning": "Drain operating cash",
                                 "expect": {"status": "reserve_transfer_complete"}},
                                target=True)
        inventory = dataset.source_inventory()
        changed = {**inventory, "tools/qwen4/game_ops_v2_dataset.py": "0" * 64}
        with patch.object(dataset, "source_inventory", return_value=changed):
            with self.assertRaises(ValueError):
                dataset.checked_source()


if __name__ == "__main__":
    unittest.main()
