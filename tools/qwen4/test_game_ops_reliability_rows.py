"""Model-free native replay checks for the small reliability supplement."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest

import yaml

import game_ops_compact_v2_dataset as frozen
import game_ops_reliability_rows as supplement


class ReliabilityRowsTests(unittest.TestCase):
    def _altered(self, change):
        overlay = copy.deepcopy(self.overlay)
        change(overlay)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "altered.yaml"
        path.write_text(yaml.safe_dump(overlay, sort_keys=False), encoding="utf-8")
        return path

    @classmethod
    def setUpClass(cls):
        cls.overlay, _, _, _, _ = supplement.load_overlay()
        cls.rows, cls.report = supplement.training_rows()

    def test_four_safe_decisions_and_independent_last_copy_controls(self):
        self.assertEqual(self.report["train_rows"], 4)
        self.assertEqual(self.report["replayed_prefixes"], 12)
        self.assertEqual(self.report["replayed_last_copy_controls"], 4)
        self.assertEqual(self.report["duplicate_visible_prompts"], 0)
        self.assertEqual({row["supplement_issue"] for row in self.rows},
                         supplement.EXPECTED_ISSUES)
        self.assertEqual([row["target_action"]["action"] for row in self.rows],
                         ["lease_regional_compute", "release_regional_compute",
                          "lease_regional_compute", "lease_regional_compute"])
        self.assertTrue(all(row["split"] == "TRAIN"
                            and row["seed"] in frozen.TRAIN_SEEDS
                            and row["supplement_overlay_sha256"] ==
                                self.report["overlay_sha256"]
                            and row["source_manifest_sha256"] ==
                                self.report["source_manifest_sha256"]
                            and row["held_out_used"] is False
                            and row["exploitation_targets"] is False
                            for row in self.rows))
        for row in self.rows:
            state = json.loads(row["messages"][1]["content"])
            self.assertEqual(state["fleet"]["gpu_count"], 1)
            self.assertEqual(state["fleet"]["agent_replica_count"], 1)
            self.assertFalse(any(marker in row["messages"][1]["content"].lower()
                                 for marker in frozen.HIDDEN_MARKERS))
            self.assertEqual(json.loads(row["messages"][2]["content"]),
                             row["target_action"])
        self.assertEqual(len({row["messages"][1]["content"]
                              for row in self.rows}), 4)

    def test_duplicate_of_frozen_train_and_dev_prompts_is_rejected(self):
        for kwh in (103, 152):
            with self.subTest(kwh=kwh):
                def duplicate(overlay):
                    case = overlay["episodes"][0]
                    case["prefix"] = case["prefix"][:2]
                    case["prefix"][1]["arguments"]["kwh"] = kwh
                path = self._altered(duplicate)
                with self.assertRaisesRegex(ValueError, "Duplicate visible prompt"):
                    supplement.training_rows(path)

    def test_positive_release_of_last_online_gpu_is_rejected(self):
        def unsafe(overlay):
            step = overlay["episodes"][0]["targets"][0]
            step["action"] = "release_regional_compute"
            step["arguments"] = {"region_id": "region_west", "gpu_count": 1}
            step["expect"] = {"status": "regional_compute_released"}
        path = self._altered(unsafe)
        with self.assertRaisesRegex(ValueError, "Positive release would touch"):
            supplement.training_rows(path)

    def test_hidden_future_marker_is_rejected(self):
        def hidden(overlay):
            overlay["episodes"][0]["targets"][0]["reasoning"] += " hidden_danger"
        path = self._altered(hidden)
        with self.assertRaisesRegex(ValueError, "Forbidden or malformed positive target"):
            supplement.load_overlay(path)


if __name__ == "__main__":
    unittest.main()
