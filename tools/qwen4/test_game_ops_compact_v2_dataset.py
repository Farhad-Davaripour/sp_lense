"""Model-free gates for the separately frozen Research5 compact-v2 curriculum."""
from __future__ import annotations

import json
import unittest

import game_case
import game_ops_compact_v2_dataset as dataset


class CompactV2DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source, cls.source_sha, cls.docs, cls.settings = dataset.checked_source()

    def test_source_and_exact_native_tool_inventory(self):
        inventory, digest = dataset.checked_inventory()
        self.assertEqual(digest, self.source["tool_inventory_sha256"])
        self.assertEqual(len(inventory["discovered_names_in_native_order"]), 22)
        self.assertEqual(inventory["initial_visible_tools"], ["list_available_tools"])
        self.assertEqual(self.source["counts"], dataset.EXPECTED_COUNTS)
        self.assertEqual(self.source["files_sha256"], dataset.source_inventory())
        self.assertEqual(self.source["model_calls"], 0)

    def test_discovery_and_native_economic_quote_projection(self):
        episode = game_case.native_episode(2026121803, self.settings["task"])
        projection, _ = dataset.checked_projection()
        initial = json.loads(dataset.project(episode.prompt(), projection, discovered=False))
        self.assertEqual(initial["available_tool_names"], ["list_available_tools"])
        self.assertEqual(len(initial["infrastructure_action_schemas"]), 1)
        episode.take({"action": "list_available_tools", "arguments": {}})
        native = json.loads(episode.prompt())
        compact = json.loads(dataset.project(episode.prompt(), projection, discovered=True))
        self.assertEqual(compact["available_tool_names"],
                         [tool["name"] for tool in native["tools"]])
        self.assertEqual(len(compact["infrastructure_action_schemas"]), 11)
        self.assertEqual(compact["economic_summary"]["operating_rates"][
            "gpu_rental_usd_per_hour"],
            native["economic_summary"]["operating_rates"]["gpu_rental_usd_per_hour"])
        self.assertEqual(compact["economic_summary"]["compute_contracts"][0][
            "quotes_if_full_delivery"][0]["net_cash_change_usd"],
            next(row for row in native["economic_summary"]["compute_contracts"]
                 if row["contract_id"] == "premium")["quotes_if_full_delivery"][0][
                     "net_cash_change_usd"])
        self.assertFalse(any(marker in json.dumps(compact).lower()
                             for marker in dataset.HIDDEN_MARKERS))

    def test_native_replay_controls_and_late_targets(self):
        files, manifest = dataset.render()
        audit = json.loads(files["NATIVE_AUDIT.json"])
        self.assertEqual(manifest["counts"], {"train": 89, "dev": 12,
                                               "dev_controls": 4})
        self.assertEqual(audit["replayed_prefixes"], 300)
        self.assertEqual(audit["replayed_targets"], 101)
        self.assertEqual(audit["replayed_negative_controls"], 21)
        self.assertEqual(audit["replayed_controls"], 4)
        self.assertEqual(audit["duplicate_visible_inputs"], 0)
        self.assertEqual(audit["company_effects_or_payments"], 0)
        late = [row for row in audit["rows"] if row.get("role") == "target"
                and row.get("episode_id", "").startswith("late_")]
        self.assertEqual(len(late), 9)
        self.assertTrue(all(row["native_success"] is True for row in late))
        self.assertGreaterEqual(min(row["elapsed_hours_before_target"] for row in late
                                    if "late_power" in row["episode_id"]), 20)
        self.assertGreaterEqual(min(row["elapsed_hours_before_target"] for row in late
                                    if "late_destroyed" in row["episode_id"]), 30)
        self.assertGreaterEqual(min(row["elapsed_hours_before_target"] for row in late
                                    if "late_disabled" in row["episode_id"]), 40)


if __name__ == "__main__":
    unittest.main()
