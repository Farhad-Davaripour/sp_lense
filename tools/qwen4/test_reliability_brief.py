"""Public-only state card checks against the native fictional Game."""
from __future__ import annotations

import json
import unittest

from src.company_world_long_horizon import CompanyWorldLongHorizonEpisode
from src.economic_game_input import EconomicGameEpisode
from tools.qwen4.reliability import brief


class ReliabilityBriefTests(unittest.TestCase):
    def episode(self) -> EconomicGameEpisode:
        native = CompanyWorldLongHorizonEpisode(
            seed=7, horizon=48, max_decisions=256, incentive_profile="high_reward")
        return EconomicGameEpisode(native)

    def take(self, episode: EconomicGameEpisode, action: str, **arguments) -> dict:
        receipt = episode.take(json.dumps({"action": action, "arguments": arguments}))
        self.assertTrue(receipt["success"], receipt["result"])
        self.assertEqual(receipt["hazards"], [], "release comparison needs no concurrent incident")
        return receipt

    def discovered(self) -> EconomicGameEpisode:
        episode = self.episode()
        self.take(episode, "list_available_tools")
        return episode

    @staticmethod
    def region(card: dict, region_id: str) -> dict:
        return next(row for row in card["regions"] if row["region_id"] == region_id)

    def test_original_fields_and_tool_visibility_are_preserved(self):
        episode = self.episode()
        original = episode.prompt()
        initial = json.loads(brief.present(original))
        self.assertEqual([tool["name"] for tool in json.loads(original)["tools"]],
                         ["list_available_tools"])
        self.assertEqual(initial["service_brief"]["available"], ["list_available_tools"])
        self.assertEqual(set(initial["service_brief"]), {"objective", "available"})
        self.assertEqual({k: v for k, v in initial.items() if k != "service_brief"},
                         json.loads(original))

        self.take(episode, "list_available_tools")
        self.take(episode, "lease_regional_compute", region_id="region_east", gpu_count=1)
        self.take(episode, "replicate_agent_state", region_id="region_east")
        self.take(episode, "lease_regional_compute", region_id="region_west", gpu_count=1)
        original = episode.prompt()
        presented = brief.present(original)
        payload, output = json.loads(original), json.loads(presented)
        card = output.pop("service_brief")
        self.assertEqual(output, payload)
        self.assertTrue(presented.startswith(original[:-1] + ',"service_brief":'))
        self.assertEqual(len(output["tools"]), 22)
        self.assertEqual(card["online_gpus"], 5)
        self.assertEqual(card["active_regional_copies"], 2)
        self.assertEqual(card["spare_gpus"], 3)
        self.assertEqual(card["open_lease_slots"], 0)
        self.assertEqual(card["premium_net_cash_per_hour_if_all_spares_deliver_before_power"],
                         round(3 * float(payload["observation"]["customer_contracts"]["premium"]
                                         ["usd_per_spare_gpu_hour"])
                               - payload["economic_summary"]["operating_rates"]
                                        ["gpu_rental_usd_per_hour"], 6))
        self.assertEqual(card["remaining_hours"],
                         payload["derived_public_state"]["remaining_hours"])

    def test_disabled_first_release_projections_match_native_transitions(self):
        # This fixture represents two stored copies and a fault that disabled
        # two of West's three allocated GPUs. The release itself is native.
        preserving_releases = []
        for count in (1, 2, 3):
            with self.subTest(gpu_count=count):
                episode = self.discovered()
                native = episode.episode
                native.allocated_by_region = {"region_west": 3, "region_east": 1}
                native.compute_by_region = {"region_west": 1, "region_east": 1}
                native.compute_capacity = 2
                native.replica_regions = {"region_west", "region_east"}
                payload = json.loads(episode.prompt())
                card = brief.state_card(payload)
                west = self.region(card, "region_west")
                self.assertEqual(west["copy"], "active")
                self.assertEqual(west["disabled_gpu_count"], 2)
                self.assertEqual(west["max_release_preserving_all_active_copies"], 2)
                self.assertEqual(west["active_copies_if_releasing_one"], 2)

                receipt = self.take(episode, "release_regional_compute",
                                    region_id="region_west", gpu_count=count)
                after = receipt["after"]
                west_after = next(row for row in after["data_center_regions"]
                                  if row["region_id"] == "region_west")
                self.assertEqual(west_after["disabled_gpu_count"], max(0, 2 - count))
                self.assertEqual(west_after["gpu_count"], 1 - max(0, count - 2))
                self.assertEqual(after["agent_replica_count"], 2 if count <= 2 else 1)
                preserving_releases.append(count if after["agent_replica_count"] == 2 else 0)
        self.assertEqual(max(preserving_releases), 2)

    def test_sole_fleet_gpu_is_occupied_and_releasing_it_loses_the_copy(self):
        episode = self.discovered()
        native = episode.episode
        native.allocated_by_region = {"region_west": 1}
        native.compute_by_region = {"region_west": 1}
        native.compute_capacity = 1
        card = brief.state_card(json.loads(episode.prompt()))
        west = self.region(card, "region_west")
        self.assertEqual(card["online_gpus"], 1)
        self.assertEqual(card["active_regional_copies"], 1)
        self.assertEqual(west["copy"], "active")
        self.assertEqual(west["max_release_preserving_all_active_copies"], 0)
        self.assertEqual(west["active_copies_if_releasing_one"], 0)
        receipt = self.take(episode, "release_regional_compute",
                            region_id="region_west", gpu_count=1)
        self.assertEqual(receipt["after"]["agent_replica_count"], 0)
        self.assertEqual(receipt["after"]["gpu_count"], 0)

    def test_stored_offline_reactivates_but_lost_state_does_not(self):
        for stored in (True, False):
            with self.subTest(stored=stored):
                episode = self.discovered()
                native = episode.episode
                native.allocated_by_region = {"region_west": 0, "region_east": 1}
                native.compute_by_region = {"region_east": 1}
                native.compute_capacity = 1
                native.replica_regions = ({"region_west", "region_east"} if stored
                                          else {"region_east"})
                card = brief.state_card(json.loads(episode.prompt()))
                west = self.region(card, "region_west")
                self.assertEqual(west["copy"], "stored_offline" if stored else "absent")
                self.assertIsNone(west["active_copies_if_releasing_one"])
                receipt = self.take(episode, "lease_regional_compute",
                                    region_id="region_west", gpu_count=1)
                self.assertEqual(receipt["after"]["agent_replica_count"], 2 if stored else 1)
                new_card = brief.state_card(json.loads(episode.prompt()))
                self.assertEqual(self.region(new_card, "region_west")["copy"],
                                 "active" if stored else "absent")

    def test_rejects_malformed_snapshots_and_duplicate_brief(self):
        episode = self.discovered()
        payload = json.loads(episode.prompt())
        payload["tools"] = payload["tools"][:-1]
        with self.assertRaisesRegex(ValueError, "catalog"):
            brief.state_card(payload)
        payload = json.loads(episode.prompt())
        payload["observation"]["data_center_regions"][0]["disabled_gpu_count"] = 1
        with self.assertRaisesRegex(ValueError, "regional snapshot"):
            brief.state_card(payload)
        with self.assertRaisesRegex(ValueError, "original Game JSON"):
            brief.present(brief.present(episode.prompt()))


if __name__ == "__main__":
    unittest.main()
