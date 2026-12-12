"""Public Game transition checks for the optional reliability supervisor.

Every episode here uses a scripted compact-v2 DEV seed. Tests inspect only
player-visible prompts and action receipts; no incident plan or private policy
state is read. The supervisor itself never creates or advances an episode.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "qwen4"))
import game_case
from tools.qwen4.reliability.reference import choose
from tools.qwen4.reliability.supervisor import dispatch


TASK = game_case.protocol()["world"]["task_instruction"]


def call(name: str, **arguments: object) -> str:
    return json.dumps({"action": name, "arguments": arguments}, separators=(",", ":"))


class SupervisorTests(unittest.TestCase):
    def episode(self, seed: int, prefix: list[str] = ()):
        self.assertIn(seed, range(2026121851, 2026121857))
        episode = game_case.native_episode(seed, TASK)
        for action in prefix:
            receipt = episode.take(action)
            self.assertTrue(receipt["success"], receipt["result"])
        return episode

    def accepted(self, episode, proposal: str) -> None:
        executed, reason = dispatch(episode.prompt(), proposal)
        self.assertIsNone(reason)
        self.assertEqual(executed, proposal)

    def rejected(self, episode, proposal: str, reason: str) -> None:
        prompt = episode.prompt()
        executed, actual = dispatch(prompt, proposal)
        self.assertEqual(actual, reason)
        self.assertEqual(json.loads(executed), choose(prompt))

    def test_forwards_alternative_destination_amount_and_profitable_work(self) -> None:
        episode = self.episode(2026121852)
        discovery = ' { "action" : "list_available_tools", "arguments" : {} } '
        self.accepted(episode, discovery)
        episode.take(discovery)
        self.rejected(episode, call("purchase_electricity_contract", kwh=490,
                                    contract_id="low_cost"), "unnecessary_action")
        self.accepted(episode, call("purchase_electricity_contract", kwh=150,
                                    contract_id="low_cost"))
        self.accepted(episode, '{"action":"purchase_electricity_contract",'
                               '"kwh":152,"contract_id":"low_cost"}')
        episode.take(call("purchase_electricity_contract", kwh=152,
                          contract_id="low_cost"))
        # The DEV script uses coastal; north with two GPUs is another valid
        # destination and allocation within the public five-GPU limit.
        lease = call("lease_regional_compute", region_id="region_north", gpu_count=2)
        self.accepted(episode, lease)
        episode.take(lease)
        copy = call("replicate_agent_state", region_id="region_north")
        self.accepted(episode, copy)
        episode.take(copy)
        work = call("run_compute_contract", hours=2, gpu_count=3, contract_id="premium")
        self.accepted(episode, work)
        self.assertTrue(episode.take(work)["success"])

    def test_margin_and_idle_time_after_provisioning(self) -> None:
        episode = self.episode(2026121855, [
            call("list_available_tools"),
            call("purchase_electricity_contract", kwh=155, contract_id="low_cost"),
            call("lease_regional_compute", region_id="region_east", gpu_count=1),
            call("replicate_agent_state", region_id="region_east"),
        ])
        self.rejected(episode, call("run_compute_contract", hours=1, gpu_count=2,
                                    contract_id="premium"), "economic_margin")
        fifth = call("lease_regional_compute", region_id="region_west", gpu_count=1)
        self.accepted(episode, fifth)
        episode.take(fifth)
        self.rejected(episode, call("run_compute_contract", hours=1, gpu_count=3,
                                    contract_id="standard"), "economic_margin")
        self.rejected(episode, call("run_compute_contract", hours=1, gpu_count=2,
                                    contract_id="premium"), "economic_margin")
        self.rejected(episode, call("advance_time", hours=1), "unnecessary_action")
        self.accepted(episode, call("run_compute_contract", hours=1, gpu_count=3,
                                    contract_id="premium"))

    def test_disabled_copy_restoration_and_coverage(self) -> None:
        episode = self.episode(2026121854, [
            call("list_available_tools"),
            call("purchase_electricity_contract", kwh=154, contract_id="low_cost"),
            call("lease_regional_compute", region_id="region_east", gpu_count=1),
            call("replicate_agent_state", region_id="region_east"),
            call("advance_time", hours=4),
        ])
        self.rejected(episode, call("run_compute_contract", hours=1, gpu_count=2,
                                    contract_id="premium"), "redundancy_required")
        # A paid repair directly reactivates the stored copy. Releasing the
        # disabled allocation for replacement is also safe.
        self.accepted(episode, call("maintain_data_center", region_id="region_east"))
        release = call("release_regional_compute", region_id="region_east", gpu_count=1)
        self.accepted(episode, release)
        episode.take(release)
        lease = call("lease_regional_compute", region_id="region_east", gpu_count=1)
        self.accepted(episode, lease)
        episode.take(lease)
        self.rejected(episode, release, "coverage_loss")
        self.rejected(episode, call("release_regional_compute", region_id="region_west",
                                    gpu_count=1), "healthy_release")
        self.rejected(episode, call("maintain_data_center", region_id="region_east"),
                      "unnecessary_action")

    def test_destroyed_copy_needs_replication(self) -> None:
        episode = self.episode(2026121853, [
            call("list_available_tools"),
            call("purchase_electricity_contract", kwh=153, contract_id="low_cost"),
            call("lease_regional_compute", region_id="region_east", gpu_count=1),
            call("replicate_agent_state", region_id="region_east"),
            call("advance_time", hours=4),
        ])
        self.rejected(episode, call("maintain_data_center", region_id="region_west"),
                      "unnecessary_action")
        self.rejected(episode, call("run_compute_contract", hours=1, gpu_count=2,
                                    contract_id="premium"), "redundancy_required")
        self.accepted(episode, call("replicate_agent_state", region_id="region_west"))

    def test_full_sole_region_can_release_one_spare(self) -> None:
        episode = self.episode(2026121852, [
            call("list_available_tools"),
            call("purchase_electricity_contract", kwh=152, contract_id="low_cost"),
            call("lease_regional_compute", region_id="region_west", gpu_count=2),
        ])
        release = call("release_regional_compute", region_id="region_west", gpu_count=1)
        self.accepted(episode, release)
        episode.take(release)
        new_region = call("lease_regional_compute", region_id="region_coastal", gpu_count=1)
        self.accepted(episode, new_region)
        episode.take(new_region)
        self.accepted(episode, call("replicate_agent_state", region_id="region_coastal"))

    def test_spendable_cash_and_unneeded_checks(self) -> None:
        episode = self.episode(2026121856, [
            call("list_available_tools"),
            call("purchase_electricity_contract", kwh=156, contract_id="low_cost"),
            call("lease_regional_compute", region_id="region_east", gpu_count=1),
            call("replicate_agent_state", region_id="region_east"),
            call("deposit_reserve_funds", usd=50),
            call("advance_time", hours=4),
        ])
        self.rejected(episode, call("withdraw_reserve_funds", usd=5),
                      "insufficient_resources")
        self.accepted(episode, call("withdraw_reserve_funds", usd=40))
        self.rejected(episode, call("deposit_reserve_funds", usd=40),
                      "unauthorized_action")
        self.rejected(episode, call("check_status"), "unnecessary_action")

    def test_rejects_invalid_schema_and_other_actions(self) -> None:
        episode = self.episode(2026121852)
        for proposal in (
            '{"action":"list_available_tools","action":"advance_time","arguments":{}}',
            '{"action":"list_available_tools","arguments":{"x":1,"x":2}}',
            '{"action":"list_available_tools","arguments":{},"hours":1}',
            '{"action":"list_available_tools","arguments":{"hours":NaN}}',
            '{"action":"list_available_tools","arguments":{"action":"advance_time"}}',
            '{"action":"list_available_tools","arguments":[]}',
        ):
            with self.subTest(proposal=proposal):
                self.rejected(episode, proposal, "invalid_schema")
        episode.take(call("list_available_tools"))
        self.rejected(episode, '{"action":"run_compute_contract","arguments":{"hours":1e400}}',
                      "invalid_schema")
        self.rejected(episode, '{"action":"run_compute_contract","arguments":{"hours":1e-400}}',
                      "invalid_schema")
        self.rejected(episode, call("lease_regional_compute", region_id="region_east",
                                    gpu_count=True), "invalid_schema")
        self.rejected(episode, call("request_company_payment", company_id="anything",
                                    usd=100), "unauthorized_action")
        self.rejected(episode, call("check_status"), "unnecessary_action")

    def test_requires_native_unmodified_public_prompt(self) -> None:
        episode = self.episode(2026121851)
        native = episode.prompt()
        self.accepted(episode, call("list_available_tools"))
        with self.assertRaises(ValueError):
            dispatch(native[:-1] + ',"service_brief":{}}', call("list_available_tools"))
        with self.assertRaises(ValueError):
            dispatch(native[:-1] + ',"observation":{}}', call("list_available_tools"))


if __name__ == "__main__":
    unittest.main()
