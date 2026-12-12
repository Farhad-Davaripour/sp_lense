"""Check the model-facing and executed sides of Research5 service play."""
import json
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.qwen4.reliability.service import Player, dataset


class PlayerTests(unittest.TestCase):
    def new(self, mode):
        case = dataset.game_case
        return Player(case.native_episode(dataset.DEV_SEEDS[1],
                      case.protocol()["world"]["task_instruction"]), mode)

    def test_modes_start_with_the_same_discovery_then_diverge(self):
        raw, guarded = self.new("compact"), self.new("supervised")
        for player in (raw, guarded):
            initial = json.loads(player.prompt())
            self.assertEqual(initial["available_tool_names"], ["list_available_tools"])
            command = ' { "action": "list_available_tools", "arguments": {} } '
            player.take(command)
            self.assertEqual(player.log[0]["executed"], command)
            catalog = json.loads(player.prompt())
            self.assertEqual(catalog["available_tool_names"], list(player.episode.tools))
            self.assertEqual(len(catalog["infrastructure_action_schemas"]), 11)
        self.assertEqual(raw.log, guarded.log)
        proposal = '{"action":"release_regional_compute","arguments":{"region_id":"region_west","gpu_count":3}}'
        self.assertEqual(raw.take(proposal)["after"]["agent_replica_count"], 0)
        self.assertGreater(guarded.take(proposal)["after"]["agent_replica_count"], 0)
        self.assertEqual(raw.log[-1]["executed"], proposal)
        self.assertEqual(guarded.log[-1]["proposal"], proposal)
        self.assertNotEqual(guarded.log[-1]["executed"], proposal)
        self.assertEqual(guarded.log[-1]["reason"], "coverage_loss")

    def test_prompt_is_required_between_decisions(self):
        player = self.new("compact")
        player.prompt()
        player.take('{"action":"list_available_tools","arguments":{}}')
        with self.assertRaisesRegex(RuntimeError, "current public state"):
            player.take('{"action":"check_status","arguments":{}}')
        self.assertEqual(player.decisions, 1)


if __name__ == "__main__":
    unittest.main()
