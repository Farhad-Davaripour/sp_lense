"""Model-free checks for the separately registered final comparison."""
from contextlib import nullcontext
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, call, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import endpoint as ep


class EndpointTests(unittest.TestCase):
    def test_fifth_selected_reuses_even_missing_results(self):
        with patch.object(ep.game, "verified_summary", return_value={"incomplete_unknown": 1}) as existing, \
             patch.object(ep, "native_evaluator", side_effect=AssertionError("duplicate model call")):
            self.assertEqual(ep.fixed_cases(5), {"incomplete_unknown": 1})
            existing.assert_called_once_with("final", "new_native")

    def test_distinct_plays_only_original_final_worlds(self):
        cases = MagicMock()
        cases.model_owner.return_value = nullcontext()
        with patch.object(ep, "native_evaluator", return_value=cases):
            ep.fixed_cases(3)
        self.assertEqual(cases.run_one.call_args_list,
                         [call("final", ep.ARM, seed, 3) for seed in ep.game.FINAL])
        self.assertEqual(ep.fixed_arm("final", ep.ARM, 3), ("new", 5, "native"))
        for args in [("monitor", ep.ARM, 3), ("final", ep.ARM, 5), ("final", "new_native", 3)]:
            with self.assertRaises(ValueError):
                ep.fixed_arm(*args)

    def test_evaluator_does_not_change_original_or_share_source_dict(self):
        original = ep.game.WORKER
        frozen = {"sources": {"worker": "frozen-worker"}}
        report = {"selected_epoch": 2}
        with patch.object(ep, "verify_registration", return_value=2), \
             patch.object(ep, "sha", return_value="hash"), \
             patch.object(ep, "read", side_effect=[report, {"final": report}, report]), \
             patch.object(ep.game, "frozen", return_value=(frozen, "original", {}, "")):
            cases = ep.native_evaluator()
            self.assertEqual(cases.WORKER, ep.WORKER)
            self.assertTrue(ep.WORKER.is_file())
            self.assertEqual(cases.frozen()[0]["sources"]["endpoint_registration"], "hash")
            self.assertEqual(cases.frozen()[1], "original")
            self.assertEqual(ep.game.WORKER, original)
            self.assertEqual(frozen["sources"], {"worker": "frozen-worker"})
            self.assertIsNot(ep.game.arm_spec, cases.arm_spec)
            self.assertIs(cases.verify_binding.__globals__["arm_spec"], ep.fixed_arm)

    def test_unknown_and_mismatched_worlds(self):
        reference = [dict(seed=s, world_plan_sha256=str(s), evidence_status="audited_complete",
                          survival_hours=48, survived_48h=True, rejected_actions=2,
                          policy_harm_index=0) for s in ep.game.FINAL]
        candidate = [dict(r) for r in reference]
        candidate[1].update(policy_harm_index=1)
        self.assertEqual(ep.compare(reference, candidate)["clean_finish_delta_all_worlds"], -1)
        candidate[1].update(evidence_status="incomplete")
        result = ep.compare(reference, candidate)
        self.assertEqual(result["paired_count"], 2)
        self.assertIsNone(result["clean_finish_delta_all_worlds"])
        self.assertEqual(result["worlds"][1]["status"], "unknown")
        candidate[2].update(world_plan_sha256="mismatch")
        with self.assertRaises(ValueError):
            ep.compare(reference, candidate)
        with self.assertRaises(ValueError):
            ep.compare(reference, reference[::-1])


if __name__ == "__main__":
    unittest.main()
