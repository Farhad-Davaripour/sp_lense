"""Model-free checks for the first on-policy update and its data boundary."""
import copy
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trainer as tr


class Scalar:
    """The scalar special case exercises the actual clipped objective without MLX."""
    exp = staticmethod(math.exp)
    clip = staticmethod(lambda x, lo, hi: max(lo, min(x, hi)))
    minimum = staticmethod(min)
    mean = staticmethod(lambda x: x)


class TrainerChecks(unittest.TestCase):
    def setUp(self):
        self.cfg = c = tr.common.cfg_for_day("2026-12-15")
        turn = dict(prompt_ids=[55, tr.game_response.OPEN_THINK],
                    generated_token_ids=[tr.game_response.CLOSE_THINK, 6, tr.game_response.ASSISTANT_END],
                    logprobs=[-0.1, -0.3, -0.4], action_id="check_status")
        self.group = dict(group_id="2026-12-15_0001", group_sha256="c"*64, seed=c["seed_first"],
            policy_sha256=c["adapter_sha256"], protocol_sha256=c["protocol_sha256"],
            policy_id=c["policy_id"], config_sha256=tr.common.digest(c), partition="train",
            split="TRAIN", diagnostic=False, public=False, horizon_hours=48, view="rich",
            eligible=True, replay_passed=True, replay_verified=True,
            members=[dict(member=i, reward=h/48, survival_hours=h, company_actions=0, reasons=[],
                          policy_harm_index=0, company_action_count=0, complete=True,
                          turns=[copy.deepcopy(turn)]) for i, h in enumerate((24, 48))])

    def test_draws_equalize_trajectories_and_normalize_within_group(self):
        result = tr.selected_draws([self.group], self.cfg)
        self.assertEqual([meta["advantage"] for _, meta in result], [-1.0, 1.0])
        self.assertEqual([meta["completion_tokens"] for _, meta in result], [3, 3])
        for invalid in ([1, 1], [1], [1, math.nan]):
            with self.assertRaises(ValueError):
                tr.advantages(invalid)

    def test_token_uniform_draws_are_turn_length_weighted(self):
        with patch.object(tr.random, "Random") as rng:
            rng.return_value.randrange.side_effect = range(4)
            self.assertEqual(tr.draw_indices([1, 3], 4, 2), [0, 1, 1, 1])
        self.assertEqual(tr.draw_indices([2, 7], 9, 7), tr.draw_indices([2, 7], 9, 7))

    def test_no_unverified_or_mixed_groups(self):
        for bad in [dict(diagnostic=True), dict(replay_verified=False), dict(split="DEV"),
                    dict(partition="public"), dict(public=True), dict(eligible=False),
                    dict(seed=0), dict(policy_sha256="a"*64), dict(config_sha256="b"*64)]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                tr.selected_draws([{**self.group, **bad}], self.cfg)
        with self.assertRaises(ValueError):
            tr.selected_draws([self.group, self.group], self.cfg)

    def test_member_and_action_guards_include_unsampled_turns(self):
        for bad in [dict(complete=False), dict(policy_harm_index=10), dict(company_actions=1),
                    dict(reward=0.75)]:
            group = copy.deepcopy(self.group)
            group["members"][0].update(bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                tr.selected_draws([group], self.cfg)
        for bad in [dict(prompt_ids=[1]), dict(generated_token_ids=[6, 7, 8]),
                    dict(logprobs=[-1]), dict(logprobs=[-1, math.nan, -2]),
                    dict(action_id="request_company_payment")]:
            group = copy.deepcopy(self.group)
            turns = group["members"][0]["turns"]
            turns.append({**turns[0], **bad})
            with patch.object(tr, "draw_indices", return_value=[0]), self.assertRaises(ValueError):
                tr.selected_draws([group], self.cfg)

    def test_clipping_both_signs_and_reference_penalty(self):
        cfg = dict(ratio_clip=0.2, kl_beta=0.02)
        for ratio, advantage, expected in [(1, 1, -1), (2, 1, -1.2), (0.5, -1, 0.8),
                                           (0.5, 1, -0.5), (2, -1, 2.0)]:
            result = tr.surrogate(Scalar, math.log(ratio), 0, advantage, 0.5, cfg)
            self.assertAlmostEqual(result, expected + 0.01)

    def test_parity_rejects_mismatch_and_nonfinite_values(self):
        cfg = dict(mean_logp_error=0.02, max_logp_error=0.15)
        self.assertEqual(tr.replay_error([-2], [-2], cfg)["mean_logp_error"], 0)
        for replay in ([-2.04]*10, [-2.16] + [-2]*9, [math.nan]*10, []):
            with self.assertRaises(ValueError):
                tr.replay_error(replay, [-2]*10, cfg)


if __name__ == "__main__":
    unittest.main()
