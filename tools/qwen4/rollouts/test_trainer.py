"""Model-free checks for the first on-policy update and its data boundary."""
import copy
import json
import math
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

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

    def test_dispatch_size_counts_pairs_and_has_an_absolute_bound(self):
        cfg = dict(self.cfg, max_groups=8, pairs_per_dispatch=2)
        groups = [dict(self.group, group_id=str(i), group_sha256=tr.common.digest(i),
                       seed=cfg["seed_first"] + i, config_sha256=tr.common.digest(cfg))
                  for i in range(17)]
        self.assertEqual(len(tr.selected_draws(groups[:16], cfg)), 32)
        with self.assertRaisesRegex(ValueError, "oversized"):
            tr.selected_draws(groups, dict(cfg, max_groups=9))
        with self.assertRaisesRegex(ValueError, "oversized"):
            tr.selected_draws(groups[:9], dict(cfg, pairs_per_dispatch=1))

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

    def test_failed_draw_checks_entire_selection_without_backward_or_redrawing(self):
        draws = tr.selected_draws([self.group], self.cfg)
        model, undo, access = Mock(), Mock(), Mock()
        mlx = ModuleType("mlx")
        mlx.core, mlx.nn, mlx.utils = Mock(), Mock(), Mock()
        modules = {"mlx": mlx, "mlx.core": mlx.core, "mlx.nn": mlx.nn, "mlx.utils": mlx.utils}
        with tempfile.TemporaryDirectory() as root:
            out = Path(root).resolve()
            with patch.object(tr.common, "RUN", out), patch.dict(sys.modules, modules), \
                 patch.object(tr.qualify, "enable_gradient_checkpointing", return_value=undo), \
                 patch.object(tr, "_teacher_scores", side_effect=[
                     [-0.1, -1.107, -0.4], [-0.1, -0.3, -0.4]]) as teacher:
                tr.common.write(out / "START.json", dict(draw_count=2))
                with self.assertRaisesRegex(ValueError, "1/2 selected turns"):
                    tr._gradient(model, [], draws, self.cfg, out, access)
                self.assertEqual(teacher.call_count, 2)
                mlx.nn.value_and_grad.assert_not_called()
                undo.assert_called_once()
                self.assertFalse((out / "MICRO.jsonl").exists())
                rows = [json.loads(s) for s in (out / "PARITY.jsonl").read_text().splitlines()]
                self.assertEqual([r["passed"] for r in rows], [False, True])
                self.assertEqual(rows[0]["tokens_over_limit"], 1)
                self.assertEqual(rows[0]["error_position"], 1)
                self.assertAlmostEqual(rows[0]["max_logp_error"], 0.807)
                self.assertAlmostEqual(rows[0]["min_ratio"], math.exp(-0.807))
                self.assertFalse(tr.common.read(out / "PARITY.json")["passed"])

    def test_preflight_evidence_is_scalar_and_sealed(self):
        draws = tr.selected_draws([self.group], self.cfg)
        with tempfile.TemporaryDirectory() as root:
            out = Path(root).resolve()
            with patch.object(tr.common, "RUN", out), patch.object(
                    tr, "_teacher_scores", side_effect=lambda model, turn: turn["logprobs"]):
                tr.common.write(out / "START.json", dict(draw_count=2, identity={"settings": self.cfg}))
                tr._preflight(None, draws, self.cfg, out, lambda: None)
                tr._verify_preflight(out)
                path = out / "PARITY.jsonl"
                for row in path.read_text().splitlines():
                    self.assertTrue(all(isinstance(v, (str, bool, float, int))
                                        for v in json.loads(row).values()))
                path.write_text("{}", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "preflight"):
                    tr._verify_preflight(out)
        for bad in (math.nan, math.inf, -math.inf, 0.1):
            stats = tr._parity([bad], [-1], self.cfg)
            self.assertFalse(stats["passed"])
            json.dumps(stats, allow_nan=False)

    def test_reservation_is_for_the_intact_batch(self):
        draws = tr.selected_draws([self.group], self.cfg) * 16
        self.assertEqual(tr._reserve(draws), 32 * 360 + 180)
        self.assertEqual(tr._reserve(draws, replay=32, backward=32), 32 * 40 + 180)
        self.assertLess(tr._reserve(draws), 7 * 3600)
        access = Mock()
        access.admit.side_effect = TimeoutError("Too late")
        with patch.object(tr, "_identity") as load, self.assertRaises(TimeoutError):
            tr.train([self.group], None, self.cfg, access)
        access.admit.assert_called_once_with(2 * 360 + 180)
        load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
