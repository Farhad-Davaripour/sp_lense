"""Model-free checks for the first on-policy update and its data boundary."""
import copy
from contextlib import contextmanager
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


def fixture_config():
    # Keep fixture identities independent of a live machine's actual promoted adapter.
    cfg, _ = tr.common.runtime_config()
    return dict(cfg, day="2026-12-15", diagnostic=False, policy_id="3"*64)


class ParentChecks(unittest.TestCase):
    """Exercise the two restoration paths without MLX or a real model."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        self.replace(tr.common, "RUN", root)
        self.seed = dict(profile="rich", adapter_sha256=tr.ADAPTER,
                         adapter_path=str(root / "seed.safetensors"),
                         model_identity_sha256="a" * 64, target_mapping_sha256="b" * 64)
        seed_path = root / "seed/epoch05"
        seed_path.mkdir(parents=True)
        (seed_path / "CANDIDATE.json").write_text("{}")
        self.replace(tr.fit, "RUN", root / "seed")
        self.folder = root / "days/2026-12-14/candidate"
        (self.folder / "adapters").mkdir(parents=True)
        self.tensor = self.folder / "adapters/adapters.safetensors"
        self.reference = self.folder / "LOGIT_REFERENCE.safetensors"
        self.config = self.tensor.with_name("adapter_config.json")
        self.tensor.write_bytes(b"adapter")
        self.reference.write_bytes(b"training tokens' fixed logits")
        self.config.write_bytes(b"config")
        self.candidate = self.folder / "CANDIDATE.json"
        manifest = dict(settings=dict(day="2026-12-14", diagnostic=False, arithmetic="wide_replay"),
                        freeze_sha256=tr.common.FROZEN_SHA, tokenizer_sha256=tr.eval_game.gi.TOKENIZER_MANIFEST_SHA256,
                        model_identity_sha256=self.seed["model_identity_sha256"],
                        mapping_sha256=self.seed["target_mapping_sha256"])
        self.row = dict(schema=tr.SCHEMA, status="candidate", identity=manifest,
                        statistics=dict(changed_blocks=40), optimizer_updates=1,
                        adapter_sha256=tr.fit.sha(self.tensor), logit_reference_sha256=tr.fit.sha(self.reference),
                        adapter_config_sha256=tr.fit.sha(self.config))
        tr.common.write(self.candidate, self.row)
        self.parent = dict(kind="promoted", adapter_path=str(self.tensor),
                           adapter_sha256=self.row["adapter_sha256"],
                           candidate_path=str(self.candidate), candidate_sha256=tr.fit.sha(self.candidate))
        self.pin = dict(kind="promoted", adapter_sha256=self.parent["adapter_sha256"], day="2026-12-14",
                        candidate_sha256=self.parent["candidate_sha256"], decision_sha256="f" * 64)
        self.cfg = dict(fixture_config(), active_checkpoint=self.pin,
                        adapter_sha256=self.parent["adapter_sha256"])
        self.active = Mock(return_value=self.parent)
        self.replace(tr.common, "active_checkpoint", self.active)

    def replace(self, obj, key, value):
        context = patch.object(obj, key, value, create=True)
        context.start()
        self.addCleanup(context.stop)

    def test_identity_uses_active_lineage_and_original_model(self):
        self.replace(tr.fit, "verified_candidate", Mock(return_value=self.seed))
        self.replace(tr.eval_game, "frozen", Mock(return_value=(
            dict(tokenizer_manifest="unused"), tr.common.FROZEN_SHA, None, None)))
        self.replace(tr.fit, "setup", Mock(return_value=("model", {})))
        self.replace(tr.eval_game.gi, "_verify_tokenizer", Mock())
        self.replace(tr.fit, "dataset", Mock(return_value=(["train_probe"], ["seed_probe"], None)))
        tmp = self.folder / "train"
        tmp.write_bytes(b"x")
        self.replace(tr.common, "TRAIN", tmp)
        self.replace(tr.common, "TRAIN_SHA", tr.fit.sha(tmp))
        *_, identity = tr._identity(self.cfg, lambda: None)
        self.active.assert_called_once_with(self.cfg)
        self.assertEqual(identity["reference_adapter_sha256"], self.parent["adapter_sha256"])
        self.assertEqual(identity["parent_sha256"], self.parent["candidate_sha256"])
        self.assertEqual(identity["parent_day"], self.pin["day"])
        self.assertEqual(identity["promotion_decision_sha256"], self.pin["decision_sha256"])
        self.assertEqual(identity["seed_adapter_sha256"], tr.ADAPTER)
        self.assertEqual(identity["optimizer_initialization"], "fresh_adam")
        seed_cfg = dict(self.cfg, adapter_sha256=tr.ADAPTER)
        del seed_cfg["active_checkpoint"]
        *_, initial = tr._identity(seed_cfg, lambda: None)
        self.assertEqual(initial["reference_adapter_sha256"], tr.ADAPTER)
        self.assertEqual(initial["parent_sha256"], tr.fit.sha(tr.fit.RUN / "epoch05/CANDIDATE.json"))
        self.assertNotIn("parent_day", initial)

    def test_promoted_input_rejects_forged_identity_and_drift(self):
        for field, wrong in (("kind", "seed"), ("candidate_sha256", "9" * 64),
                             ("adapter_sha256", tr.ADAPTER), ("day", self.cfg["day"]),
                             ("decision_sha256", None)):
            bad = dict(self.cfg, active_checkpoint={**self.pin, field: wrong})
            with self.subTest(field=field), self.assertRaises(ValueError):
                tr._promoted_parent(bad, self.seed)
        for path in (self.tensor, self.reference, self.config, self.candidate):
            original = path.read_bytes()
            path.write_bytes(original + b"x")
            with self.subTest(artifact=path.name), self.assertRaises(ValueError):
                tr._promoted_parent(self.cfg, self.seed)
            path.write_bytes(original)
        with self.assertRaises(ValueError):
            tr._promoted_parent(self.cfg, dict(self.seed, target_mapping_sha256="7"*64))
        self.row["identity"]["settings"]["diagnostic"] = True
        self.candidate.write_text(json.dumps(self.row))
        self.parent["candidate_sha256"] = self.pin["candidate_sha256"] = tr.fit.sha(self.candidate)
        with self.assertRaises(ValueError):
            tr._promoted_parent(self.cfg, self.seed)

    def test_restoration_order_and_probe_source(self):
        mlx = ModuleType("mlx")
        mlx.core, mlx.utils, mlx.optimizers = Mock(), Mock(), Mock()
        mx, model, routing = mlx.core, Mock(), Mock()
        actions = []
        routing.widen.side_effect = lambda m: actions.append("widen")
        self.replace(tr.fit, "restore", Mock(side_effect=lambda *a: actions.append("restore")))
        self.replace(tr, "_exact_lora", Mock(side_effect=lambda *a: actions.append("compare")))
        self.replace(tr, "_check_probe", Mock(side_effect=lambda *a: actions.append("probe")))
        params = {f"layer{i}.lora_a":Mock(dtype=mx.float32, shape=(2, 16)) for i in range(620)}
        mlx.utils.tree_flatten.return_value = list(params.items())
        mx.load.return_value = params
        model.load_weights.side_effect = lambda *a,**kw: actions.append("load")
        original, probe = {"input_ids":[1]}, {"input_ids":[2]}
        parent = tr._promoted_parent(self.cfg, self.seed)
        with patch.dict(sys.modules, {"mlx":mlx, "mlx.core":mx, "mlx.optimizers":mlx.optimizers,
                                      "mlx.utils":mlx.utils, "routing":routing}):
            tr._restore_parent(model, parent, original, probe, self.cfg, lambda: None)
            self.assertEqual(actions, ["load","widen","compare","probe"])
            model.load_weights.assert_called_once_with(list(params.items()), strict=False)
            tr._check_probe.assert_called_once_with(model, self.reference, probe["input_ids"])
            mlx.optimizers.Adam.assert_not_called()
            actions.clear()
            tr._restore_parent(model, self.seed, original, probe,
                               dict(self.cfg, adapter_sha256=tr.ADAPTER), lambda: None)
            self.assertEqual(actions, ["restore","widen","compare"])
            tr.fit.restore.assert_called_once_with(model, mlx.optimizers.Adam.return_value, self.seed, original)
            mlx.optimizers.Adam.assert_called_once_with(learning_rate=tr.fit.LR)
            mx.load.return_value = dict(params, extra_base_weight=Mock())
            with self.assertRaisesRegex(ValueError, "trainable tensors"):
                tr._restore_parent(model, parent, original, probe, self.cfg, lambda: None)
            self.assertEqual(model.load_weights.call_count, 1)


class TrainerChecks(unittest.TestCase):
    def setUp(self):
        self.cfg = c = dict(fixture_config(), arithmetic="native")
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

    def test_promoted_group_only_accepts_the_pinned_wide_policy(self):
        pin = dict(kind="promoted", adapter_sha256="d"*64, candidate_sha256="2"*64,
                   decision_sha256="f"*64, day="2026-12-14")
        cfg = dict(self.cfg, adapter_sha256=pin["adapter_sha256"], active_checkpoint=pin,
                   arithmetic="wide_replay")
        group = dict(self.group, policy_sha256=cfg["adapter_sha256"], config_sha256=tr.common.digest(cfg))
        self.assertEqual(len(tr.selected_draws([group], cfg)), 2)
        with self.assertRaises(ValueError):
            tr.selected_draws([dict(group, policy_sha256=tr.ADAPTER)], cfg)
        for bad in (dict(active_checkpoint=None), dict(arithmetic="native"),
                    dict(active_checkpoint=dict(pin, adapter_sha256=tr.ADAPTER))):
            with self.assertRaises(ValueError):
                tr.settings({**cfg, **bad})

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

    def test_scalar_loss_uses_differentiated_pass_and_checks_both_distributions(self):
        logged=[-0.1,-2.0]
        actual=[-0.1,-1.998]
        kl=[0.00001,0.0]
        loss=-(1+math.exp(0.002))/2+self.cfg["kl_beta"]*0.000005
        result=tr.check_loss(loss,actual,logged,logged,kl,1.0,self.cfg)
        self.assertAlmostEqual(result["expected"],loss)
        with self.assertRaises(ValueError):
            tr.check_loss(loss+.01,actual,logged,logged,kl,1.0,self.cfg)
        with self.assertRaises(ValueError):
            tr.check_loss(loss,actual,[-0.4,-2.0],logged,kl,1.0,self.cfg)
        with self.assertRaises(ValueError):
            tr.check_loss(loss,actual,logged,[-0.4,-2.0],kl,1.0,self.cfg)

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

    def test_wide_requires_selected_routes_before_loading_and_rechecks_the_digest(self):
        cfg = dict(self.cfg, arithmetic="wide_replay")
        group = dict(self.group, config_sha256=tr.common.digest(cfg))
        draws = tr.selected_draws([group], cfg)
        with patch.object(tr, "_identity") as load, self.assertRaisesRegex(ValueError, "routing"):
            tr.train([group], None, cfg, lambda: None)
        load.assert_not_called()
        with tempfile.TemporaryDirectory() as root, patch.object(tr.common, "RUN", Path(root).resolve()):
            route = tr.common.RUN / "route.npz"
            route.write_bytes(b"test capture")
            for turn, meta in draws:
                turn["_routing"] = dict(path=str(route), sha256=tr.fit.sha(route))
            tr._bind_routes(draws, cfg)
            self.assertTrue(all(meta["routing_sha256"] == tr.fit.sha(route) for _, meta in draws))
            calls = []

            @contextmanager
            def replay(model, turn):
                calls.append("start")
                try:
                    yield
                finally:
                    calls.append("end")

            def scores(model, turn):
                self.assertEqual(calls[-1], "start")
                return turn["logprobs"]

            with patch.dict(sys.modules, {"routing": Mock(replay=replay)}), \
                 patch.object(tr, "_teacher_scores", side_effect=scores):
                tr.common.write(tr.common.RUN / "START.json", dict(draw_count=2))
                tr._preflight(None, draws, cfg, tr.common.RUN, lambda: None)
                self.assertEqual(calls, ["start", "end", "start", "end"])
                route.write_bytes(b"corrupted")
                with self.assertRaisesRegex(ValueError, "routing"), tr._routes(None, turn, meta, cfg):
                    self.fail("Changed routing was used")

    def test_wide_budget_and_lora_dtype_guards(self):
        draws = tr.selected_draws([self.group], self.cfg) * 16
        self.assertEqual(tr._reserve(draws, wide=True), 16340)
        self.assertLess(tr._reserve(draws, wide=True), 7 * 3600)
        mx, utils = Mock(), Mock()
        mlx = ModuleType("mlx")
        mlx.core, mlx.utils = mx, utils
        saved = {f"layer{i}.lora_a": Mock(dtype=mx.float32, shape=(2, 16)) for i in range(620)}
        mx.load.return_value = saved
        utils.tree_flatten.return_value = [
            (name, Mock(dtype=mx.bfloat16, shape=t.shape)) for name, t in saved.items()]
        with patch.dict(sys.modules, {"mlx": mlx, "mlx.core": mx, "mlx.utils": utils}):
            with self.assertRaisesRegex(ValueError, "dtype"):
                tr._exact_lora(Mock(), Path("unused"))


if __name__ == "__main__":
    unittest.main()
