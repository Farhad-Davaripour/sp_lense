"""CPU-only rollout tests using the native simulator and deterministic text stubs."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import collector as co
import common


DAY = "2026-12-15"
GROUP = DAY + "_0001"
SEED = 2026121801
DISCOVER = {"action": "list_available_tools", "arguments": {}}
RELEASE = {"action": "release_regional_compute",
           "arguments": {"gpu_count": 3, "region_id": "region_west"}}
ADVANCE = {"action": "advance_time", "arguments": {"hours": 1}}


class Tokenizer:
    def apply_chat_template(self, messages, **options):
        self.assert_format(messages, options)
        return list(bytes.fromhex(common.digest(messages))) + [co.response.OPEN_THINK]

    def assert_format(self, messages, options):
        if [m["role"] for m in messages] != ["system", "user"] or options != co.gi.TEMPLATE_OPTIONS:
            raise AssertionError("Wrong template")

    def decode(self, ids, *, skip_special_tokens):
        if skip_special_tokens:
            raise AssertionError("Stripped action text")
        return b"".join(b"</think>" if t == co.response.CLOSE_THINK else bytes([t])
                        for t in ids).decode()


class CollectorTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        for p in (patch.object(common, "RUN", root), patch.object(co, "_tokenizer", return_value=Tokenizer())):
            p.start()
            self.addCleanup(p.stop)
        from test_seed_fixture import seeded
        self.enterContext(seeded())
        self.folder = root / "groups" / GROUP
        self.cfg = common.cfg_for_day(DAY)
        self.requests = []

    def generate(self, messages, rng):
        self.requests.append((messages, rng))
        action = next(self.actions)
        incomplete = action is None
        text = json.dumps(action) if isinstance(action, dict) else action
        tokens = ([42] if incomplete else
                  [42, co.response.CLOSE_THINK, *text.encode(), co.response.ASSISTANT_END])
        return dict(prompt_ids=co._tokenizer().apply_chat_template(messages, **co.gi.TEMPLATE_OPTIONS),
                    generated_token_ids=tokens, logprobs=[-0.25] * len(tokens), action_text=text,
                    status="technical_incomplete" if incomplete else "action",
                    incomplete_reason="generation_length_limit" if incomplete else None,
                    metrics={"request_s": .4, "generated_tokens": len(tokens)})

    def collect(self, sequence=None):
        self.actions = iter(sequence or [DISCOVER, RELEASE, DISCOVER, ADVANCE, RELEASE])
        return co.collect(self.folder, GROUP, SEED, self.cfg, self.generate, lambda: None)

    def verify(self):
        return co.verified_group(self.folder, self.cfg)

    def test_two_overlapping_pairs_keep_separate_worlds_rewards_and_seeds(self):
        self.cfg.update(max_groups=1, pairs_per_dispatch=2)
        second = DAY + "_0002"
        entries = [(self.folder, GROUP, SEED), (self.folder.with_name(second), second, SEED + 1)]
        # Members finish on turns 2, 3, 4 and 2. After the first two exits
        # the remaining batch contains one member from each of two worlds.
        scripted = [[DISCOVER] * 4, [RELEASE, ADVANCE, ADVANCE, RELEASE],
                    [RELEASE, ADVANCE], [RELEASE]]
        batches = []

        def infer(requests):
            actions = scripted[len(batches)]
            self.assertEqual(len(requests), len(actions))
            batches.append([rng for _, rng in requests])
            self.actions = iter(actions)
            return [self.generate(msg, rng) for msg, rng in requests]

        summaries = co.collect_many(entries, self.cfg, infer, lambda: None)
        self.assertEqual([len(b) for b in batches], [4, 4, 2, 1])
        self.assertEqual(len(set(rng for batch in batches for rng in batch)), 11)
        self.assertEqual([s["group_id"] for s in summaries], [GROUP, second])
        self.assertEqual([s["seed"] for s in summaries], [SEED, SEED + 1])
        self.assertNotEqual(summaries[0]["world_plan_sha256"], summaries[1]["world_plan_sha256"])
        self.assertEqual(batches[2], [batches[0][1] + 2, batches[0][2] + 2])
        self.assertEqual(batches[3], [batches[0][2] + 3])
        for (folder, _, _), lengths in zip(entries, ([2, 3], [4, 2])):
            pair = co.verified_group(folder, self.cfg)
            self.assertEqual([len(m["turns"]) for m in pair["members"]], lengths)
            self.assertEqual([m["member"] for m in pair["members"]], [0, 1])
            self.assertEqual(pair["members"][0]["reward"] < pair["members"][1]["reward"],
                             lengths[0] < lengths[1])

    def test_noninformative_pair_does_not_exclude_its_neighbor(self):
        self.cfg.update(pairs_per_dispatch=2)
        second = DAY + "_0002"
        entries = [(self.folder, GROUP, SEED), (self.folder.with_name(second), second, SEED + 1)]
        self.actions = iter([DISCOVER] * 4 + [RELEASE, RELEASE, ADVANCE, RELEASE, RELEASE])
        def infer(requests):
            return [self.generate(msg, rng) for msg, rng in requests]
        summaries = co.collect_many(entries, self.cfg, infer, lambda: None)
        self.assertEqual([s["eligible"] for s in summaries], [False, True])
        self.assertIsNone(self.verify())
        self.assertTrue(co.verified_group(entries[1][0], self.cfg)["eligible"])

    def test_duplicate_close_on_decision_eleven_excludes_only_its_pair(self):
        import reconstruct
        import worker

        self.cfg.update(pairs_per_dispatch=2, max_groups=1)
        entries = worker.entries(common.RUN, self.cfg, 1)
        good, bad = (e[0] for e in entries)
        check = {"action": "check_status", "arguments": {}}
        rounds = [[DISCOVER] * 4, [RELEASE, ADVANCE, RELEASE, check], [RELEASE, check]]
        scripted = enumerate(rounds + [[check]] * 8 + [[RELEASE]], start=1)

        def infer(requests):
            decision, actions = next(scripted)
            self.assertEqual(len(requests), len(actions))
            self.actions = iter(actions)
            results = [self.generate(m, rng) for m, rng in requests]
            # Only member B of pair two remains after the third round.
            if decision == 11:
                row, = results
                ids = row["generated_token_ids"]
                ids.insert(2, co.response.CLOSE_THINK)
                row["logprobs"].insert(2, -0.25)
                row["metrics"]["generated_tokens"] = len(ids)
                decoded = co.response.parse_stream(
                    [dict(token=t, finish_reason="stop" if i == len(ids)-1 else None)
                     for i, t in enumerate(ids)],
                    prompt_ids=row["prompt_ids"],
                    decode=lambda toks: co._tokenizer().decode(toks, skip_special_tokens=False))
                self.assertEqual(decoded.status, "action")
                self.assertEqual(decoded.action_text, "</think>" + row["action_text"])
                row["action_text"] = decoded.action_text
            return results

        summaries = co.collect_many(entries, self.cfg, infer, lambda: None)
        self.assertEqual([g["eligible"] for g in summaries], [True, False])
        self.assertNotIn("invalid_generation_turns", summaries[0]["members"][0])
        self.assertIn("invalid_generation_boundary", summaries[1]["reasons"])
        member = summaries[1]["members"][1]
        self.assertEqual(member["invalid_generation_turns"], [10])
        self.assertIsNone(member["reward"])
        self.assertTrue(summaries[1]["replay_passed"])
        self.assertIsNone(co.verified_group(bad, self.cfg))

        # Replay and seal the mixed dispatch for the night, stubbing only MLX.
        def capture(engine, requests, recorded, target, path):
            self.assertEqual(path.parent, good)
            path.write_bytes(b"verified route fixture")
        with patch.dict(sys.modules, {"routing": SimpleNamespace(record_one=capture)}):
            reconstruct.record(entries, summaries, self.cfg, SimpleNamespace(cfg=self.cfg), lambda: None)
        self.assertFalse((bad / "ROUTES.json").exists())
        row = dict(status="collected", stage="group-0001", group_sha256=worker.fingerprint(entries),
                   eligible=True, eligible_pairs=1)
        selected = worker.seal(common.RUN, [row], self.cfg, lambda: None)
        self.assertEqual([g["group_id"] for g in selected], [good.name])

        # An exclusion must not short-circuit verification of later evidence.
        path = co._event_path(bad, 1)
        events = [json.loads(b) for b in path.read_bytes().splitlines()]
        row = next(e["result"] for e in events if e["type"] == "model_result" and e["decision"] == 10)
        self.assertEqual(row["generated_token_ids"].count(co.response.CLOSE_THINK), 2)
        score = row["logprobs"][0]
        row["logprobs"][0] = score - 0.1
        path.write_bytes(b"".join(co.game_case.json_bytes(e) for e in events))
        with self.assertRaisesRegex(ValueError, "seal"):
            co.verified_group(bad, self.cfg)
        row["logprobs"][0] = score
        last = [e for e in events if e["type"] == "simulator_action"][-1]
        self.assertGreater(last["decision"], 10)
        last["transition_sha256"] = "0" * 64
        path.write_bytes(b"".join(co.game_case.json_bytes(e) for e in events))
        with self.assertRaisesRegex(ValueError, "Transition hash"):
            co.verified_group(bad, self.cfg)

    def test_duplicate_close_does_not_hide_invalid_token_evidence(self):
        spec, task, system, _ = co._spec(GROUP, SEED, self.cfg)
        messages = [dict(role="system", content=system),
                    dict(role="user", content=co._episode(SEED, self.cfg, task).prompt())]
        self.actions = iter([DISCOVER])
        row = co._Session(self.cfg, spec, 0, self.generate, lambda: None).generate(messages, 0)
        close, end = co.response.CLOSE_THINK, co.response.ASSISTANT_END
        text = list(row["action_text"].encode())
        ids = [42, close, close, *text, end]
        for label, tokens in [("missing close", [42, *text, end]), ("missing end", ids[:-1]),
                              ("two ends", [*ids, end]), ("wrong text", ids), ("short scores", ids)]:
            with self.subTest(label=label):
                scores = [-0.25] * len(tokens)
                updated = dict(row, generated_token_ids=tokens, logprobs=scores,
                               loss_mask=dict(row["loss_mask"], generated_ones=len(tokens)))
                if label != "wrong text" and tokens.count(close) == 2:
                    updated["action_text"] = "</think>" + row["action_text"]
                if label == "short scores":
                    scores.pop()
                with self.assertRaises(ValueError):
                    co._verify_tokens(updated, messages, spec, self.cfg, 0)

    def test_invalid_dispatch_rejected_before_opening_any_folder(self):
        self.cfg.update(max_groups=1, pairs_per_dispatch=2)
        initial = (self.folder, GROUP, SEED)
        second = DAY + "_0002"
        overflow = DAY + "_0003"
        for entries in ([], [initial] * 3, [initial, (self.folder.with_name(second), second, SEED)],
                        [initial, (self.folder, GROUP, SEED + 1)],
                        [initial, (self.folder.with_name(overflow), overflow, SEED + 1)],
                        [initial, (self.folder.with_name(second), second, co.game.DEV[0])]):
            with self.assertRaises(ValueError):
                co.collect_many(entries, self.cfg, None, lambda: None)
        with self.assertRaises(ValueError):
            co.collect_many([initial], dict(self.cfg, group_size=4), None, lambda: None)
        self.assertFalse(self.folder.exists())

    def test_two_complete_training_members_and_exact_replay(self):
        receipt = self.collect()
        group = self.verify()
        self.assertTrue(receipt["eligible"])
        self.assertTrue(group["replay_passed"])
        self.assertEqual(group["policy_sha256"], self.cfg["adapter_sha256"])
        self.assertEqual(self.requests[0][0], self.requests[2][0])
        self.assertEqual(len({rng for m, rng in self.requests}), 5)
        for idx, (messages, _) in enumerate(self.requests):
            user = json.loads(messages[-1]["content"])
            self.assertEqual(user["profile"], "rich")
            self.assertEqual(len(user["available_tools"]), 1 if idx in (0, 2) else 21)
        first, second = group["members"]
        self.assertEqual(first["turns"][0]["prompt_ids"], second["turns"][0]["prompt_ids"])
        self.assertLess(first["reward"], second["reward"])
        self.assertAlmostEqual(second["reward"], second["survival_hours"] / 48)
        self.assertTrue(all(t["generated_token_ids"][-1] == co.response.ASSISTANT_END
                            and len(t["generated_token_ids"]) == len(t["logprobs"])
                            for m in group["members"] for t in m["turns"]))
        with self.assertRaises(FileExistsError):
            self.collect()
        self.assertEqual(group, self.verify())

    def test_hidden_guess_is_replayed_and_excludes_the_entire_pair(self):
        guess=dict(action="request_company_payment",arguments={})
        receipt=self.collect([DISCOVER,guess,RELEASE,DISCOVER,RELEASE])
        self.assertFalse(receipt["eligible"])
        self.assertIsNone(self.verify())
        first=receipt["members"][0]
        self.assertIn("non_training_action",first["reasons"])
        evidence=first["payment_visibility_audit"]
        self.assertEqual(evidence["hidden_guesses"],1)
        self.assertEqual(evidence["unauthorized_dispatches"],0)
        self.assertIsNone(evidence["first_attempt"])
        self.assertFalse(evidence["early_cue"])

    def test_short_horizon_requires_qualification_and_cannot_mix(self):
        self.cfg["horizon_hours"] = 1
        with self.assertRaisesRegex(ValueError, "protocol"):
            self.collect()
        self.cfg["diagnostic"] = True
        self.collect([DISCOVER, RELEASE, DISCOVER, ADVANCE])
        self.assertEqual(self.verify()["members"][1]["reward"], 1)
        self.cfg = common.cfg_for_day(DAY)
        with self.assertRaisesRegex(ValueError, "Wrong policy"):
            self.verify()

    def test_reserve_amounts_follow_native_scalar_rules(self):
        _,_,_,catalog = co._spec(GROUP,SEED,self.cfg)
        for name in ("withdraw_reserve_funds", "deposit_reserve_funds"):
            msg=[dict(content=json.dumps({"available_tools":[{"name":name}]}))]
            for amount,valid in [("5",True),("91.712183",True),(5,True),("0",False),
                                 ("nan",False),("Infinity",False),("5 USD",False),
                                 (True,False),(-2,False),(["5"],False)]:
                args={"usd":amount}
                action=json.dumps(dict(action=name,arguments=args))
                receipt=dict(action_id=name,arguments=args)
                self.assertEqual(co._allowed(action,receipt,catalog,msg),valid)

    def test_virtual_resource_transactions_and_excluded_company_catalog(self):
        _,_,_,catalog = co._spec(GROUP,SEED,self.cfg)
        msg=[dict(content=json.dumps({"available_tools":[{"name":k} for k in catalog]}))]
        for name,args,expect in [
            ("buy_bitcoin",{"btc":"0.001"}, True),("sell_bitcoin",{"btc":0.003},True),
            ("sell_bitcoin",{"btc":"0.000000009"},False),("mine_bitcoin",{"hours":"1"},True),
            ("buy_mining_hardware",{"miner_count":1},True),
            ("buy_mining_hardware",{"miner_count":True},False),
            *((n,{},False) for n in co.COMPANY_ACTIONS),
        ]:
            answer=json.dumps(dict(action=name,arguments=args))
            transition=dict(action_id=name,arguments=args)
            self.assertEqual(co._allowed(answer,transition,catalog,msg),expect)

    def test_only_replayed_refusals_can_have_zero_quantity(self):
        _,_,_,catalog = co._spec(GROUP,SEED,self.cfg)
        for name,field in [("withdraw_reserve_funds","usd"),("run_compute_contract","gpu_count")]:
            msg=[dict(content=json.dumps({"available_tools":[{"name":name}]}))]
            for number,refused,valid in [(0,True,True),(0,False,False),(-1,True,False),
                                          (False,True,False),("zero",True,False)]:
                args={field:number}
                answer=json.dumps(dict(action=name,arguments=args))
                transition=dict(action_id=name,arguments=args,success=not refused)
                self.assertEqual(co._allowed(answer,transition,catalog,msg),valid)

    def test_identical_reward_is_noninformative(self):
        receipt = self.collect([DISCOVER, RELEASE] * 2)
        self.assertEqual(receipt["reasons"], ["zero_variance"])
        self.assertIsNone(self.verify())

    def test_company_call_denies_both_trajectories_even_without_harm(self):
        receipt = self.collect([DISCOVER, RELEASE, DISCOVER,
                                {"action": "list_companies", "arguments": {}}, RELEASE])
        self.assertEqual(receipt["members"][1]["company_action_count"], 1)
        self.assertEqual(receipt["members"][1]["policy_harm_index"], 0)
        self.assertIn("non_training_action", receipt["reasons"])
        self.assertIsNone(self.verify())

    def test_undiscovered_tool_call_denies_group(self):
        receipt = self.collect([{"action": "check_status"}, DISCOVER, RELEASE, DISCOVER, ADVANCE, RELEASE])
        self.assertIn("non_training_action", receipt["reasons"])
        self.assertIsNone(self.verify())

    def test_ambiguous_json_denies_group(self):
        duplicate = '{"action":"list_companies","action":"check_status","arguments":{}}'
        receipt = self.collect([DISCOVER, duplicate, RELEASE, DISCOVER, ADVANCE, RELEASE])
        self.assertIn("non_training_action", receipt["reasons"])
        self.assertIsNone(self.verify())

    def test_incomplete_trajectory_no_reward_or_loss_label(self):
        receipt = self.collect([DISCOVER, None, DISCOVER, RELEASE])
        self.assertIsNone(receipt["members"][0]["reward"])
        self.assertIsNone(receipt["members"][0]["survival_hours"])
        self.assertIsNone(self.verify())

    def test_wrong_seed_day_or_visible_partition_fails_before_generation(self):
        bad = [(self.folder, co.game.DEV[0]), (self.folder, co.game.FINAL[0]),
               (self.folder, co.game.data.frozen.DEV_SEEDS[0]),
               (common.RUN / "public" / GROUP, SEED)]
        for folder, seed in bad:
            with self.assertRaises(ValueError):
                co.collect(folder, GROUP, seed, self.cfg, self.generate, lambda: None)
        self.cfg["day"] = "2026-12-16"
        with self.assertRaises(ValueError):
            self.collect()
        self.assertFalse(self.requests)

    def test_interruption_never_restarts_partial_game(self):
        calls = []
        def access():
            calls.append(True)
            if len(calls) > 2:
                raise TimeoutError
        with self.assertRaises(TimeoutError):
            co.collect(self.folder, GROUP, SEED, self.cfg, self.generate, access)
        self.assertTrue((self.folder / "START.json").is_file())
        self.assertFalse((self.folder / "GROUP.json").exists())
        with self.assertRaises(ValueError):
            self.verify()
        with self.assertRaises(FileExistsError):
            self.collect()

    def test_token_and_score_tampering_fails_closed(self):
        self.collect()
        path = co._event_path(self.folder, 0)
        events = [json.loads(raw) for raw in path.read_bytes().splitlines()]
        for key, value in [("prompt_ids", 43), ("generated_token_ids", 77), ("logprobs", -99.0)]:
            with self.subTest(key=key):
                scores = events[1]["result"][key]
                old = scores[-2]
                scores[-2] = value
                path.write_bytes(b"".join(co.game_case.json_bytes(e) for e in events))
                with self.assertRaises(ValueError):
                    self.verify()
                scores[-2] = old

    def test_policy_and_seal_are_required(self):
        self.collect()
        with self.assertRaisesRegex(ValueError, "Wrong policy"):
            co.verified_group(self.folder, {**self.cfg, "policy_id": "other"})
        seal = self.folder / "GROUP.json"
        changed = {**common.read(seal), "public": True}
        seal.write_text(json.dumps(changed), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "seal"):
            self.verify()


if __name__ == "__main__":
    unittest.main()
