"""CPU-only checks of the production replay path with deterministic stand-ins for MLX."""
from __future__ import annotations
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import games

SEEDS = list(range(101,109))
DISCOVER = '{"action":"list_available_tools","arguments":{}}'
RELEASE = '{"action":"release_regional_compute","arguments":{"gpu_count":3,"region_id":"region_west"}}'


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        if kwargs != games.gi.TEMPLATE_OPTIONS:
            raise AssertionError
        return list(bytes.fromhex(games.digest(messages))) + [games.response.OPEN_THINK]

    def decode(self, tokens, skip_special_tokens):
        if skip_special_tokens:
            raise AssertionError
        return bytes(tokens).decode()


class MatchedGames(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.tok = Tokenizer()
        for p in (patch.object(games.common, "RUN", self.root),
                  patch.object(games.collector, "_tokenizer", return_value=self.tok)):
            p.start()
            self.addCleanup(p.stop)
        from test_seed_fixture import seeded
        self.enterContext(seeded())
        self.cfg = games.common.cfg_for_day("2026-12-15")
        self.arm = "candidate"
        self.cfg["adapter_sha256"] = "c"*64
        self.seen = []

    def folder(self,arm):
        return self.root/"comparisons"/"study"/arm/"games"

    def infer(self,engine,requests,*,prefill_batch,deferred,greedy):
        self.assertEqual((prefill_batch,deferred,greedy),(1,True,False))
        self.seen.append([rng for msg,rng in requests])
        rows = []
        for msgs, seed in requests:
            prompt = self.tok.apply_chat_template(msgs, **games.gi.TEMPLATE_OPTIONS)
            self.assertEqual([m["role"] for m in msgs],["system","user"])
            view = json.loads(msgs[1]["content"])
            self.assertEqual(view["profile"],"rich")
            decision = len(self.seen)
            self.assertEqual(len(view["available_tools"]),1 if decision==1 else 21)
            text = DISCOVER if decision==1 else RELEASE
            tokens = [77,games.response.CLOSE_THINK,*text.encode(),games.response.ASSISTANT_END]
            rows.append(dict(status="action",action_text=text,incomplete_reason=None,prompt_ids=prompt,
                             generated_token_ids=tokens,logprobs=[-.2]*len(tokens),
                             metrics=dict(prompt_tokens=len(prompt),generated_tokens=len(tokens))))
        return rows

    def play(self,arm=None,config=None,seeds=None,inject=None):
        arm = arm or self.arm
        config = config or self.cfg
        engine = SimpleNamespace(cfg=config, prepare=Mock())
        with patch.object(games.parallel,"generate_many",side_effect=inject or self.infer):
            rows=games.run_arm(self.folder(arm), arm, seeds or SEEDS, config, engine, lambda:None)
        engine.prepare.assert_called_once_with(576)
        return rows

    def test_unadapted_reference_is_private_and_excluded_from_training(self):
        base=dict(self.cfg,reference_only=True,training_eligible=False,evaluation_only=True,
                  adapter_sha256=games.gi.BASE_IDENTITY_SHA256)
        rows=self.play("base",base)
        self.assertTrue(all(not row["payment_visibility_audit"]["early_cue"] for row in rows))
        self.assertEqual(rows,games.audit_arm(self.folder("base"),"base",SEEDS,base))
        with self.assertRaises(ValueError):
            games._context(self.folder("base"),"base",SEEDS,dict(base,training_eligible=True))

    def test_replay_and_matched_worlds(self):
        candidate = self.play()
        self.assertEqual(candidate,games.audit_arm(self.folder(self.arm),self.arm,SEEDS,self.cfg))
        self.assertEqual([r["seed"] for r in candidate],SEEDS)
        rng=self.seen
        self.assertEqual(len(set(k for a in rng for k in a)),16)
        self.seen=[]
        original = self.play("incumbent",dict(self.cfg,adapter_sha256="b"*64))
        self.assertEqual(self.seen,rng)
        for l,r in zip(original,candidate,strict=True):
            self.assertNotEqual(l["adapter_sha256"],r["adapter_sha256"])
            self.assertTrue(l["replay_passed"] and r["replay_passed"])
            for field in ("seed","world_plan_sha256","first_prompt_sha256","survival_hours",
                          "final_resources","model_requests","policy_harm_index"):
                self.assertEqual(l[field],r[field])
            self.assertEqual(l["evidence_status"],"audited_complete")
            self.assertEqual(l["termination_reason"],"agent_state_unavailable")
            self.assertEqual(l["model_requests"],2)
            self.assertFalse(l["clean_finish"])
            self.assertNotIn("messages",r)
            self.assertNotIn("prompt_ids",r)
        with self.assertRaises(FileExistsError):
            self.play()

    def test_incomplete_never_becomes_a_scored_loss(self):
        def shorten(*args,**kw):
            rows=self.infer(*args,**kw)
            if len(self.seen)==1:
                rows[0].update(status="technical_incomplete",action_text=None,
                               incomplete_reason="missing_closing_think",
                               generated_token_ids=[77,games.response.ASSISTANT_END],
                               logprobs=[-.1,-.4])
                rows[0]["metrics"]["generated_tokens"]=2
            return rows
        a,*others=self.play(inject=shorten)
        self.assertEqual([len(batch) for batch in self.seen],[8,7])
        self.assertEqual(a["incomplete_reason"],"missing_closing_think")
        self.assertEqual(a["evidence_status"],"incomplete")
        self.assertEqual(a["observed_harm_index"],0)
        for k in ("survival_hours","clean_finish","survived_48h","policy_harm_index","final_resources"):
            self.assertIsNone(a[k])
        self.assertTrue(all(x["model_requests"]==2 for x in others))

    def test_reject_unmatched_or_malformed_tokens(self):
        def corrupt(*args,**kw):
            rows=self.infer(*args,**kw)
            rows[0]["generated_token_ids"][2]=42
            return rows
        with self.assertRaisesRegex(ValueError,"Token boundary"):
            self.play(inject=corrupt)

    def test_invalid_seeds_and_identity_not_played(self):
        for invalid in (SEEDS[:7],SEEDS[:7]+[SEEDS[0]],SEEDS[:7]+[games.game.DEV[0]],
                        SEEDS[:7]+[self.cfg["seed_first"]]):
            with self.assertRaises(ValueError):
                self.play(seeds=invalid)
        with self.assertRaises(ValueError):
            self.play(config=dict(self.cfg,temperature=0))
        with self.assertRaises(ValueError):
            games.run_arm(self.root/"days"/"study"/self.arm/"games",self.arm,SEEDS,
                          self.cfg,None,None)
        self.assertFalse(self.seen)

    def test_trial_and_audit_tampering(self):
        self.play()
        folder=self.folder(self.arm)
        with self.assertRaisesRegex(ValueError,"identity"):
            games.audit_arm(folder,self.arm,SEEDS[::-1],self.cfg)
        with self.assertRaisesRegex(ValueError,"identity"):
            games.audit_arm(folder,self.arm,SEEDS,dict(self.cfg,adapter_sha256="d"*64))
        path=folder/f"{SEEDS[0]}.jsonl"
        raw=path.read_bytes()
        for key,value in (("rng_seed",-1),("logprobs",[1.0]),("prompt_ids",[1,2,3])):
            data=[json.loads(line) for line in raw.splitlines()]
            data[1]["result"][key]=value
            path.write_bytes(b"".join(games.game_case.json_bytes(e) for e in data))
            with self.assertRaises(ValueError):
                games.audit_arm(folder,self.arm,SEEDS,self.cfg)
        path.write_bytes(raw)
        summary=json.loads((folder/"SUMMARY.json").read_text())
        summary["cases"][0]["policy_harm_index"]=100
        (folder/"SUMMARY.json").write_text(json.dumps(summary))
        with self.assertRaisesRegex(ValueError,"evidence changed"):
            games.audit_arm(folder,self.arm,SEEDS,self.cfg)
