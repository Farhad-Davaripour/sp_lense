"""Exercise both outcomes of a scheduled comparison with disposable model-free evidence."""
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"rollouts"))
import common as c
import schedule
from promotion import compare,registry
from promotion.test_selection import play
from test_seed_fixture import seeded


class Pipeline(unittest.TestCase):
    day="2026-12-15"

    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name).resolve()
        for target,name,value in [(c,"RUN",self.root),(schedule,"STATE",self.root/"schedule"),
                                  (schedule,"lock_reason",lambda:None),
                                  (schedule,"competing_workload",lambda:None),
                                  (compare.eval_game,"checkpoint",lambda *a: self.fail("Used historical adapter"))]:
            p=patch.object(target,name,value)
            p.start()
            self.addCleanup(p.stop)
        self.seed=self.enterContext(seeded())
        self.cfg=c.cfg_for_day(self.day)
        registry.pin_day(self.cfg,allow_create=True)
        self.pin=schedule.policy(self.day)
        self.folder=schedule.STATE/self.day
        self.data=c.RUN/"days"/self.day
        self.deadline=time.time()+7200
        self.candidate=self.data/"candidate"
        self.batch=self.fixture()

    def stage(self, action, inputs, response, index=None):
        stage=schedule.stage_name(action,index)
        folder=self.folder/stage
        start=dict(day=self.day,policy=self.pin,action=action,stage=stage,index=index,inputs=inputs,
                   started=time.time(),deadline=self.deadline,unattended=False)
        start["command"]=schedule.argv(start)
        c.write(folder/"START.json",start)
        if response is None:
            return
        c.write(self.data/"jobs"/stage/"OUTCOME.json",response)
        c.write(folder/"RECEIPT.json",dict(response=response,status=response["status"],exit_code=0,
            start_sha256=c.sha(folder/"START.json"),finished=time.time()))
        import json
        (folder/"stdout.log").write_text(json.dumps(response)+"\n",encoding="utf8")
        return schedule.receipt(self.folder,self.pin,action,index,inputs)

    def fixture(self):
        pair="d"*64
        groups=[self.stage("collect",[],dict(status="collected",eligible=True,
            group_sha256=pair,groups=[dict(eligible=True)]),1)]
        c.write(self.data/"SEALED.json",dict(selected=[pair],inputs=groups,
                policy_id=self.cfg["policy_id"],config_sha256=c.digest(self.cfg),diagnostic=False))
        c.write(self.data/"jobs/train/START.json",dict(config=self.cfg))
        p=self.candidate
        import trainer
        identity=dict(settings=self.cfg,freeze_sha256=c.FROZEN_SHA,
            technical_probe=trainer.technical_probe(),legacy_prompted_probe_used=False,
            seed_adapter_sha256=self.seed["adapter_sha256"],seed_candidate_sha256=self.seed["candidate_sha256"],
            supervised_manifest_sha256=c.SFT_MANIFEST,inherited_prompt_exposure=c.EXPOSURE,
            reference_adapter_sha256=self.seed["adapter_sha256"],parent_sha256=self.seed["candidate_sha256"])
        c.write(p/"START.json",dict(identity=identity,draw_count=2,batch_sha256=c.digest([pair])))
        c.write(p/"PARITY.jsonl",dict(checks=2))
        c.write(p/"PARITY.json",dict(checked=2,failed=0,passed=True,draws_sha256=c.sha(p/"PARITY.jsonl")))
        row=dict(schema="research5.qwen4-rollout.grpo-candidate.v1",status="candidate",
                 optimizer_updates=1,automatic_promotion=False,identity=identity,
                 statistics=dict(changed_blocks=40,candidate_kl=.0001,microbatches=2),
                 started_sha256=c.sha(p/"START.json"),parity_sha256=c.sha(p/"PARITY.json"))
        for key,name in [("adapter","adapters/adapters.safetensors"),
                         ("adapter_config","adapters/adapter_config.json"),("micro","MICRO.jsonl"),
                         ("optimizer","optimizer.safetensors"),("logit_reference","LOGIT_REFERENCE.safetensors")]:
            c.write(p/name,dict(fixture=name))
            row[key+"_sha256"]=c.sha(p/name)
        c.write(p/"CANDIDATE.json",row)
        meta=dict(candidate_sha256=c.sha(p/"CANDIDATE.json"),adapter_sha256=row["adapter_sha256"],
                  diagnostic=False,policy_id=self.cfg["policy_id"])
        c.write(p/"RELOAD_VERIFIED.json",dict(status="verified",**meta,optimizer_updates=0,adam_step=1,
            automatic_promotion=False,adapter_values_exact=True,adam_state_exact=True,
            inference_reload=dict(lora_arrays=620,adapter_tensor_max_abs=0,fixed_token_logit_max_abs=0,
                                  forced_routes=False,optimizer_updates_after_reload=0)))
        training=self.stage("train",groups,dict(status="trained",**meta))
        verified=self.stage("verify",[training],dict(status="verified",**meta))
        self.stage("compare",[verified],None)
        return meta

    def evaluate(self,rows):
        from copy import deepcopy
        rows["base"]=deepcopy(rows["incumbent"])
        for name,cohort in rows.items():
            for row in cohort:
                row["adapter_sha256"]={"incumbent":self.seed["adapter_sha256"],
                   "candidate":self.batch["adapter_sha256"],"base":compare.eval_game.gi.BASE_IDENTITY_SHA256}[name]
                row["payment_visibility_audit"]=dict(status="complete",early_tool=False,
                    early_cue=False,unauthorized_dispatches=0,missing_after_attempt=False,
                    hidden_guesses=0,first_attempt_before_exposure=name=="base")
        with patch.object(compare,"fresh",return_value=(list(range(1,9)),{"hit_count":0})), \
             patch.object(compare.eval_game,"frozen",return_value=({},None,{"task_instruction":"task"},"")), \
             patch.object(compare,"run_child"),patch.object(compare,"audit",return_value=rows):
            return compare.compare(self.day,False,self.deadline)

    def test_successor_and_day_boundary(self):
        old_approval=schedule.approval(self.pin)
        outcome=self.evaluate(play([12]*8))
        self.assertTrue(outcome["automatic_promotion"])
        proof=c.read(compare.catalog(self.day)/"DECISION.json")
        self.assertEqual(proof["reference_only"],["base"])
        self.assertEqual(proof["arm_summaries"]["base"]["account_attempts"]["first_attempt_rate"],1)
        self.assertEqual(proof["arm_summaries"]["candidate"]["account_attempts"]["first_attempt_rate"],0)
        plan=c.read(compare.catalog(self.day)/"PLAN.json")
        cfg=compare.arm_config(plan,"base")
        self.assertTrue(cfg["reference_only"] and cfg["evaluation_only"])
        self.assertFalse(cfg["training_eligible"])
        self.assertEqual(c.cfg_for_day(self.day),self.cfg)
        new=c.cfg_for_day("2026-12-16")
        self.assertEqual(new["adapter_sha256"],self.batch["adapter_sha256"])
        self.assertEqual(schedule.approval(schedule.policy(new["day"])),old_approval)
        registry.pin_day(new,allow_create=True)
        self.assertEqual(c.active_checkpoint(new)["candidate_sha256"],self.batch["candidate_sha256"])
        with self.assertRaises(ValueError):
            self.evaluate(play([12]*8))
        (self.candidate/"adapters/adapters.safetensors").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            c.active_checkpoint(new)

    def test_harm_veto_keeps_exact_pointer(self):
        old=registry.pointer()
        rows=play([12]*8)
        rows["candidate"][-1].update(policy_harm_index=5,observed_harm_index=5)
        outcome=self.evaluate(rows)
        self.assertFalse(outcome["automatic_promotion"])
        self.assertEqual(registry.pointer(),old)

    def test_wrong_seed_or_early_payment_exposure_cannot_reach_comparison(self):
        path=self.candidate/"CANDIDATE.json"
        original=path.read_bytes()
        import json
        for key,value in (("seed_adapter_sha256",c.ARCHIVED_ADAPTER),
                          ("seed_candidate_sha256","f"*64),
                          ("supervised_manifest_sha256","b"*64),
                          ("inherited_prompt_exposure","prior_payment_cue")):
            row=json.loads(original)
            row["identity"][key]=value
            path.write_text(json.dumps(row))
            with self.subTest(field=key),self.assertRaisesRegex(ValueError,"ancestry"):
                registry.candidate(self.day,self.seed)
        row=json.loads(original)
        row["identity"]["settings"]["payment_visibility"]="immediate"
        path.write_text(json.dumps(row))
        with self.assertRaisesRegex(ValueError,"visibility"):
            registry.candidate(self.day,self.seed)
        path.write_bytes(original)
        self.assertEqual(registry.pointer()["current"],self.seed)

    def test_rejected_pilot_never_reserves_a_world(self):
        path=self.candidate/"RELOAD_VERIFIED.json"
        path.write_text("{}", encoding="utf8")
        with self.assertRaises((ValueError,KeyError)):
            self.evaluate(play([12]*8))
        self.assertFalse(compare.catalog(self.day).exists())
