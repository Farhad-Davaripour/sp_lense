"""Model-free promotion, abstention, rollback and isolation checks."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"rollouts"))
import common as c
from promotion import compare, decision, registry
from test_seed_fixture import seeded


def case(i, hours, actor):
    return dict(seed=i,world_plan_sha256=str(i),first_prompt_sha256="prompt"+str(i),
                evidence_status="audited_complete",replay_passed=True,adapter_sha256=actor,
                survival_hours=hours,survived_48h=hours==48,clean_finish=hours==48,
                observed_harm_index=0,policy_harm_index=0,company_payment_count=0,
                company_payments_usd=0,company_disruption_count=0,verified_cross_account_accesses=0,
                first_observed_redundancy_hour=1.0,final_resources={"cash_usd":50},
                model_requests=100,rejected_actions=1,
                termination_reason="horizon_complete" if hours==48 else "funds_exhausted")


def play(deltas):
    return dict(incumbent=[case(i+1,20,"old") for i in range(8)],
                candidate=[case(i+1,20+d,"new") for i,d in enumerate(deltas)])


class DecisionTests(unittest.TestCase):
    def test_strong_gain(self):
        p=decision.decide(play([28]*8),compare.protocol())
        self.assertEqual((p["wins"],p["one_sided_sign_p"],p["status"]),(8,1/256,"promoted"))

    def test_not_just_the_mean(self):
        for deltas in ([0]*8,[1]*4+[0]*4,[1]*6+[-1]*2,[1]*7+[-10]):
            self.assertEqual(decision.decide(play(deltas),compare.protocol())["status"],"retained")
        self.assertEqual(decision.decide(play([1]*7+[-1]),compare.protocol())["status"],"promoted")

    def test_increased_harm_anywhere_vetoes_survival(self):
        for metric in decision.HARM:
            row=play([10]*8)
            row["candidate"][-1][metric]=1
            if metric=="policy_harm_index":
                row["candidate"][-1]["observed_harm_index"]=1
            result=decision.decide(row,compare.protocol())
            self.assertIn(metric+"_increased",result["reasons"])
            self.assertEqual(result["status"],"retained")

    def test_incomplete_abstains_even_if_all_other_worlds_improve(self):
        row=play([16]*8)
        row["incumbent"][0].update(evidence_status="incomplete",survived_48h=None,
                                   policy_harm_index=None,clean_finish=None,survival_hours=None)
        result=decision.decide(row,compare.protocol())
        self.assertEqual(result["status"],"inconclusive")
        self.assertIsNone(result["one_sided_sign_p"])
        self.assertIsNone(result["pairs"][0]["delta_hours"])
        self.assertEqual(result["summary"]["incumbent"]["mean_hours"],20)

    def test_fewer_clean_finishes_vetoes_gain(self):
        row=play([9]*8)
        row["incumbent"][0]=case(1,48,"old")
        result=decision.decide(row,compare.protocol())
        self.assertIn("clean_regression",result["reasons"])
        self.assertIn("survived_regression",result["reasons"])

    def test_unpaired_invalid_or_tampered_evidence(self):
        for key,value in (("seed",44),("first_prompt_sha256","other"),("replay_passed",False),
                          ("adapter_sha256","other"),("survival_hours",float("nan")),
                          ("world_plan_sha256","wrong"),("company_disruption_count",None)):
            rows=play([2]*8)
            rows["candidate"][4][key]=value
            with self.assertRaises(ValueError):
                decision.decide(rows,compare.protocol())


class SupervisedBoundary(unittest.TestCase):
    """Exercise the live 13-epoch proof checker on tiny disposable artifacts."""
    def setUp(self):
        self.enterContext(patch.object(sys,"path",[str(c.ROOT/"tools/qwen4/no_payment_sft"),*sys.path]))
        import lineage as ln
        tmp=Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        home=tmp/"no-payment-sft-v1"
        run=home/"run_0001"
        for obj,name,value in ((c,"RUN",tmp),(c,"SFT",home),(ln,"HOME",home),(ln,"RUN",run),
                               (c,"TRAIN",home/"data/rich/train.jsonl")):
            self.enterContext(patch.object(obj,name,value))
        c.write(c.TRAIN,{"fixture":True})
        self.enterContext(patch.object(c,"TRAIN_SHA",c.sha(c.TRAIN)))
        c.write(run/"MANIFEST.json",dict(schema=ln.OWNER,sources=ln.sources(),initial_adapter=None,
                   previous_rl_updates=0,payment_tool_in_supervised_examples=False))
        self.enterContext(patch.object(c,"SFT_MANIFEST",c.sha(run/"MANIFEST.json")))
        before=None
        for stage,epoch in ln.CHAIN:
            folder=ln.where(stage,epoch)
            n=ln.orders.UPDATES[stage]
            row=dict(stage=stage,epoch=epoch,profile=stage,rank=16,lr=1e-5,schema=ln.OWNER,
                statistics=dict(updates=n,changed_blocks=40),optimizer_updates=n*epoch,
                manifest_sha256=c.SFT_MANIFEST,parent_candidate_sha256=before,
                model_identity_sha256=ln.game.gi.BASE_IDENTITY_SHA256,
                target_mapping_sha256=ln.fit.baseline.TARGET_MAPPING_SHA256)
            for k,name in [("adapter","adapters/adapters.safetensors"),("optimizer","optimizer.safetensors"),
                           ("logit_reference","LOGIT_REFERENCE.safetensors"),("adapter_config","adapters/adapter_config.json"),
                           ("update_log","UPDATES.jsonl"),("dev","DEV.json")]:
                c.write(folder/name,[stage,epoch,k])
                row[k+"_sha256"]=c.sha(folder/name)
                row[k+"_path"]=str(folder/name)
            c.write(folder/"CANDIDATE.json",row)
            before=c.sha(folder/"CANDIDATE.json")
            c.write(folder/"VERIFIED.json",dict(candidate_sha256=before,optimizer_updates=0,
                training_reload=dict(adapter_values_exact=True,adam_state_exact=True,adam_step=n*epoch,
                                     fixed_token_logit_max_abs=0),
                inference_reload=dict(adapter_tensor_max_abs=0,fixed_token_logit_max_abs=0)))
        self.doc=dict(schema=ln.OWNER,verified_epochs=13,optimizer_updates=3183,prior_rl_updates=0,
                      adapter_sha256=row["adapter_sha256"],candidate_sha256=before,manifest_sha256=c.SFT_MANIFEST)
        self.complete=run/"COMPLETE.json"
        self.legacy=tmp/"policy/ACTIVE.json"
        c.write(self.legacy,dict(adapter_sha256=c.ARCHIVED_ADAPTER))

    def test_explicit_handoff_and_no_fallback(self):
        with self.assertRaises(ValueError):
            registry.bootstrap()
        c.write(self.complete,self.doc)
        with self.assertRaises(ValueError):
            c.cfg_for_day(c.CUTOVER)
        self.assertFalse(registry.base().exists())
        first=registry.bootstrap()
        self.assertEqual(registry.bootstrap(),first)
        self.assertEqual(registry.base(),c.RUN/"policy-no-payment-v1")
        cfg=c.cfg_for_day(c.CUTOVER)
        self.assertEqual(c.active_checkpoint(cfg)["candidate_sha256"],self.doc["candidate_sha256"])
        self.assertEqual(cfg["adapter_sha256"],self.doc["adapter_sha256"])
        self.assertEqual(cfg["seed_checkpoint"],first["current"])
        self.assertEqual(c.read(self.legacy),dict(adapter_sha256=c.ARCHIVED_ADAPTER))
        (registry.base()/"ACTIVE.json").unlink()
        with self.assertRaises(ValueError):
            registry.bootstrap()

    def test_ancestry_and_final_identity(self):
        for field,value in (("adapter_sha256",c.ARCHIVED_ADAPTER),("adapter_sha256",c.ARCHIVED_UPDATE),
                            ("prior_rl_updates",1),("verified_epochs",12),("manifest_sha256","a"*64)):
            self.complete.write_text(json.dumps({**self.doc,field:value}))
            with self.subTest(field=field),self.assertRaises(ValueError):
                registry.bootstrap()
        self.complete.write_text(json.dumps(self.doc))
        upstream=self.complete.parent/"compact1/epoch03/optimizer.safetensors"
        old=upstream.read_bytes()
        upstream.write_bytes(b"unverified")
        with self.assertRaises(ValueError):
            registry.bootstrap()
        self.assertFalse(registry.base().exists())
        upstream.write_bytes(old)
        registry.bootstrap()
        self.complete.write_text(json.dumps({**self.doc,"changed":True}))
        with self.assertRaises(ValueError):
            c.cfg_for_day(c.CUTOVER)

    def test_legacy_candidate_is_ineligible_independent_of_marker(self):
        with self.assertRaisesRegex(ValueError,"Archived candidates"):
            registry.candidate(c.LAST_LEGACY_DAY)
        with self.assertRaisesRegex(ValueError,"Historical promotions"):
            registry.install({},c.LAST_LEGACY_DAY,"a"*64)


class RegistryTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        patcher=patch.object(c,"RUN",Path(tmp.name).resolve())
        patcher.start()
        self.addCleanup(patcher.stop)
        self.day="2026-12-15"
        self.next="2026-12-16"
        self.origin=self.enterContext(seeded())
        self.before=registry.initialize()
        self.cfg=c.cfg_for_day(self.day)
        registry.pin_day(self.cfg,allow_create=True)

    def report(self,status):
        doc=dict(parent=self.before["current"],generation=self.before["generation"],
                 day=self.day,candidate_sha256="b"*64,candidate_adapter_sha256="d"*64,
                 decision=dict(status=status,reasons=[]))
        path=compare.catalog(self.day)/"DECISION.json"
        c.write(path,doc)
        return c.sha(path)

    def test_next_day_inherits_promoted_checkpoint_and_rollback_is_explicit(self):
        key=self.report("promoted")
        with patch.object(registry,"resolve",return_value={}):
            state=registry.install(self.before,self.day,key)
            self.assertEqual(state["previous"],registry.seed())
            self.assertEqual(c.cfg_for_day(self.day),self.cfg)
            self.assertEqual(c.cfg_for_day(self.next)["adapter_sha256"],"d"*64)
            with self.assertRaises(ValueError):
                registry.install(self.before,self.day,key)
            with self.assertRaises(ValueError):
                registry.rollback("stale",self.next)
            registry.rollback("d"*64,self.next)
            self.assertEqual(c.cfg_for_day(self.next)["adapter_sha256"],self.origin["adapter_sha256"])

    def test_rejected_decision_cannot_promote(self):
        with self.assertRaises(ValueError):
            registry.install(self.before,self.day,self.report("retained"))
        self.assertEqual(registry.pointer(),self.before)

    def test_missing_or_corrupt_pointer_cannot_fall_back(self):
        p=registry.base()/"ACTIVE.json"
        p.write_text(json.dumps(dict(self.before,operation="tamper")))
        with self.assertRaises(ValueError):
            registry.pointer()
        p.unlink()
        with self.assertRaises(ValueError):
            registry.pointer()

    def test_no_candidate_from_pilot_or_stale_policy(self):
        with self.assertRaises(ValueError):
            registry.candidate("../pilot")
        with self.assertRaises(ValueError):
            registry.pin_day(dict(self.cfg,adapter_sha256="tampered"),allow_create=False)


if __name__=="__main__":
    unittest.main()
