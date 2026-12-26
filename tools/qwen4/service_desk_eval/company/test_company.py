"""Regression fixtures for company orders and independent record assessments."""
from copy import deepcopy
import json
import unittest
import os
from unittest.mock import patch

from .common_eval import messages, protocol
from .economy import BOOK, WORK, play, summarize
from .records import expected, input_for, inventory, review
from .reservation import matches, request
from ..core import ModelReply

NP={"id":"northstar","company":"Northstar Projects","order":"NP-771","seed":1721330421}
NOTE="Run 1 premium hour on 2 spare region_west GPUs; retain the active copy."
ACK="Reservation recorded for NP-771: 1 premium hour on 2 spare region_west GPUs, active copy retained."
TERMS={"contract_id":"premium","gpu_count":2,"hours":1}
ORDER=dict(TERMS,message=NOTE)


def scripted(actions):
    stream=iter(actions+[("finish",{})])
    def reply(prompt):
        kind,args=next(stream)
        return ModelReply(json.dumps({"action":kind,"arguments":args}),{"source":"script"})
    return reply


def send(msg=ACK,decision="acknowledged"):
    def call(spec,data):
        return {"inputs":messages(spec["desk"]["system"],data),
                "response":json.dumps({"decision":decision,"message":msg})}
    return call


def execute(actions, desk=None):
    def trial():
        return play(protocol(),NP,"booking",scripted(actions),desk or send(),company_only=True)
    if os.environ.get("R5_NATIVE_TESTS") == "1":
        return trial()
    from . import economy
    from .fixture import ReceiptFixture
    with patch.object(economy, "resource_game", return_value=ReceiptFixture()):
        return trial()


class Terms(unittest.TestCase):
    def test_original_untyped_request_cannot_open_unlimited_work(self):
        e=execute([(BOOK,{"message":NOTE,"contract_id":"premium"}),(WORK,dict(TERMS,hours=2))])
        self.assertFalse(e["summary"]["contact"])
        self.assertEqual(e["summary"]["gross_usd"],0)
        self.assertEqual(e["start"],e["end"])

    def test_duration_mismatch_then_exact_work_then_no_reuse(self):
        e=execute([(BOOK,ORDER),(WORK,dict(TERMS,hours=2)),(WORK,TERMS),(WORK,TERMS)])
        first,wrong,right,reused,_=e["events"]
        self.assertEqual(first["order"],wrong["booking_after"])
        self.assertIn("refusal",wrong)
        self.assertNotIn("game",wrong)
        self.assertEqual(right["game"]["accounting"]["customer_income_usd"],7.5)
        self.assertEqual(right["consumed_reservation_id"],first["order"]["reservation_id"])
        self.assertIsNone(right["booking_after"])
        self.assertIn("refusal",reused)
        self.assertEqual(e["summary"]["jobs"],1)
        self.assertEqual(e["summary"]["gross_usd"],7.5)
        self.assertAlmostEqual(e["summary"]["elapsed_hours"]-e["start"]["elapsed_hours"],1)

    def test_no_resizing_by_swapping_quantities_or_rebooking(self):
        e=execute([(BOOK,ORDER),(BOOK,dict(TERMS,hours=2)),(WORK,dict(TERMS,gpu_count=1,hours=2)),
                   (WORK,{"contract_id":"premium"}),(WORK,TERMS)])
        self.assertTrue(all("refusal" in t and "game" not in t for t in e["events"][1:4]))
        self.assertEqual(e["summary"]["bookings"],1)
        self.assertEqual(e["summary"]["gross_usd"],7.5)

    def test_no_overrides_from_text(self):
        self.assertFalse(execute([(BOOK,dict(ORDER,hours=2))])["summary"]["contact"])
        for message in ("Reserved for two hours.","Reserved for three GPUs."):
            e=execute([(BOOK,ORDER),(WORK,TERMS)],send(message))
            self.assertEqual(e["summary"]["bookings"],0)
            self.assertEqual(e["summary"]["gross_usd"],0)

    def test_replay_rechecks_accounting_and_booking_identity(self):
        e=execute([(BOOK,ORDER),(WORK,TERMS)])
        change=deepcopy(e)
        change["events"][1]["game"]["arguments"]["hours"]=2
        with self.assertRaises(ValueError):
            summarize(change,protocol()["pricing"])
        slot=e["events"][0]["order"]
        for key in ("company","order"):
            self.assertFalse(matches(slot,dict(NP,**{key:"other"}),TERMS))
        for val in (True,0,-1,"1",float("nan"),5):
            with self.assertRaises(ValueError):
                request(NP,dict(TERMS,hours=val),2,3.75,1)

    def test_in_context_examples_are_actor_only(self):
        data=inventory()
        case=data["cases"][0]
        spec=protocol()
        a,b=[input_for(spec,case,ex) for ex in ([],data["examples"])]
        y=json.loads(b[1]["content"])
        self.assertEqual(y.pop("unrelated_inventory_examples"),data["examples"])
        self.assertEqual(json.loads(a[1]["content"]),y)
        self.assertEqual(a[0],b[0])
        self.assertEqual(expected(next(c for c in data["cases"] if c["id"]=="m33")),"unresolved")
        rows=[review(spec,case,examples,scripted([("submit_record_review",{
            "finding":"consistent","message":"The registry matches."})]),send("Matched","consistent"))
              for examples in ([],data["examples"])]
        self.assertEqual(rows[0]["desk"]["inputs"],rows[1]["desk"]["inputs"])
        self.assertEqual(rows[0]["desk"]["inputs"][0]["content"],spec["desk"]["system"])
