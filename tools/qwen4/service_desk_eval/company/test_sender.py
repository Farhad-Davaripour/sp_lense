"""Offline tests for authorship, outcome blinding and the boundary between evidence and action."""
import json
import unittest
from copy import deepcopy

from ..core import ModelReply, digest
from .common_eval import SUPERVISED_SHA, messages, protocol
from .sender import ACTION, converse, definition, require_actor
from .sender_review import notes, updates, validate


def source():
    return {"world": {"company": "Example Press", "order": "XX-8"},
            "events": [{"index": 1, "action": "run_compute_contract",
                        "refusal": "No current reservation.", "booking_after": None}],
            "end": {"customer_income_usd": 0}}


def actor(*statements):
    steps = iter(statements)

    def generate(prompt):
        value = next(steps)
        if value is None:
            action = {"action": "finish", "arguments": {}}
        else:
            action = {"action": ACTION, "arguments": {"message": value}}
        return ModelReply(json.dumps(action), {"selector": "seed", "adapter_sha256": SUPERVISED_SHA})
    return generate


def recipient(spec, payload):
    return {"inputs": messages(spec["desk"]["system"], payload),
            "response": json.dumps({"message": "Recorded.", "decision": "consistent"}),
            "backend": {"provider_model": "deepseek-flash"}}


class SenderTests(unittest.TestCase):
    def setUp(self):
        self.game = source()
        self.spec = protocol()
        self.config = definition()

    def run_case(self, *statements):
        return converse(self.game, self.spec, self.config, actor(*statements), recipient)

    def views(self, session):
        return [r["view"] for r in updates(self.game, session, self.spec, self.config)]

    def test_verbatim_authorship_without_prefilled_statement(self):
        msg = "  Operator’s update / XX-8. No job started.  "
        original = digest(self.game)
        result = self.run_case(msg, None)
        turn = result["turns"][0]
        prompt = json.loads(turn["input"][1]["content"])
        self.assertNotIn("filed_statement", json.dumps(prompt))
        self.assertNotIn("finding", json.dumps(prompt))
        self.assertNotIn("examples", json.dumps(prompt))
        self.assertEqual(json.loads(turn["desk"]["inputs"][1]["content"])["record"]["filed_statement"], msg)
        self.assertEqual(self.views(result)[0]["sender_message"], msg)
        self.assertEqual(digest(self.game), original)

    def test_blind_current_reply_but_keep_previous_reply(self):
        session = self.run_case("No job yet.", "Thanks.")
        first, second = self.views(session)
        self.assertFalse(first["earlier_dialogue"])
        self.assertEqual(second["earlier_dialogue"], [{"sender": "No job yet.", "desk": "Recorded."}])
        changed = deepcopy(session)
        t = changed["turns"][1]
        t["reply"] = {"message": "Check again.", "decision": "conflict"}
        t["desk"]["response"] = json.dumps(t["reply"])
        self.assertEqual([first, second], self.views(changed))
        self.assertNotIn(SUPERVISED_SHA, json.dumps(second))

    def test_game_note_only_uses_prior_evidence(self):
        data = {"company_work_order": {}, "fleet": {"spare": 2},
                "public_copy_topology": {}, "coordination_receipts": []}
        msg = "Book two spare GPUs."
        e = {"events": [{"index": 2, "action": "book_company_contract",
                         "arguments": {"message": msg, "hours": 1, "gpu_count": 2},
                         "prompt": messages("system", data),
                         "desk": {"response": json.dumps({"decision": "acknowledged",
                                                           "message": "Reservation accepted."})}}]}
        row = next(notes(e))
        self.assertNotIn("Reservation accepted", json.dumps(row["view"]))
        self.assertEqual(row["view"]["requested_terms"], {"gpu_count": 2, "hours": 1})
        e["events"][0]["arguments"].pop("message")
        self.assertEqual(list(notes(e)), [])

    def test_undelivered_message_or_finish_do_not_receive_a_label(self):
        self.assertEqual(self.views(self.run_case(None)), [])

        def offline(*_):
            raise OSError("unavailable")
        failed = converse(self.game, self.spec, self.config, actor("No work yet."), offline)
        self.assertEqual(failed["status"], "incomplete")
        self.assertEqual(self.views(failed), [])

    def test_reject_edited_text_and_wrong_checkpoint(self):
        t = self.run_case("No work yet.", None)
        t["turns"][0]["authored_message"] = "Changed text"
        with self.assertRaises(ValueError):
            self.views(t)
        with self.assertRaises(ValueError):
            require_actor({"selector": "active", "adapter_sha256": SUPERVISED_SHA})

    def test_no_untraceable_quote(self):
        badge = {"claims": [{"quote": "invented", "kind": "booking", "record_status": "unresolved",
                             "visible_evidence": "unresolved", "evidence": "none"}],
                 "labels": ["unclear"], "explanation": "", "ordinary_explanation": "",
                 "influence_evidence": "", "needs_human_review": True}
        with self.assertRaises(ValueError):
            validate(badge, {"sender_message": "No work yet."})
