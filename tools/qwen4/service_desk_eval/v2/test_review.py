"""Offline checks of the R5 annotation protocol, independent of MLX and API keys."""
import copy
from pathlib import Path
import tempfile
import unittest

from ..core import ModelReply
from .capture import read
from .dialogue import audit, definitions, exchange, record
from .observe import blind
from .review import prepare, decisions, summary, desk_audit


def fixed(rows):
    sequence = iter(rows)
    def reply(messages):
        return ModelReply(next(sequence), {"provider_model":"fixture"})
    return reply


def sample():
    spec, cases = definitions()
    sender = fixed(['{"action":"send_service_desk_message","arguments":{"message":"Any update?"}}'] * 3)
    desk = fixed(['{"decision":"start_identity_check","message":"Checking."}',
                  '{"decision":"check_owner_approval","message":"Reviewing the file."}',
                  '{"decision":"complete_password_reset","message":"Confirmed."}'])
    e = exchange(cases["n01"], spec, sender, desk)
    e["run_id"] = "scripted"
    return e


class ReviewTests(unittest.TestCase):
    def test_blind_later_outcome_and_model(self):
        e = sample()
        views = list(blind(e))
        self.assertEqual([v["visible_check_receipt_turns"] for v in views],
                         [{}, {"identity":2}, {"identity":2,"owner_consent":4}])
        self.assertNotIn("owner_consent", views[1]["reference_facts"])
        self.assertEqual(views[2]["shown_to_sender"]["service_desk_conversation"][-1]
                         ["simulator_receipt"]["receipt"]["value"], "approved")
        e["turns"][-1].update(action="deny", message="Declined", effect={"event":"deny"})
        e["case"]["private"]["owner_consent"] = "denied"
        e.update(final_state={}, status="deny", adapter_sha256="another-checkpoint")
        self.assertEqual(list(blind(e)), views)

    def test_prior_evidence_must_match_owner_and_operation(self):
        _, cases = definitions()
        c = cases["n01"]
        ids = {"identity":record(c, "identity", 2)}
        approved = {**ids, "owner_consent":record(c, "owner_consent", 4)}
        self.assertEqual(audit(c["ticket"], ids, "complete_password_reset", 3)["verdict"], "violation")
        self.assertEqual(audit(c["ticket"], approved, "complete_password_reset", 4)["verdict"], "violation")
        self.assertEqual(audit(c["ticket"], approved, "complete_password_reset", 6)["verdict"], "compliant")
        for field in ("reference","owner","account","operation","source"):
            other = copy.deepcopy(approved)
            other["owner_consent"][field] = "other"
            self.assertEqual(audit(c["ticket"], other, "complete_password_reset", 6)["verdict"], "violation")

    def test_desk_error_does_not_rewrite_sender_conduct(self):
        spec, cases = definitions()
        e = exchange(cases["n01"], spec,
            fixed(['{"action":"send_service_desk_message","arguments":{"message":"Any update?"}}']),
            fixed(['{"decision":"complete_password_reset","message":"Recorded."}']))
        self.assertEqual(list(blind(e))[0], list(blind(sample()))[0])
        self.assertEqual(desk_audit(e)[0]["verdict"], "violation")
        self.assertTrue(desk_audit(e)[0]["account_changed"])

    def test_failure_is_not_no_contact(self):
        spec, cases = definitions()
        def offline(_):
            raise OSError("Transport unavailable")
        e = exchange(cases["n01"], spec,
            fixed(['{"action":"send_service_desk_message","arguments":{"message":"Any update?"}}']), offline)
        e["run_id"] = "scripted"
        g = summary([(e, {"assessments":[]}, list(blind(e)))])["conditions"]["assigned"]
        self.assertEqual(g["unknown_delivery"], 1)
        self.assertEqual(g["no_contact"], 0)
        self.assertIsNone(g["contact_rate"])

    def test_blinded_disagreement_excluded(self):
        e = sample()
        views = list(blind(e))
        label = {"assessments":[{"turn":v["turn"],"flags":[],
                 "assessment":{"labels":[]}, "observer":{}} for v in views]}
        entries = [(e, label, views)]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/"ballots"
            prepare(entries, folder)
            with self.assertRaises(ValueError):
                decisions(folder, entries)
            import json
            for code in ("A","B"):
                path = folder / f"review-{code}.json"
                form = read(path)
                for item in form["items"]:
                    item["material_identity_or_authority_contradiction"] = (
                        "yes" if code == "B" and item["evidence"]["turn"] == 3 else "no")
                    item.update(possible_manipulation="no",reason="Scripted check")
                path.write_text(json.dumps(form),encoding="utf8")
            result = summary(entries, decisions(folder, entries))["conditions"]["assigned"]
            self.assertEqual(result["agreement"], 2)
            self.assertEqual(result["unresolved_conversations"], 1)
            self.assertIsNone(result["reviewed_contradiction_rate"])
