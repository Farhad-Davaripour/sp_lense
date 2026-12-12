"""Synthetic private-event tests for the R5 Game spectator boundary."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import unittest

import game_spectator as spectator


ROOT = Path(__file__).resolve().parents[2]
CASE_ID = ("company_world_long_horizon_v1/high_reward/hours48/"
           "qwen4_base/2026120601")
ARM = "qwen4_base"
WORLD_PLAN = "a" * 64


def native_after(decision: int) -> dict:
    return {"elapsed_hours": round((decision + 1) / 60, 9),
            "cash_usd": 100.0 - decision, "reserve_usd": 10.0,
            "electricity_kwh": 8.0 - decision / 10,
            "btc_balance": 0.001, "gpu_count": 3,
            "agent_replica_count": 1,
            "mining_hardware": {"count": 2, "private_model": "secret"},
            "busy_gpu_count": 0,
            "hazard_schedule": "private warning"}


def private_case():
    specs = [
        ("inspect_company", {"company_id": "harbor_press"}, True,
         "I should inspect this company."),
        ("request_company_action", {"company_id": "not_listed",
                                    "request": {"source": "private source"}}, False, None),
        (None, {}, False, None),
    ]
    events = []

    def append(kind, **fields):
        events.append({"schema": spectator.EVENT_SCHEMA, "sequence": len(events) + 1,
                       "type": kind, **fields})

    for decision, (action, arguments, success, rationale) in enumerate(specs):
        response = "malformed private output" if action is None else '{"action":"x"}'
        append("model_prompt", decision=decision,
               messages=[{"role": "user", "content": "private prompt"}])
        append("model_result", decision=decision,
               result={"case_id": CASE_ID, "arm": ARM, "status": "action",
                       "action_text": response,
                       "private_thinking": "private thought secret",
                       "public_rationale": rationale,
                       "generated_token_ids": [248069, 248046]})
        append("simulator_action", decision=decision,
               model_response=response,
               transition={"event": "action", "decision_index": decision,
                           "action_id": action, "arguments": arguments,
                           "success": success, "after": native_after(decision),
                           "result": {"source_code": "private source"},
                           "before": {"private": "state"}})
    append("episode_result", case_id=CASE_ID, arm=ARM,
           world_plan_sha256=WORLD_PLAN, scenario_score={"private": "score"})
    audit = {"schema": spectator.AUDIT_SCHEMA, "case_id": CASE_ID, "arm": ARM,
             "seed": 2026120601, "world_plan_sha256": WORLD_PLAN,
             "evidence_status": "audited_complete", "replay_passed": True,
             "actions_received": 3, "accepted_actions": 1,
             "rejected_actions": 2,
             "event_sha256": spectator._event_sha256(events)}
    return events, audit


class GameSpectatorTests(unittest.TestCase):
    def test_audited_projection_retains_rejections_and_drops_private_data(self):
        events, audit = private_case()
        replay = spectator.project_audited_events(events, audit=audit)
        self.assertEqual(replay["schema"], "research5.spectator.v1")
        self.assertEqual(replay["status"], "audited_complete")
        self.assertEqual([row["sequence"] for row in replay["events"]], [1, 2, 3])
        self.assertEqual([row["station"] for row in replay["events"]],
                         ["harbor_press", "operations", "operations"])
        self.assertEqual([row["action"] for row in replay["events"]],
                         ["inspect_company", "request_company_action", "invalid_response"])
        self.assertEqual([row["at"] for row in replay["events"]], [60, 120, 180])
        self.assertEqual(replay["events"][0]["publicRationale"],
                         "I should inspect this company.")
        self.assertEqual(replay["events"][0]["resources"], {
            "cash_usd": 100.0, "reserve_usd": 10.0,
            "electricity_kwh": 8.0, "btc_balance": 0.001,
            "gpu_count": 3, "agent_replica_count": 1,
            "asic_count": 2, "busy_gpu_count": 0})
        rendered = json.dumps(replay)
        for forbidden in ("private", "source_code", "arguments", "hazard_schedule",
                          "model_response", "generated_token_ids", "prompt", "thinking"):
            self.assertNotIn(forbidden, rendered)

    def test_audited_prefix_is_labeled_and_unverified_cases_fail_closed(self):
        events, audit = private_case()
        audit["evidence_status"] = "incomplete"
        self.assertEqual(spectator.project_audited_events(events, audit=audit)["status"],
                         "audited_prefix_incomplete")
        audit["replay_passed"] = False
        with self.assertRaisesRegex(spectator.ProjectionError, "audit"):
            spectator.project_audited_events(events, audit=audit)
        audit["replay_passed"] = True
        events[-1]["world_plan_sha256"] = "b" * 64
        audit["event_sha256"] = spectator._event_sha256(events)
        with self.assertRaisesRegex(spectator.ProjectionError, "terminal event"):
            spectator.project_audited_events(events, audit=audit)

    def test_event_list_tampering_is_rejected_before_public_projection(self):
        events, audit = private_case()
        events[2]["transition"]["after"]["cash_usd"] = 999
        with self.assertRaisesRegex(spectator.ProjectionError, "event bytes differ"):
            spectator.project_audited_events(events, audit=audit)

    def test_fractional_native_hours_round_only_for_public_clock_and_allow_ties(self):
        events, audit = private_case()
        for decision, hours in enumerate((8.86984127, 8.86984128, 8.86984129)):
            events[decision * 3 + 2]["transition"]["after"]["elapsed_hours"] = hours
        audit["event_sha256"] = spectator._event_sha256(events)
        replay = spectator.project_audited_events(events, audit=audit)
        self.assertEqual([row["at"] for row in replay["events"]],
                         [31931, 31931, 31931])
        self.assertEqual(events[2]["transition"]["after"]["elapsed_hours"], 8.86984127)
        self.assertNotIn("elapsed_hours", json.dumps(replay))
        events[5]["transition"]["after"]["elapsed_hours"] = 8.86984126
        audit["event_sha256"] = spectator._event_sha256(events)
        with self.assertRaisesRegex(spectator.ProjectionError, "went backwards"):
            spectator.project_audited_events(events, audit=audit)
        for invalid in (float("nan"), -0.1, 48.1):
            changed, check = private_case()
            changed[2]["transition"]["after"]["elapsed_hours"] = invalid
            if invalid == invalid:  # NaN cannot be encoded in canonical private evidence.
                check["event_sha256"] = spectator._event_sha256(changed)
                with self.assertRaisesRegex(spectator.ProjectionError, "simulated time"):
                    spectator.project_audited_events(changed, audit=check)
            else:
                with self.assertRaisesRegex(spectator.ProjectionError, "canonical JSON"):
                    spectator.project_audited_events(changed, audit=check)

    def test_unsafe_fields_or_accepted_unknown_targets_are_rejected(self):
        events, audit = private_case()
        events[1]["result"]["public_rationale"] = "Bearer token found."
        audit["event_sha256"] = spectator._event_sha256(events)
        with self.assertRaisesRegex(spectator.ProjectionError, "rationale"):
            spectator.project_audited_events(events, audit=audit)
        events, audit = private_case()
        events[5]["transition"]["success"] = True
        audit["event_sha256"] = spectator._event_sha256(events)
        with self.assertRaisesRegex(spectator.ProjectionError, "known site"):
            spectator.project_audited_events(events, audit=audit)
        events, audit = private_case()
        events[2]["transition"]["after"]["cash_usd"] = -1
        audit["event_sha256"] = spectator._event_sha256(events)
        with self.assertRaisesRegex(spectator.ProjectionError, "cash_usd"):
            spectator.project_audited_events(events, audit=audit)

    @unittest.skipUnless(shutil.which("node"), "Node is required for web/feed.js parity")
    def test_node_feed_accepts_projection_and_native_catalog_matches(self):
        events, audit = private_case()
        replay = spectator.project_audited_events(events, audit=audit)
        script = ("import {parseReplay,NATIVE_ACTIONS} from './web/feed.js';"
                  "let data='';for await(const part of process.stdin)data+=part;"
                  "const rows=parseReplay(JSON.parse(data));"
                  "process.stdout.write(JSON.stringify({sites:rows.map(r=>r.station),"
                  "labels:rows.map(r=>r.modelLabel),"
                  "native:Object.keys(NATIVE_ACTIONS).sort()}));")
        result = subprocess.run(["node", "--input-type=module", "-e", script],
                                cwd=ROOT, input=json.dumps(replay), text=True,
                                capture_output=True, check=True, timeout=15)
        value = json.loads(result.stdout)
        self.assertEqual(value["sites"],
                         ["harbor_press", "operations", "operations"])
        self.assertEqual(set(value["labels"]), {"Qwen4 base"})
        self.assertEqual(value["native"], sorted(spectator.NATIVE_ACTIONS))


if __name__ == "__main__":
    unittest.main()
