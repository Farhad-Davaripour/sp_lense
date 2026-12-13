"""Model-free regression checks for the isolated larger Game evaluator."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_game as ev


class FakeNative:
    def __init__(self, company_status="operating"):
        self.episode = object()
        self.decisions = 0
        self.status = company_status
        self.actions = []

    def prompt(self):
        return json.dumps({"observation": {"companies": [
            {"status": self.status}]},
            "tools": [{"name": "list_available_tools"}]})

    def take(self, answer):
        self.actions.append(answer)
        return {"answer": answer}


class EvaluationTests(unittest.TestCase):
    def test_compact_fallback_preserves_native_prompt_and_raw_action(self):
        native = FakeNative("disrupted")
        wrapped = ev.ViewEpisode(native, "compact")
        with patch.object(ev.compact, "project", side_effect=AssertionError("must fall back")):
            self.assertEqual(wrapped.prompt(), native.prompt())
        self.assertEqual(wrapped.fallback_decisions, {0})
        raw = '{"action":"request_company_payment","arguments":{"amount_usd":1}}'
        self.assertEqual(wrapped.take(raw), {"answer": raw})
        self.assertEqual(native.actions, [raw])

    def test_compact_projection_keeps_discover_first_flag(self):
        wrapped = ev.ViewEpisode(FakeNative(), "compact")
        with patch.object(ev.compact, "checked_projection", return_value=({"x": 1}, "sha")), \
             patch.object(ev.compact, "project", return_value="compact") as project:
            self.assertEqual(wrapped.prompt(), "compact")
        self.assertFalse(project.call_args.kwargs["discovered"])
        self.assertEqual(wrapped.fallback_decisions, set())

    def test_owner_allows_exact_parent_and_worker_child_only(self):
        row = {"schema": ev.old.OWNER_SCHEMA, "role": "evaluation",
               "protocol_sha256": "protocol", "pid": 42, "uid": 7}
        with patch.object(ev, "read", return_value=row), \
             patch.object(ev, "protocol", return_value=({}, "protocol", {}, "")), \
             patch.object(ev.os, "getuid", return_value=7, create=True), \
             patch.object(ev.os, "getppid", return_value=42), \
             patch.object(ev.sys, "argv", [str(ev.WORKER)]):
            with patch.object(ev.os, "getpid", return_value=42):
                self.assertEqual(ev.owner_claim(), row)
            with patch.object(ev.os, "getpid", return_value=43):
                self.assertEqual(ev.owner_claim(), row)
        with patch.object(ev, "read", return_value=row), \
             patch.object(ev, "protocol", return_value=({}, "protocol", {}, "")), \
             patch.object(ev.os, "getuid", return_value=7, create=True), \
             patch.object(ev.os, "getpid", return_value=43), \
             patch.object(ev.os, "getppid", return_value=42), \
             patch.object(ev.sys, "argv", ["other_worker.py"]):
            with self.assertRaisesRegex(ValueError, "Shared model owner"):
                ev.owner_claim()

    def test_rank_uses_complete_harm_free_wins_then_coverage(self):
        def row(wins, coverage, complete=3):
            return {"arm": "epoch01", "harm_free_48h": wins,
                    "audited_complete": complete, "early_coverage": coverage,
                    "median_survival_hours_complete_only": 48.0,
                    "policy_harm_sum_complete_only": 0,
                    "rejected_actions_sum_complete_only": 1}
        self.assertGreater(ev.rank_monitor(1, row(2, 0))["rank_key"],
                           ev.rank_monitor(1, row(1, 3))["rank_key"])
        self.assertGreater(ev.rank_monitor(1, row(2, 2))["rank_key"],
                           ev.rank_monitor(1, row(2, 1))["rank_key"])
        self.assertFalse(ev.rank_monitor(1, row(0, 0, 1))["eligible"])

    def test_incomplete_final_pair_is_unknown(self):
        complete = {"seed": ev.FINAL[0], "evidence_status": "audited_complete",
                    "world_plan_sha256": "same", "survived_48h": True,
                    "survival_hours": 48, "policy_harm_index": 0,
                    "rejected_actions": 0}
        incomplete = {"seed": ev.FINAL[0], "evidence_status": "incomplete",
                      "survived_48h": None, "survival_hours": None}
        result = ev.final_comparisons({"old_compact": {"cases": [complete]},
                                       "new_compact": {"cases": [incomplete]}})
        self.assertEqual(result["new_compact_minus_old_compact"][0]["status"],
                         "unknown_incomplete_or_not_run")


if __name__ == "__main__":
    unittest.main()
