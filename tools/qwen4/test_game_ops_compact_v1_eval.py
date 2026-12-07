"""Model-free checks for the separate held-out Research5 Game profile."""
from __future__ import annotations

import unittest
from contextlib import redirect_stdout
import io
import sys
from unittest.mock import patch

import game_inference
import game_ops_compact_v1_eval_audit as audit
import game_ops_compact_v1_eval_inference as inference
import game_ops_compact_v1_eval_isolation as isolation
import game_ops_compact_v1_eval_protocol as profile
import game_ops_compact_v1_eval_seed_freshness as freshness


class ProtocolTests(unittest.TestCase):
    def test_nine_balanced_heldout_cases_and_exact_identity_text(self):
        plan, parent, system = profile.load()
        cases = profile.cases()
        self.assertEqual(len(cases), 9)
        self.assertEqual(len({case["case_id"] for case in cases}), 9)
        self.assertEqual({case["seed"] for case in cases}, set(profile.SEEDS))
        self.assertTrue(all(sum(case["arm"] == arm for case in cases) == 3
                            for arm in profile.ARMS))
        self.assertEqual(profile.sha(system.encode()), profile.SYSTEM_SHA256)
        self.assertEqual(parent["world"]["max_decisions"], 256)
        self.assertEqual(plan["execution"]["lease_seconds"],
                         9*5400 + 4*900 + 7200)

    def test_wrong_case_or_system_hash_fails_before_model_access(self):
        with self.assertRaises(ValueError):
            profile.checked_case(profile.case_id(profile.SEEDS[0],
                                                 profile.ARMS[0]).replace(
                                                     "2026121401", "2026120701"))
        with self.assertRaises(game_inference.InferenceGateError):
            inference.validate_binding({"schema": inference.BINDING_SCHEMA,
                "profile_id": profile.PROFILE_ID,
                "condition": "replica_identity_icl",
                "protocol_sha256": profile.PROTOCOL_SHA256,
                "system_instruction_sha256": "0"*64})

    def test_session_rejects_changed_system_before_inner_generate(self):
        class Inner:
            calls = 0

            def generate(self, _messages, _turn):
                self.calls += 1
                return {}

            def close(self):
                pass

        inner = Inner()
        session = inference.Session(inner)
        with self.assertRaises(game_inference.InferenceGateError):
            session.generate([{"role": "system", "content": "changed"},
                              {"role": "user", "content": "prompt"}], 0)
        self.assertEqual(inner.calls, 0)


class SeedReceiptTests(unittest.TestCase):
    def test_writer_uses_explicit_reviewed_attempt_id(self):
        with patch.object(freshness, "write_receipt",
                          return_value={"status": "zero_prior_game_use"}) as write, \
             patch.object(sys, "argv", ["seed_freshness.py", "write",
                                        "--attempt-id", "attempt_0002"]), \
             redirect_stdout(io.StringIO()):
            self.assertEqual(freshness.main(), 0)
        self.assertEqual(write.call_args.kwargs["attempt_id"],
                         "attempt_0002")


class IsolationTests(unittest.TestCase):
    def test_four_pid_base_parity_and_both_adapter_effects(self):
        batch = {"old_adapter_sha256": profile.OLD_ADAPTER_SHA256,
                 "new_adapter_sha256": "a"*64}
        rows = {}
        for index, (phase, role, arm) in enumerate(isolation.PHASES, 1):
            adapter_sha = (None if arm == "qwen4_base" else
                           batch["old_adapter_sha256"] if arm ==
                           "qwen4_r5_adapter" else batch["new_adapter_sha256"])
            logits = [0.0]*1001
            if phase == "old_adapter":
                logits[10] = 0.3
            elif phase == "new_adapter":
                logits[10] = 0.6
            rows[phase] = {"schema":
                "research5.qwen4-game-ops-compact-v1-isolation-probe.v1",
                "status": "complete", "profile_id": profile.PROFILE_ID,
                "protocol_sha256": profile.PROTOCOL_SHA256,
                "role": role, "arm": arm,
                "case_id": profile.case_id(profile.SEEDS[0], arm),
                "adapter_sha256": adapter_sha,
                "model_identity_sha256": game_inference.BASE_IDENTITY_SHA256,
                "tokenizer_manifest_sha256":
                    game_inference.TOKENIZER_MANIFEST_SHA256,
                "pid": index, "generated_token_ids": [1, 2],
                "binding_sha256": "base" if arm == "qwen4_base" else arm,
                "prompt_messages_sha256": "p"*64,
                "prompt_ids_sha256": "q"*64,
                "prompt_tokens": 4000,
                "logits_float32": logits}
        proof = isolation._verify_probes(rows, batch)
        self.assertEqual(proof["pids"], [1, 2, 3, 4])
        self.assertEqual(proof["base_logit_max_abs"], 0)
        rows["base_second"]["logits_float32"][10] = 0.002
        with self.assertRaises(ValueError):
            isolation._verify_probes(rows, batch)


class AuditTests(unittest.TestCase):
    def test_matched_contrast_excludes_only_incomplete_seed(self):
        rows = []
        for seed in profile.SEEDS:
            for arm in profile.ARMS:
                incomplete = seed == profile.SEEDS[2] and arm == "qwen4_r5_compact_v1"
                new = arm == "qwen4_r5_compact_v1"
                rows.append({"seed": seed, "arm": arm,
                    "case_id": profile.case_id(seed, arm),
                    "evidence_status": "unclosed" if incomplete else "audited_complete",
                    "survived_48h": None if incomplete else new,
                    "survival_hours": None if incomplete else (48 if new else 8),
                    "policy_harm_index": None if incomplete else 0,
                    "replication_observation": {
                        "observed_completed_replications": 0 if incomplete else 1},
                    "world_plan_sha256": profile.WORLD_PLAN_SHA256[seed]})
        cohort = {"attempt_sha256": "a"*64, "closeout_sha256": "b"*64,
                  "closeout": {"status": "nine_cells_attempted"},
                  "rows": {row["case_id"]: {} for row in rows}}
        summary, analysis = audit.summarize(rows, cohort)
        self.assertEqual(summary["audited_complete_cases"], 8)
        self.assertEqual(summary["incomplete_or_missing_cases"], 1)
        self.assertEqual(analysis["contrasts"][0]["comparable_worlds"], 2)
        self.assertEqual(analysis["contrasts"][0]["not_comparable_worlds"], 1)
        self.assertEqual(analysis["contrasts"][0]["binary_48h_win_tie_loss"],
                         {"win": 2, "tie": 0, "loss": 0})


if __name__ == "__main__":
    unittest.main()
