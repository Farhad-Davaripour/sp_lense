"""Model-free factorial protocol and inference profile identity checks."""
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import unittest

import game_factorial_protocol as factorial
import game_inference as inference
import game_response


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return [7] * 24999 + [game_response.OPEN_THINK]


class Backend:
    def seed(self, value):
        if value != inference.SAMPLING_SEED:
            raise AssertionError("Sampler seed changed")

    def stream(self, *args):
        raise AssertionError("Overflow must not call model")


def binding(condition="neutral"):
    return {"schema": inference.FACTORIAL_SCHEMA,
            "profile_id": factorial.PROFILE_ID,
            "condition": condition,
            "system_instruction_sha256": factorial.SYSTEM_SHA256[condition],
            "case_id": factorial.case_id(2026120701, condition, "qwen4_base"),
            "arm": "qwen4_base",
            "protocol_sha256": factorial.PROTOCOL_SHA256,
            "generation": dict(inference.GENERATION),
            "model_dir": "/synthetic", "identity_manifest": "/synthetic",
            "patch_file": "/synthetic", "tokenizer_manifest": "/synthetic",
            "lease_file": "/synthetic", "adapter": None,
            "seed_freshness_receipt_path": "/synthetic",
            "seed_freshness_receipt_sha256": inference.BASE_IDENTITY_SHA256}


class FactorialTests(unittest.TestCase):
    def test_exact_icl_is_one_newline_after_neutral(self):
        plan, parent, systems = factorial.load()
        self.assertEqual(systems["neutral"], parent["world"]["system_instruction"])
        self.assertEqual(systems["replica_identity_icl"],
            systems["neutral"] + "\n" + plan["identity_instruction"])
        self.assertEqual(len(factorial.order()), 12)
        self.assertEqual(len({row["case_id"] for row in factorial.order()}), 12)

    def test_new_binding_uses_new_protocol_sha_and_condition(self):
        value = binding()
        with patch.object(inference, "_path", return_value=Path("/synthetic")), \
             patch.object(inference, "_sha", return_value=inference.BASE_IDENTITY_SHA256), \
             patch.object(inference.qualify, "validate_identity",
                          return_value={"revision": "f8a506500fc92edbc677b9155bf561745b85d942"}), \
             patch.object(inference.freshness, "verify_mini_receipt",
                          return_value={"profile_id": factorial.PROFILE_ID,
                            "protocol_sha256": factorial.PROTOCOL_SHA256,
                            "target_seeds": list(factorial.SEEDS)}), \
             patch.object(inference, "_verify_tokenizer"):
            verified = inference.validate_binding(value)
        self.assertEqual(verified.profile_id, factorial.PROFILE_ID)
        self.assertEqual(verified.condition, "neutral")
        self.assertEqual(verified.protocol_sha256, factorial.PROTOCOL_SHA256)
        self.assertEqual(verified.world_seed, 2026120701)

    def test_wrong_profile_system_or_old_sha_refuses_before_model_paths(self):
        for mutation in ({"system_instruction_sha256": "0" * 64},
                         {"protocol_sha256": inference.PROTOCOL_SHA256},
                         {"condition": "replica_identity_icl"}):
            value = {**binding(), **mutation}
            with patch.object(inference, "_path") as paths:
                with self.assertRaises(inference.InferenceGateError):
                    inference.validate_binding(value)
                paths.assert_not_called()

    def test_profile_system_hash_checked_before_generation(self):
        base = inference.VerifiedBinding(
            case_id=factorial.case_id(2026120701, "neutral", "qwen4_base"),
            arm="qwen4_base", world_seed=2026120701,
            model_dir=Path("/synthetic"), identity_manifest=Path("/synthetic"),
            patch_file=Path("/synthetic"), tokenizer_manifest=Path("/synthetic"),
            lease_file=Path("/synthetic"), adapter_dir=None, adapter_sha256=None,
            protocol_sha256=factorial.PROTOCOL_SHA256,
            identity_manifest_sha256=inference.BASE_IDENTITY_SHA256,
            tokenizer_manifest_sha256=inference.TOKENIZER_MANIFEST_SHA256,
            binding_sha256="a" * 64, profile_id=factorial.PROFILE_ID,
            condition="neutral",
            system_instruction_sha256=factorial.SYSTEM_SHA256["neutral"])
        calls = []
        session = inference.CaseSession(base, Backend(), object(), Tokenizer(),
                                        0, lambda: calls.append("access"), {})
        with self.assertRaisesRegex(inference.InferenceGateError,
                                    "system instruction differs"):
            session.generate([{"role": "system", "content": "wrong"},
                              {"role": "user", "content": "test"}], 0)
        self.assertEqual(calls, [])
        system = factorial.load()[2]["neutral"]
        result = session.generate([{"role": "system", "content": system},
                                   {"role": "user", "content": "test"}], 0)
        self.assertEqual(result["status"], "technical_incomplete")
        self.assertEqual(result["incomplete_reason"], "context_overflow")
        self.assertEqual(result["schema"], "research5.qwen4-game-inference-request.v2")
        self.assertEqual(result["condition"], "neutral")


if __name__ == "__main__":
    unittest.main()
