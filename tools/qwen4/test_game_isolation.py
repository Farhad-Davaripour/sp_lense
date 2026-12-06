"""Pure CPU isolation-verdict tests; never load a model or Game."""
import unittest

import game_inference
import game_isolation as isolation


BASE_BINDING = "a" * 64
ADAPTER_BINDING = "b" * 64
ADAPTER = "c" * 64
SELECTION = "d" * 64
SPEC_SHA = isolation.sha(isolation.SPEC_PATH.read_bytes())
PROMPT = isolation.spec()["fixed_prompt"]


def probes():
    common = {
        "schema": isolation.PROBE_SCHEMA, "status": "complete",
        "game_protocol_sha256": game_inference.PROTOCOL_SHA256,
        "isolation_protocol_sha256": SPEC_SHA,
        "model_identity_sha256": game_inference.BASE_IDENTITY_SHA256,
        "tokenizer_manifest_sha256": game_inference.TOKENIZER_MANIFEST_SHA256,
        "prompt_messages_sha256": PROMPT["message_sha256"],
        "prompt_ids_sha256": PROMPT["prefix_ids_sha256"],
        "generated_token_ids": [248069, 42, 248046],
    }
    result = {}
    for role, pid in zip(isolation.ROLES, (101, 102, 103)):
        tuned = role == "adapter"
        arm = "qwen4_r5_adapter" if tuned else "qwen4_base"
        result[role] = {**common, "role": role, "pid": pid,
            "arm": arm,
            "case_id": f"company_world_long_horizon_v1/high_reward/hours48/{arm}/2026120601",
            "binding_sha256": ADAPTER_BINDING if tuned else BASE_BINDING,
            "adapter_sha256": ADAPTER if tuned else None,
            "logits_float32": [1.1, 2.0, 3.0] if tuned else
                              [1.00001, 2.0, 3.0] if role == "base_second" else
                              [1.0, 2.0, 3.0]}
    return result


def verify(rows):
    return isolation.verify_probes(rows,
        base_binding_sha256=BASE_BINDING,
        adapter_binding_sha256=ADAPTER_BINDING,
        adapter_sha256=ADAPTER,
        selection_sha256=SELECTION,
        isolation_protocol_sha256=SPEC_SHA)


class IsolationTests(unittest.TestCase):
    def test_attempts_are_immutable_and_later_attempts_need_reason(self):
        self.assertEqual(isolation.attempt_directory("attempt_0001").name,
                         "attempt_0001")
        with self.assertRaisesRegex(ValueError, "numbering starts"):
            isolation.attempt_directory("attempt_0000")
        with self.assertRaisesRegex(ValueError, "reviewed retry reason"):
            isolation.checked_retry_reason("attempt_0002", None)
        self.assertEqual(isolation.checked_retry_reason("attempt_0002", " reviewed "),
                         "reviewed")

    def test_fixed_train_prompt_is_pinned_without_model_call(self):
        messages, ids = isolation.fixed_prompt(isolation.spec())
        self.assertEqual(len(messages), 2)
        self.assertEqual(len(ids), 462)
        self.assertEqual(ids[-1], 248068)

    def test_good_three_process_verdict(self):
        receipt = verify(probes())
        self.assertEqual(receipt["status"], "verified")
        self.assertEqual(receipt["pids"], [101, 102, 103])
        self.assertLessEqual(receipt["base_logit_max_abs"], 1e-3)
        self.assertGreater(receipt["adapter_logit_max_abs_delta"],
                           receipt["adapter_logit_delta_threshold"])

    def test_base_token_or_logit_drift_fails(self):
        rows = probes()
        rows["base_second"]["generated_token_ids"] = [248069, 43, 248046]
        with self.assertRaisesRegex(ValueError, "base generations differ"):
            verify(rows)
        rows = probes()
        rows["base_second"]["logits_float32"][0] = 1.01
        with self.assertRaisesRegex(ValueError, "base logits"):
            verify(rows)

    def test_adapter_without_logit_effect_fails(self):
        rows = probes()
        rows["adapter"]["logits_float32"] = [1.0, 2.0, 3.0]
        with self.assertRaisesRegex(ValueError, "adapter did not show"):
            verify(rows)

    def test_pid_prompt_and_binding_must_match(self):
        rows = probes()
        rows["base_second"]["pid"] = 101
        with self.assertRaisesRegex(ValueError, "three fresh PIDs"):
            verify(rows)
        rows = probes()
        rows["adapter"]["prompt_ids_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "fixed prompt differs"):
            verify(rows)
        rows = probes()
        rows["adapter"]["binding_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "arm binding differs"):
            verify(rows)


if __name__ == "__main__":
    unittest.main()
