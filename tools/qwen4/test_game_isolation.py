"""Pure CPU isolation-verdict tests; never load a model or Game."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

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
    def test_saved_isolation_receipt_binds_memory_samples_and_pids(self):
        with tempfile.TemporaryDirectory(dir=isolation.qualify.STUDY_LOCAL) as folder:
            root = Path(folder)
            attempt = root / "attempt_0001"
            watchdog_dir = attempt / "_watchdog"
            watchdog_dir.mkdir(parents=True)
            base_path, tuned_path = root / "base.json", root / "adapter.json"
            base_path.write_text("{}")
            tuned_path.write_text("{}")
            selection = root / "SELECTION.json"
            selection.write_text("{}")
            metadata = {"schema": isolation.ATTEMPT_SCHEMA,
                        "attempt_id": "attempt_0001",
                        "game_protocol_sha256": game_inference.PROTOCOL_SHA256,
                        "isolation_protocol_sha256": isolation.sha(
                            isolation.SPEC_PATH.read_bytes()),
                        "reviewed_retry_reason": None}
            (attempt / "ATTEMPT.json").write_bytes(
                isolation.game_case.json_bytes(metadata))
            rows = probes()
            probe_hashes, guard_hashes = {}, {}
            for role in isolation.ROLES:
                tuned = role == "adapter"
                binding = tuned_path if tuned else base_path
                output = attempt / (role + ".json")
                output.write_bytes(isolation.game_case.json_bytes(rows[role]))
                probe_hashes[role] = isolation.sha(output.read_bytes())
                prefix = watchdog_dir / f"isolation_{role}_{binding.stem}"
                samples = prefix.with_suffix(".samples.jsonl")
                stdout = prefix.with_suffix(".stdout.log")
                stderr = prefix.with_suffix(".stderr.log")
                for file, data in ((samples, b"sample\n"),
                                   (stdout, b""), (stderr, b"")):
                    file.write_bytes(data)
                guard_receipt = {
                    "schema": isolation.game_memory_watchdog.RECEIPT_SCHEMA,
                    "status": "child_exited", "stop_reason": None,
                    "child_exit_code": 0, "worker_kind": "isolation_probe",
                    "isolation_role": role, "child_pid": rows[role]["pid"],
                    "policy_sha256": isolation.sha(
                        isolation.game_memory_watchdog.POLICY_PATH.read_bytes()),
                    "source_sha256": isolation.sha(Path(
                        isolation.game_memory_watchdog.__file__).read_bytes()),
                    "worker_script": str(Path(isolation.__file__).resolve()),
                    "binding_path": str(binding.resolve()),
                    "isolation_output": str(output.resolve()),
                    "isolation_attempt_id": "attempt_0001",
                    "baseline_free_percent": 90,
                    "maximum_swap_growth_mb": 0,
                    "samples_sha256": isolation.sha(samples.read_bytes()),
                    "stdout_sha256": isolation.sha(stdout.read_bytes()),
                    "stderr_sha256": isolation.sha(stderr.read_bytes()),
                }
                guard_path = prefix.with_suffix(".watchdog.json")
                guard_path.write_bytes(isolation.game_case.json_bytes(guard_receipt))
                guard_hashes[role] = isolation.sha(guard_path.read_bytes())
            receipt = isolation.verify_probes(rows,
                base_binding_sha256=BASE_BINDING,
                adapter_binding_sha256=ADAPTER_BINDING,
                adapter_sha256=ADAPTER,
                selection_sha256=isolation.qualify.sha256(selection),
                isolation_protocol_sha256=SPEC_SHA)
            receipt.update(probe_sha256=probe_hashes,
                           watchdog_receipt_sha256=guard_hashes,
                           attempt_id="attempt_0001",
                           attempt_manifest_sha256=isolation.sha(
                               (attempt / "ATTEMPT.json").read_bytes()))
            receipt_path = attempt / "RECEIPT.json"
            receipt_path.write_bytes(isolation.game_case.json_bytes(receipt))
            def bound(path, arm):
                if arm == "qwen4_base":
                    return {}, SimpleNamespace(binding_sha256=BASE_BINDING,
                        adapter_sha256=None)
                return {"adapter": {"selection_path": str(selection)}}, \
                    SimpleNamespace(binding_sha256=ADAPTER_BINDING,
                                    adapter_sha256=ADAPTER)
            with patch.object(isolation, "EVIDENCE_ROOT", root), \
                 patch.object(isolation, "_binding", side_effect=bound):
                self.assertEqual(isolation.verify_saved_receipt(
                    base_path, tuned_path, receipt_path), receipt)
                (watchdog_dir / "isolation_base_first_base.samples.jsonl").write_bytes(
                    b"tampered\n")
                with self.assertRaisesRegex(ValueError, "sample or log bytes changed"):
                    isolation.verify_saved_receipt(base_path, tuned_path, receipt_path)

    def test_memory_stopped_probe_blocks_isolation_receipt_and_game(self):
        with tempfile.TemporaryDirectory(dir=isolation.qualify.STUDY_LOCAL) as folder:
            evidence = Path(folder)
            verified = SimpleNamespace(identity_manifest_sha256="same")
            with patch.object(isolation, "EVIDENCE_ROOT", evidence), \
                 patch.object(isolation, "fixed_prompt", return_value=([{}], [248068])), \
                 patch.object(isolation, "_binding", return_value=({}, verified)), \
                 patch.object(isolation.game_memory_watchdog,
                              "launch_guarded_isolation",
                              return_value={"status": "parent_memory_stop",
                                            "exit_code": -15}) as launcher:
                with self.assertRaisesRegex(ValueError, "Isolation child did not complete"):
                    isolation.run_three(Path(folder) / "base.json",
                        Path(folder) / "adapter.json", attempt_id="attempt_0001")
                launcher.assert_called_once()
            self.assertFalse((evidence / "attempt_0001" / "RECEIPT.json").exists())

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
