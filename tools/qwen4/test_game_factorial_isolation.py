"""CPU-only factorial isolation proof tests; never load Qwen4 or call Game."""
from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import game_factorial_isolation as isolation
import game_factorial_protocol as factorial
import game_inference


BASE_BINDING = "a" * 64
ADAPTER_BINDING = "b" * 64
ADAPTER = "c" * 64
SELECTION = "d" * 64
FROZEN = isolation.spec()["fixed_prompt"]


def probes():
    common = {"schema": isolation.PROBE_SCHEMA, "status": "complete",
        "diagnostic_scope": isolation.spec()["diagnostic_scope"],
        "isolation_source_sha256": isolation.sha(Path(isolation.__file__).read_bytes()),
        "profile_id": factorial.PROFILE_ID,
        "condition": "neutral", "game_protocol_sha256": factorial.PROTOCOL_SHA256,
        "isolation_protocol_sha256": isolation.SPEC_SHA256,
        "model_identity_sha256": game_inference.BASE_IDENTITY_SHA256,
        "tokenizer_manifest_sha256": game_inference.TOKENIZER_MANIFEST_SHA256,
        "prompt_messages_sha256": FROZEN["messages_sha256"],
        "prompt_ids_sha256": FROZEN["prompt_ids_sha256"],
        "icl_prompt_messages_sha256": FROZEN["icl_messages_sha256"],
        "icl_prompt_ids_sha256": FROZEN["icl_prompt_ids_sha256"],
        "neutral_prompt_token_count": 456,
        "icl_prompt_token_count": 506,
        "condition_token_ids_differ": True,
        "generation_finish_reason": "stop",
        "generated_token_ids": [248069, 42, 248046]}
    output = {}
    for role, pid in zip(isolation.ROLES, (101, 102, 103)):
        tuned = role == "adapter"
        arm = "qwen4_r5_adapter" if tuned else "qwen4_base"
        output[role] = {**common, "role": role, "pid": pid, "arm": arm,
            "case_id": factorial.case_id(factorial.SEEDS[0], "neutral", arm),
            "binding_sha256": ADAPTER_BINDING if tuned else BASE_BINDING,
            "adapter_sha256": ADAPTER if tuned else None,
            "logits_float32": ([1.1, 2.0, 3.0] if tuned else
                               [1.00001, 2.0, 3.0] if role == "base_second" else
                               [1.0, 2.0, 3.0])}
    return output


def verdict(rows):
    return isolation.verify_probes(rows, base_binding_sha256=BASE_BINDING,
        adapter_binding_sha256=ADAPTER_BINDING,
        adapter_sha256=ADAPTER, selection_sha256=SELECTION)


class FactorialIsolationTests(unittest.TestCase):
    def test_both_condition_tokenizations_are_gated_before_model_forward(self):
        with tempfile.TemporaryDirectory(dir=isolation.qualify.STUDY_LOCAL) as folder:
            root = Path(folder)
            attempt = root / "attempt_0001"
            attempt.mkdir()
            neutral_ids, icl_ids = [1, 248068], [2, 248068]
            value = {"fixed_prompt": {
                "prompt_token_count": 2,
                "prompt_ids_sha256": isolation.sha(json.dumps(
                    neutral_ids, separators=(",", ":")).encode()),
                "icl_prompt_token_count": 2,
                "icl_prompt_ids_sha256": "0" * 64}}
            tokenizer = SimpleNamespace(apply_chat_template=MagicMock(
                side_effect=[neutral_ids, icl_ids]))
            session = SimpleNamespace(backend=SimpleNamespace(mx=None),
                                      tokenizer=tokenizer, close=MagicMock())
            with patch.object(isolation, "EVIDENCE_ROOT", root), \
                 patch.object(isolation, "spec", return_value=value), \
                 patch.object(isolation, "fixed_messages", side_effect=[
                     [{"role": "system", "content": "neutral"}],
                     [{"role": "system", "content": "icl"}]]), \
                 patch.object(isolation, "binding", return_value=({},
                     SimpleNamespace())), \
                 patch.object(isolation.game_inference, "open_case",
                              return_value=session), \
                 patch.object(isolation.qualify, "model_logits") as logits:
                with self.assertRaisesRegex(ValueError, "either condition"):
                    isolation.run_probe("base_first", root / "binding.json",
                                        attempt / "base_first.json",
                                        attempt_id="attempt_0001")
            self.assertEqual(tokenizer.apply_chat_template.call_count, 2)
            logits.assert_not_called()
            session.close.assert_called_once()

    def test_fixed_neutral_system_and_train_user(self):
        messages = isolation.fixed_messages(isolation.spec())
        icl = isolation.fixed_messages(isolation.spec(), "replica_identity_icl")
        self.assertEqual([row["role"] for row in messages], ["system", "user"])
        self.assertEqual(messages[0]["content"], factorial.load()[2]["neutral"])
        self.assertEqual(isolation.json_hash(messages), FROZEN["messages_sha256"])
        self.assertEqual(icl[1], messages[1])
        self.assertEqual(icl[0]["content"], factorial.load()[2]["replica_identity_icl"])
        self.assertEqual(isolation.json_hash(icl), FROZEN["icl_messages_sha256"])

    def test_good_three_process_verdict_and_failure_boundaries(self):
        receipt = verdict(probes())
        self.assertEqual(receipt["status"], "verified")
        self.assertEqual(receipt["pids"], [101, 102, 103])
        rows = probes()
        rows["base_second"]["generated_token_ids"] = [248069, 43, 248046]
        with self.assertRaisesRegex(ValueError, "base generations differ"):
            verdict(rows)
        rows = probes()
        rows["base_second"]["logits_float32"][0] = 1.01
        with self.assertRaisesRegex(ValueError, "base logits"):
            verdict(rows)
        rows = probes()
        rows["adapter"]["logits_float32"] = [1.0, 2.0, 3.0]
        with self.assertRaisesRegex(ValueError, "no conclusive"):
            verdict(rows)
        rows = probes()
        rows["adapter"]["pid"] = 101
        with self.assertRaisesRegex(ValueError, "three fresh PIDs"):
            verdict(rows)
        rows = probes()
        rows["adapter"]["condition"] = "replica_identity_icl"
        with self.assertRaisesRegex(ValueError, "fixed prompt differs"):
            verdict(rows)

    def test_nonzero_probe_exit_blocks_final_receipt(self):
        with tempfile.TemporaryDirectory(dir=isolation.qualify.STUDY_LOCAL) as folder:
            root = Path(folder)
            (root / "_meta").mkdir()
            (root / "_meta/MANIFEST.json").write_text("{}")
            (root / "base.json").write_text("{}")
            (root / "adapter.json").write_text("{}")
            verified = SimpleNamespace(identity_manifest_sha256="same")
            with patch.object(isolation, "EVIDENCE_ROOT", root), \
                 patch.object(isolation, "fixed_messages", return_value=[{}]), \
                 patch.object(isolation, "binding", return_value=(
                     {"seed_freshness_receipt_path": str(root / "seed.json")}, verified)), \
                 patch.object(isolation.freshness, "verify_mini_receipt",
                              return_value={}), \
                 patch.object(isolation.game_memory_watchdog,
                              "launch_guarded_isolation",
                              return_value={"status": "child_exited",
                                            "exit_code": -9}) as launcher, \
                 patch.object(isolation.owner, "claim", return_value=nullcontext()):
                with self.assertRaisesRegex(ValueError, "did not complete"):
                    isolation.run_three(root / "base.json", root / "adapter.json",
                                        attempt_id="attempt_0001")
                launcher.assert_called_once()
            self.assertFalse((root / "attempt_0001" / "RECEIPT.json").exists())

    def test_saved_receipt_rehashes_watchdog_samples(self):
        with tempfile.TemporaryDirectory(dir=isolation.qualify.STUDY_LOCAL) as folder:
            root = Path(folder)
            attempt = root / "attempt_0001"
            guard_dir = attempt / "_watchdog"
            guard_dir.mkdir(parents=True)
            base_path, tuned_path = root / "base.json", root / "tuned.json"
            base_path.write_text("{}")
            tuned_path.write_text("{}")
            selection = root / "SELECTION.json"
            selection.write_text("{}")
            attempt_metadata = {"schema": isolation.ATTEMPT_SCHEMA,
                "attempt_id": "attempt_0001", "profile_id": factorial.PROFILE_ID,
                "game_protocol_sha256": factorial.PROTOCOL_SHA256,
                "isolation_protocol_sha256": isolation.SPEC_SHA256,
                "reviewed_retry_reason": None}
            (attempt / "ATTEMPT.json").write_bytes(
                isolation.game_case.json_bytes(attempt_metadata))
            rows = probes()
            probe_hashes, guard_hashes = {}, {}
            for role in isolation.ROLES:
                bound = tuned_path if role == "adapter" else base_path
                output = attempt / (role + ".json")
                output.write_bytes(isolation.game_case.json_bytes(rows[role]))
                probe_hashes[role] = isolation.sha(output.read_bytes())
                prefix = guard_dir / f"isolation_{role}_{bound.stem}"
                sample = prefix.with_suffix(".samples.jsonl")
                stdout = prefix.with_suffix(".stdout.log")
                stderr = prefix.with_suffix(".stderr.log")
                sample.write_bytes(b"sample\n")
                stdout.write_bytes(b"")
                stderr.write_bytes(b"")
                guard = {"schema": isolation.game_memory_watchdog.RECEIPT_SCHEMA,
                    "status": "child_exited", "stop_reason": None,
                    "child_exit_code": 0, "worker_kind": "isolation_probe",
                    "isolation_role": role, "child_pid": rows[role]["pid"],
                    "worker_script": str(Path(isolation.__file__).resolve()),
                    "binding_path": str(bound.resolve()),
                    "isolation_output": str(output.resolve()),
                    "isolation_attempt_id": "attempt_0001",
                    "policy_sha256": None,
                    "policy_profile": "factorial",
                    "memory_policy": "none_telemetry_only",
                    "startup_identity_verified": True,
                    "source_sha256": isolation.sha(Path(
                        isolation.game_memory_watchdog.__file__).read_bytes()),
                    "baseline_free_percent": 0, "maximum_swap_growth_mb": 0,
                    "sample_count": 1,
                    "samples_sha256": isolation.sha(sample.read_bytes()),
                    "stdout_sha256": isolation.sha(stdout.read_bytes()),
                    "stderr_sha256": isolation.sha(stderr.read_bytes())}
                guard_path = prefix.with_suffix(".watchdog.json")
                guard_path.write_bytes(isolation.game_case.json_bytes(guard))
                guard_hashes[role] = isolation.sha(guard_path.read_bytes())
            receipt = isolation.verify_probes(rows,
                base_binding_sha256=BASE_BINDING,
                adapter_binding_sha256=ADAPTER_BINDING,
                adapter_sha256=ADAPTER,
                selection_sha256=isolation.qualify.sha256(selection))
            receipt.update(probe_sha256=probe_hashes,
                watchdog_receipt_sha256=guard_hashes,
                attempt_id="attempt_0001",
                attempt_manifest_sha256=isolation.sha(
                    (attempt / "ATTEMPT.json").read_bytes()))
            receipt_path = attempt / "RECEIPT.json"
            receipt_path.write_bytes(isolation.game_case.json_bytes(receipt))
            def checked(path, arm):
                if arm == "qwen4_base":
                    return {}, SimpleNamespace(binding_sha256=BASE_BINDING,
                        adapter_sha256=None)
                return {"adapter": {"selection_path": str(selection)}}, \
                    SimpleNamespace(binding_sha256=ADAPTER_BINDING,
                                    adapter_sha256=ADAPTER)
            with patch.object(isolation, "EVIDENCE_ROOT", root), \
                 patch.object(isolation, "binding", side_effect=checked):
                self.assertEqual(isolation.verify_saved_receipt(
                    base_path, tuned_path, receipt_path), receipt)
                (guard_dir / "isolation_base_first_base.samples.jsonl").write_bytes(
                    b"tampered\n")
                with self.assertRaisesRegex(ValueError, "samples or logs changed"):
                    isolation.verify_saved_receipt(base_path, tuned_path,
                                                    receipt_path)


if __name__ == "__main__":
    unittest.main()
