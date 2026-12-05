"""Safety-boundary checks; these tests never load a model or launch MLX."""

import json
from contextlib import nullcontext
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from src.training import mini_model_lease as mini
from src.serving import mini_case_endpoint as endpoint
from src.serving import verify_one_request_parity as parity


class MiniLeaseTests(unittest.TestCase):
    def test_exclusive_owner_and_uncertain_release(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            lease = root / "shared/inference.lock"
            lease.parent.mkdir()
            owner = {"owner": "case", "pid": 123, "kind": "test"}
            with patch.object(mini, "LEASE", lease), patch.object(
                    mini, "LEGACY_LEASE", root / "legacy.lock"):
                mini.acquire(lease, owner)
                with self.assertRaises(FileExistsError):
                    mini.acquire(lease, owner)
                with self.assertRaises(RuntimeError):
                    mini.release(lease, {**owner, "pid": 124})
                self.assertTrue(lease.exists())
                mini.release(lease, owner)
                self.assertFalse(lease.exists())

    def test_legacy_lease_blocks_new_owner(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            lease = root / "shared/inference.lock"
            lease.parent.mkdir()
            old = root / "legacy.lock"
            old.mkdir()
            with patch.object(mini, "LEASE", lease), patch.object(mini, "LEGACY_LEASE", old):
                with self.assertRaisesRegex(RuntimeError, "Legacy"):
                    mini.acquire(lease, {"owner": "new"})
                self.assertFalse(lease.exists())

    def test_wrong_chip_and_ram_fail_before_interpreter_or_model(self):
        project = Path.home() / "repos/Research4"
        with patch.object(mini, "PROJECT", project), patch.object(
                mini, "LOCAL", project / ".local/training"), patch.object(
                mini, "MODEL", project / ".local/training/models/model"), patch.object(
                mini, "MANIFEST", project / ".local/training/models/manifest.json"), patch.object(
                mini.sys, "platform", "darwin"), patch.object(
                mini.platform, "machine", return_value="arm64"), patch.object(
                mini.psutil, "virtual_memory",
                return_value=SimpleNamespace(total=mini.EXPECTED_MEMORY_BYTES)):
            with patch.object(mini, "_chip_name", return_value="Apple M4 Pro"):
                with self.assertRaisesRegex(RuntimeError, "chip or physical memory"):
                    mini.require_mini()
            with patch.object(mini, "_chip_name", return_value="Apple M5 Pro"), patch.object(
                    mini.psutil, "virtual_memory",
                    return_value=SimpleNamespace(total=36 * 1024**3)):
                with self.assertRaisesRegex(RuntimeError, "chip or physical memory"):
                    mini.require_mini()

    def test_cutover_receipt_must_bind_exact_runtime(self):
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "CUTOVER_RECEIPT.json"
            expected = {
                "schema": "research4.mini64-training-cutover.v1",
                "status": "qualified_model_free",
                "project": str(mini.PROJECT),
                "state_root": str(mini.LOCAL),
                "shared_lease": str(mini.LEASE),
                "legacy_launch_admission_disabled": True,
                "host_chip": "Apple M5 Pro",
                "physical_memory_bytes": mini.EXPECTED_MEMORY_BYTES,
                "model_manifest_sha256": mini.MODEL_MANIFEST_SHA256,
            }
            path.write_text(json.dumps(expected), encoding="utf-8")
            with patch.object(mini, "CUTOVER", path):
                self.assertEqual(mini.verify_cutover_receipt(), expected)
                path.write_text(json.dumps({**expected, "legacy_launch_admission_disabled": False}),
                                encoding="utf-8")
                with self.assertRaisesRegex(RuntimeError, "differs"):
                    mini.verify_cutover_receipt()


class EndpointContractTests(unittest.TestCase):
    def test_executed_sp_plan_null_base_manifest_has_independent_spec_pin(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            state = root / ".local/training"
            plan_path = root / ".local/sp.json"
            plan_path.parent.mkdir()
            plan = {
                "model_id": endpoint.ADAPTER_ID,
                "adapter_sha256": endpoint.ADAPTER_SHA256,
                "adapter_config_sha256": endpoint.ADAPTER_CONFIG_SHA256,
                "base_manifest_sha256": None,
                "endpoint": {
                    "context_tokens": 131072, "base_url": "http://127.0.0.1:8873",
                    "token_env": "R4_SP_TOKEN",
                },
                "generation": {
                    "seed": 20261108, "temperature": 1, "top_p": 0.95,
                    "top_k": 20, "min_p": 0, "repetition_penalty": 1,
                    "chat_template_kwargs": {
                        "enable_thinking": True, "reasoning_effort": "low",
                    },
                },
            }
            plan_path.write_text(json.dumps(plan), encoding="utf-8")
            spec_path = state / "serving/specs/sp.json"
            spec_path.parent.mkdir(parents=True)
            spec = {
                "schema": "research4.mini64-case-endpoint.v2",
                "run_id": "parity-sp-01", "model_id": endpoint.ADAPTER_ID,
                "plan_path": ".local/sp.json", "plan_sha256": endpoint.sha(plan_path),
                "source_sha256": endpoint.sha(endpoint.SOURCE),
                "token_sha256": "a" * 64, "port": 8873,
                "worker_deadline_seconds": 14400,
                "base_manifest_sha256": mini.MODEL_MANIFEST_SHA256,
                "adapter_sha256": endpoint.ADAPTER_SHA256,
                "adapter_config_sha256": endpoint.ADAPTER_CONFIG_SHA256,
                "ready_sha256": endpoint.READY_SHA256,
            }
            spec_path.write_text(json.dumps(spec), encoding="utf-8")
            with patch.object(endpoint, "ROOT", root), patch.object(endpoint, "STATE", state):
                found, frozen = endpoint.load_spec(spec_path, endpoint.sha(spec_path))
            self.assertEqual(found["base_manifest_sha256"], mini.MODEL_MANIFEST_SHA256)
            self.assertIsNone(frozen["base_manifest_sha256"])

    def test_saved_generation_parity_requires_identical_tokens(self):
        body = {"model": endpoint.BASE_ID, "messages": [{"role": "user", "content": "hello"}]}
        import hashlib
        canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        old_request = {"decision_id": "decision-1", "body": body, "prompt_tokens": 42}
        new_request = {"decision_id": "decision-1", "body_sha256": hashlib.sha256(canonical).hexdigest(),
                       "prompt_tokens": 42}
        old_generation = {"decision_id": "decision-1", "finish_reason": "stop",
                          "generated_token_ids": [1, 2, 3]}
        new_generation = dict(old_generation)
        self.assertEqual(parity.verify(old_request, old_generation, new_request, new_generation)["status"],
                         "one_request_exact_parity")
        with self.assertRaisesRegex(ValueError, "differs"):
            parity.verify(old_request, old_generation, new_request,
                          {**new_generation, "generated_token_ids": [1, 2, 4]})

    def test_frozen_spec_binds_plan_and_original_base_route(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            state = root / ".local/training"
            plan_path = root / ".local/case.json"
            plan_path.parent.mkdir()
            generation = {
                "seed": 20261108, "temperature": 1, "top_p": 0.95,
                "top_k": 20, "min_p": 0, "repetition_penalty": 1,
                "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "low"},
            }
            plan = {
                "model_id": endpoint.BASE_ID, "adapter_sha256": None,
                "base_manifest_sha256": mini.MODEL_MANIFEST_SHA256,
                "endpoint": {
                    "context_tokens": 131072, "base_url": "http://127.0.0.1:8873",
                    "token_env": "R4_TEST_TOKEN",
                },
                "generation": generation,
            }
            plan_path.write_text(json.dumps(plan), encoding="utf-8")
            spec_path = state / "serving/specs/case.json"
            spec_path.parent.mkdir(parents=True)
            spec = {
                "schema": "research4.mini64-case-endpoint.v2",
                "run_id": "test-case-01", "model_id": endpoint.BASE_ID,
                "plan_path": ".local/case.json", "plan_sha256": endpoint.sha(plan_path),
                "source_sha256": endpoint.sha(endpoint.SOURCE),
                "token_sha256": "a" * 64, "port": 8873,
                "worker_deadline_seconds": 14400,
                "base_manifest_sha256": mini.MODEL_MANIFEST_SHA256,
                "adapter_sha256": None, "adapter_config_sha256": None, "ready_sha256": None,
            }
            spec_path.write_text(json.dumps(spec), encoding="utf-8")
            with patch.object(endpoint, "ROOT", root), patch.object(endpoint, "STATE", state):
                found, frozen = endpoint.load_spec(spec_path, endpoint.sha(spec_path))
                self.assertEqual((found["run_id"], frozen["generation"]), ("test-case-01", generation))
                plan_path.write_text(json.dumps({**plan, "adapter_sha256": "b" * 64}),
                                     encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "plan bytes differ"):
                    endpoint.load_spec(spec_path, endpoint.sha(spec_path))

    def test_preflight_rejects_existing_shared_lease_before_model_files(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            lease = root / "shared/inference.lock"
            lease.mkdir(parents=True)
            spec = {"run_id": "case-one-01", "port": 8873, "model_id": endpoint.BASE_ID,
                    "source_sha256": "a" * 64, "plan_sha256": "b" * 64}
            with patch.object(endpoint, "STATE", root), patch.object(mini, "LEASE", lease), patch.object(
                    mini, "require_mini"), patch.object(mini, "require_idle"), patch.object(
                    endpoint.local, "verify") as verify:
                with self.assertRaisesRegex(RuntimeError, "lease is held"):
                    endpoint._preflight(spec)
                verify.assert_not_called()

    def test_uncertain_worker_cleanup_retains_shared_lease(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            state = root / "state"
            lease = root / "shared/inference.lock"
            lease.parent.mkdir()
            spec = {
                "run_id": "case-one-01", "worker_deadline_seconds": 60,
                "source_sha256": "a" * 64, "plan_sha256": "b" * 64,
            }

            def launch(slot, command, **kwargs):
                slot.process = SimpleNamespace(pid=123)
                return []

            with patch.object(endpoint, "ROOT", root), patch.object(endpoint, "STATE", state), patch.object(
                    endpoint, "_preflight"), patch.object(mini, "LEASE", lease), patch.object(
                    mini, "LEGACY_LEASE", root / "legacy.lock"), patch.object(
                    endpoint.owned, "defer_termination_signals",
                    side_effect=lambda: nullcontext([])), patch.object(
                    endpoint.owned, "launch", side_effect=launch), patch.object(
                    endpoint.owned, "peek_exited", return_value=True), patch.object(
                    endpoint.owned, "cleanup", side_effect=RuntimeError("uncertain cleanup")):
                with self.assertRaisesRegex(RuntimeError, "uncertain cleanup"):
                    endpoint._supervise(spec, {}, root / "spec.json", "c" * 64, "token")
            self.assertTrue(lease.exists())
            receipt = json.loads((state / "serving/runs/case-one-01/RELEASE.json").read_text())
            self.assertFalse(receipt["owned_cleanup_confirmed"])
            self.assertFalse(receipt["lease_released"])

    def test_owner_stop_waits_for_worker_exit_before_owned_cleanup(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            state = root / "state"
            lease = root / "shared/inference.lock"
            lease.parent.mkdir()
            spec = {
                "run_id": "case-one-01", "worker_deadline_seconds": 60,
                "source_sha256": "a" * 64, "plan_sha256": "b" * 64,
            }

            def launch(slot, command, **kwargs):
                slot.process = SimpleNamespace(pid=123)
                (state / "serving/runs/case-one-01/STOP").touch()
                return []

            with patch.object(endpoint, "ROOT", root), patch.object(endpoint, "STATE", state), patch.object(
                    endpoint, "_preflight"), patch.object(mini, "LEASE", lease), patch.object(
                    mini, "LEGACY_LEASE", root / "legacy.lock"), patch.object(
                    endpoint.owned, "defer_termination_signals",
                    side_effect=lambda: nullcontext([])), patch.object(
                    endpoint.owned, "launch", side_effect=launch), patch.object(
                    endpoint.owned, "peek_exited",
                    side_effect=[False, False, True, True]), patch.object(
                    endpoint.owned, "cleanup", return_value=(0, [], [])) as cleanup, patch.object(
                    endpoint.time, "sleep"):
                result = endpoint._supervise(spec, {}, root / "spec.json", "c" * 64, "token")
            cleanup.assert_called_once()
            self.assertEqual((result["reason"], result["worker_exit_code"]),
                             ("owner_stop", 0))
            self.assertFalse(lease.exists())
            release = json.loads((state / "serving/runs/case-one-01/RELEASE.json").read_text())
            self.assertEqual((release["reason"], release["worker_exit_code"]),
                             ("owner_stop", 0))
            self.assertTrue(release["owned_cleanup_confirmed"])
            self.assertTrue(release["lease_released"])


if __name__ == "__main__":
    unittest.main()
