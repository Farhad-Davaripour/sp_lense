"""CPU-only fixed-cohort binding/lease tests; no model or R4 imports."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

import game_bindings as builder
import game_cohort
import game_inference as inference
import qualify


class GameBindingsTests(unittest.TestCase):
    def fixture(self, root: Path) -> dict:
        model = root / "model"
        model.mkdir()
        adapter = root / "adapter"
        adapter.mkdir()
        paths = {name: root / name for name in (
            "identity_manifest", "patch_file", "tokenizer_manifest",
            "candidate_path", "selection_path", "winner_verified_path")}
        for path in paths.values():
            path.write_text("{}", encoding="utf-8")
        return {"model_dir": model, "adapter_dir": adapter,
                **paths, "output_dir": root / "game" / "bindings" / "batch01"}

    def test_read_only_plan_is_fixed_six_case_order(self):
        with tempfile.TemporaryDirectory(dir=qualify.LOCAL) as folder:
            target = Path(folder) / "new_batch"
            plan = builder.plan_bindings({"output_dir": target})
            self.assertEqual(plan["status"], "read_only_plan")
            self.assertEqual(plan["lease_seconds"], 42300)
            self.assertEqual([row["arm"] for row in plan["cases"]], [
                "qwen4_base", "qwen4_r5_adapter", "qwen4_r5_adapter",
                "qwen4_base", "qwen4_base", "qwen4_r5_adapter"])
            self.assertEqual(len(plan["cases"]), 6)
            self.assertNotIn("output_dir", plan["missing_gates"])
            self.assertIn("winner_verified_path", plan["missing_gates"])
            self.assertFalse(target.exists())

    def test_build_seals_six_hash_bound_bindings_and_fresh_leases(self):
        with tempfile.TemporaryDirectory(dir=qualify.STUDY_LOCAL) as folder:
            inputs = self.fixture(Path(folder))
            validator = Mock(side_effect=lambda row: SimpleNamespace(
                case_id=row["case_id"], arm=row["arm"],
                world_seed=int(row["case_id"].rsplit("/", 1)[1]),
                adapter_sha256=("a" * 64 if row["arm"] == "qwen4_r5_adapter" else None),
                binding_sha256="f" * 64))
            now = datetime.now(timezone.utc)
            with (patch.object(builder, "BINDING_ROOT", inputs["output_dir"].parent),
                  patch.object(builder.inference, "BASE_IDENTITY_SHA256",
                               qualify.sha256(inputs["identity_manifest"])),
                  patch.object(builder.inference, "_verify_adapter",
                               return_value=(inputs["adapter_dir"], "a" * 64)),
                  patch.object(qualify, "host_check", return_value={}),
                  patch.object(qualify, "check_foreign_workloads", return_value={})):
                result = builder.build_bindings(inputs, now=now, validate=validator)
                self.assertEqual(result["status"], "sealed")
                self.assertEqual(validator.call_count, 6)
                directory = inputs["output_dir"]
                self.assertEqual(len(list(directory.glob("*.json"))), 6)
                manifest = json.loads((directory / "_meta/MANIFEST.json").read_text())
                self.assertEqual(manifest["schema"], builder.SCHEMA)
                self.assertEqual(manifest["lease_seconds"], 42300)
                self.assertEqual(manifest["isolation_allowance_seconds"], 2700)
                self.assertEqual(manifest["scheduling_margin_seconds"], 7200)
                simulated_launch = now + timedelta(seconds=3 * 900)
                expiry = datetime.fromisoformat(manifest["expires_utc"])
                self.assertGreaterEqual(
                    (expiry - simulated_launch).total_seconds(), 6 * 5400)
                self.assertEqual(len(manifest["bindings"]), 6)
                for row in manifest["bindings"]:
                    binding_path = directory / row["binding_path"]
                    lease_path = directory / row["lease_path"]
                    self.assertEqual(qualify.sha256(binding_path),
                                     row["binding_file_sha256"])
                    self.assertEqual(qualify.sha256(lease_path), row["lease_sha256"])
                    lease = json.loads(lease_path.read_text())
                    self.assertEqual(lease["owner"], "qwen4-game")
                    self.assertEqual(lease["case_id"], row["case_id"])
                    self.assertEqual(lease["expires_utc"], manifest["expires_utc"])
                class AfterIsolation(datetime):
                    @classmethod
                    def now(cls, tz=None):
                        return now + timedelta(seconds=3 * 900)

                rows = [(case["seed"], case["arm"]) for case in builder._protocol_cases()]
                with (patch.object(game_cohort, "datetime", AfterIsolation),
                      patch.object(inference, "validate_binding", side_effect=validator.side_effect)):
                    validated = game_cohort.validate_bindings(directory, rows)
                self.assertEqual(len(validated), 6)
                with self.assertRaisesRegex(builder.BindingBuildError, "overwrite"):
                    builder.build_bindings(inputs, now=now, validate=validator)

    def test_missing_winner_refuses_before_creating_batch(self):
        with tempfile.TemporaryDirectory(dir=qualify.LOCAL) as folder:
            inputs = self.fixture(Path(folder))
            inputs["winner_verified_path"].unlink()
            with self.assertRaisesRegex(builder.BindingBuildError,
                                        "Missing required R5 input: winner_verified_path"):
                builder.build_bindings(inputs)
            self.assertFalse(inputs["output_dir"].exists())

    def test_unverified_winner_refuses_before_creating_batch(self):
        with tempfile.TemporaryDirectory(dir=qualify.LOCAL) as folder:
            inputs = self.fixture(Path(folder))
            (inputs["adapter_dir"] / "adapters.safetensors").write_bytes(b"adapter")
            (inputs["adapter_dir"] / "adapter_config.json").write_text("{}", encoding="utf-8")
            with patch.object(inference, "BASE_IDENTITY_SHA256",
                              qualify.sha256(inputs["identity_manifest"])):
                with self.assertRaises(inference.InferenceGateError):
                    builder.build_bindings(inputs)
            self.assertFalse(inputs["output_dir"].exists())


if __name__ == "__main__":
    unittest.main()
