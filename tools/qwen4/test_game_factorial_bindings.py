"""CPU-only factorial binding construction with fake selected checkpoint files."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import game_factorial_bindings as builder
import game_factorial_cohort as cohort
import game_factorial_protocol as factorial
import game_inference as inference
import qualify


class BindingTests(unittest.TestCase):
    def test_read_only_plan_has_twelve_fresh_cases(self):
        value = builder.plan_bindings()
        self.assertEqual(value["status"], "read_only_no_model_load")
        self.assertEqual(len(value["cases"]), 12)
        self.assertEqual(value["lease_seconds"], 74700)
        self.assertFalse(value["writes"])

    def test_sealed_batch_uses_new_profile_and_hashes(self):
        with tempfile.TemporaryDirectory(dir=qualify.STUDY_LOCAL) as folder:
            root = Path(folder)
            model, adapter_dir = root / "model", root / "adapter"
            model.mkdir()
            adapter_dir.mkdir()
            inputs = {"model_dir": model, "adapter_dir": adapter_dir,
                      "output_dir": root / "factorial_bindings" / "batch_001"}
            for key in builder.REQUIRED:
                if key in inputs:
                    continue
                path = root / (key + ".json")
                path.write_text("{}", encoding="utf-8")
                inputs[key] = path
            expected_identity = qualify.sha256(inputs["identity_manifest"])
            def validate(binding):
                return SimpleNamespace(case_id=binding["case_id"],
                    arm=binding["arm"], condition=binding["condition"],
                    profile_id=binding["profile_id"],
                    protocol_sha256=binding["protocol_sha256"],
                    system_instruction_sha256=binding["system_instruction_sha256"],
                    adapter_sha256="a" * 64 if binding["arm"] ==
                        "qwen4_r5_adapter" else None,
                    seed_freshness_receipt_path=Path(
                        binding["seed_freshness_receipt_path"]).resolve(),
                    seed_freshness_receipt_sha256=binding[
                        "seed_freshness_receipt_sha256"],
                    binding_sha256=inference._binding_hash(binding))
            with patch.object(builder, "ROOT", root / "factorial_bindings"), \
                 patch.object(inference, "BASE_IDENTITY_SHA256", expected_identity), \
                 patch.object(inference, "_verify_adapter"), \
                 patch.object(builder.freshness, "verify_mini_receipt",
                              return_value={"windows_r4_receipt_sha256": "w" * 64}), \
                 patch.object(qualify, "host_check", return_value={}), \
                 patch.object(qualify, "check_foreign_workloads", return_value={}):
                result = builder.build_bindings(inputs,
                    now=datetime.now(timezone.utc), validate=validate)
            self.assertEqual(result["bindings"], 12)
            batch = Path(result["directory"])
            manifest = json.loads((batch / "_meta" / "MANIFEST.json").read_bytes())
            self.assertEqual(manifest["schema"], builder.SCHEMA)
            self.assertEqual(manifest["protocol_sha256"], factorial.PROTOCOL_SHA256)
            self.assertEqual(manifest["lease_seconds"], 74700)
            self.assertEqual(manifest["prelaunch_scheduling_margin_seconds"], 3600)
            self.assertEqual(manifest["postlaunch_scheduling_margin_seconds"], 3600)
            self.assertEqual(len(manifest["bindings"]), 12)
            for row in manifest["bindings"]:
                binding = json.loads((batch / row["binding_path"]).read_bytes())
                lease = json.loads((batch / row["lease_path"]).read_bytes())
                self.assertEqual(binding["schema"], inference.FACTORIAL_SCHEMA)
                self.assertEqual(binding["protocol_sha256"], factorial.PROTOCOL_SHA256)
                self.assertEqual(binding["system_instruction_sha256"],
                                 factorial.SYSTEM_SHA256[row["condition"]])
                self.assertEqual(lease["owner"], "qwen4-game-factorial")
                self.assertEqual(lease["case_id"], row["case_id"])
            with patch.object(inference, "validate_binding", side_effect=validate), \
                 patch.object(cohort.freshness, "verify_mini_receipt",
                              return_value={"windows_r4_receipt_sha256": "w" * 64}):
                admitted = cohort.validate_bindings(batch, factorial.order())
            self.assertEqual(len(admitted), 12)


if __name__ == "__main__":
    unittest.main()
