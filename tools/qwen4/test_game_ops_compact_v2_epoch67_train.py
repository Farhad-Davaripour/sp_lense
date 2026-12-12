"""Model-free gates for the immutable Research5 epoch-6/7 continuation."""
from __future__ import annotations

import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import game_ops_compact_v2_epoch67_controller as controller
import game_ops_compact_v2_epoch67_train as stage
import qualify


class Epoch67TrainingTests(unittest.TestCase):
    def test_protocol_pins_exact_parent_and_two_global_epochs(self):
        plan = stage.load_protocol(stage.PROTOCOL_SHA256)
        self.assertEqual(plan["training"]["global_epochs"], [6, 7])
        self.assertEqual(plan["training"]["cumulative_updates"],
                         {6: 2340, 7: 2730})
        self.assertEqual(plan["parent"]["epoch05_optimizer_sha256"],
                         stage.PARENT_OPTIMIZER_SHA)
        with self.assertRaisesRegex(qualify.GateError, "protocol SHA"):
            stage.load_protocol("0" * 64)

    def test_exact_original_mix_uses_global_epoch_shuffle(self):
        original = [{"schema": qualify.ROW_SCHEMA, "id": f"o{i}"}
                    for i in range(136)]
        prior = [{"schema": stage.v1.ROW_SCHEMA, "id": f"p{i}"}
                 for i in range(60)]
        new = [{"schema": stage.v2.ROW_SCHEMA, "id": f"n{i}"}
               for i in range(88)] + [
                   {"schema": stage.v2.ROW_SCHEMA,
                    "id": stage.v2.DISCOVERY_ID}]
        rows = original + prior + new
        reference = original + prior + new * 2 + [new[-1]] * 16
        random.Random(stage.SEED + 6).shuffle(reference)
        sixth = stage.mixed_epoch(rows, 6, {"updates_per_epoch": 390})
        self.assertEqual([row["id"] for row in sixth],
                         [row["id"] for row in reference])
        self.assertEqual(len(sixth), 390)
        self.assertEqual(sum(row["id"] == stage.v2.DISCOVERY_ID
                             for row in sixth), 18)
        self.assertNotEqual(sixth, stage.mixed_epoch(
            rows, 7, {"updates_per_epoch": 390}))
        with self.assertRaisesRegex(qualify.GateError, "global epoch"):
            stage.mixed_epoch(rows, 1, {"updates_per_epoch": 390})

    def test_new_ledger_requires_cumulative_2340_and_no_partial_epoch7(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            epoch = run / "epoch06"
            adapters = epoch / "adapters"
            adapters.mkdir(parents=True)
            files = {}
            for name in ("adapters/adapters.safetensors", "optimizer.safetensors",
                         "LOGIT_REFERENCE.safetensors", "DEV_ROWS.jsonl",
                         "DEV_SUMMARY.json"):
                file = epoch / name
                file.write_bytes(name.encode())
                files[name] = (str(file), qualify.sha256(file))
            config = adapters / "adapter_config.json"
            config.write_text("{}", encoding="utf-8")
            candidate = {"schema": stage.CANDIDATE_SCHEMA,
                "status": "complete", "candidate_role": "epoch67_monitor",
                "epoch": 6, "optimizer_updates": 2340,
                "updates_per_epoch": 390, "run_manifest_sha256": "a" * 64,
                "protocol_sha256": stage.PROTOCOL_SHA256,
                "source_manifest_sha256": stage.SOURCE_SHA256,
                "dataset_manifest_sha256": stage.DATASET_SHA256,
                "model_identity_sha256": stage.BASE_IDENTITY_SHA256,
                "target_mapping_sha256": stage.TARGET_MAPPING_SHA256,
                "parent_epoch05_candidate_sha256": stage.PARENT_CANDIDATE_SHA,
                "rank": 16, "target_preset": "shared_block",
                "optimizer_initialization":
                    "exact_continuation_from_parent_epoch05",
                "adapter_path": files["adapters/adapters.safetensors"][0],
                "adapter_sha256": files["adapters/adapters.safetensors"][1],
                "adapter_config_sha256": qualify.sha256(config),
                "optimizer_path": files["optimizer.safetensors"][0],
                "optimizer_sha256": files["optimizer.safetensors"][1],
                "logit_reference_path": files["LOGIT_REFERENCE.safetensors"][0],
                "logit_reference_sha256": files["LOGIT_REFERENCE.safetensors"][1],
                "dev_rows_path": files["DEV_ROWS.jsonl"][0],
                "dev_rows_sha256": files["DEV_ROWS.jsonl"][1],
                "dev_summary_path": files["DEV_SUMMARY.json"][0],
                "dev_summary_sha256": files["DEV_SUMMARY.json"][1]}
            path = epoch / "CANDIDATE.json"
            path.write_bytes(stage.canonical(candidate))
            ledger = run / "CHECKPOINTS.jsonl"
            ledger.write_bytes(stage.canonical({"epoch": 6,
                "optimizer_updates": 2340, "candidate_path": str(path),
                "candidate_sha256": qualify.sha256(path)}))
            with patch.object(stage.qualify, "within_local",
                              side_effect=lambda path, **_: Path(path)):
                self.assertEqual(len(stage.checkpoint_records(
                    run, "a" * 64, {})), 1)
                (run / "epoch07").mkdir()
                with self.assertRaisesRegex(qualify.GateError, "Partial"):
                    stage.checkpoint_records(run, "a" * 64, {})
                (run / "epoch07").rmdir()
                candidate["optimizer_updates"] = 1950
                path.write_bytes(stage.canonical(candidate))
                ledger.write_bytes(stage.canonical({"epoch": 6,
                    "optimizer_updates": 2340, "candidate_path": str(path),
                    "candidate_sha256": qualify.sha256(path)}))
                with self.assertRaisesRegex(qualify.GateError,
                                            "candidate source or optimizer"):
                    stage.checkpoint_records(run, "a" * 64, {})

    def test_monitor_gate_rejects_tampered_audit(self):
        with tempfile.TemporaryDirectory(dir=qualify.STUDY_LOCAL) as folder:
            root = Path(folder)
            cohort = root / "epoch06"
            audits = cohort / "audits"
            audits.mkdir(parents=True)
            paths = {}
            hashes = {}
            for seed in stage.DEV_SEEDS:
                path = audits / f"{seed}.json"
                path.write_bytes(stage.canonical({
                    "schema":
                      "research5.qwen4-game-ops-compact-v2-epoch67-game-audit.v1",
                    "phase": "monitor", "arm": "qwen4_r5_epoch06",
                    "seed": seed, "integrity_status": "verified",
                    "evidence_status": "audited_complete",
                    "replay_passed": True}))
                paths[str(seed)] = str(path.resolve())
                hashes[str(seed)] = qualify.sha256(path)
            profile = root / "profile.yaml"
            profile.write_text("sealed profile", encoding="utf-8")
            summary = cohort / "SUMMARY.json"
            summary.write_bytes(stage.canonical({
                "schema": stage.EVAL_SUMMARY_SCHEMA,
                "profile_id": stage.EVAL_PROFILE_ID,
                "profile_sha256": qualify.sha256(profile),
                "phase": "monitor", "arm": "qwen4_r5_epoch06",
                "seeds": list(stage.DEV_SEEDS),
                "planned_cases": 3, "attempted_cases": 3,
                "audited_complete": 3, "incomplete_unknown": 0,
                "survived_48h": 0,
                "candidate_sha256": "b" * 64,
                "run_manifest_sha256": "c" * 64,
                "case_audit_path_by_seed": paths,
                "case_audit_sha256": hashes}))
            with patch.object(stage, "MONITOR_ROOT", root), \
                 patch.object(stage, "tracked", return_value=profile):
                stage.verify_monitor_summary(summary,
                    arm="qwen4_r5_epoch06", candidate_sha="b" * 64,
                    run_manifest_sha="c" * 64)
                (audits / f"{stage.DEV_SEEDS[0]}.json").write_text(
                    "tampered", encoding="utf-8")
                with self.assertRaisesRegex(qualify.GateError,
                                            "audit changed"):
                    stage.verify_monitor_summary(summary,
                        arm="qwen4_r5_epoch06", candidate_sha="b" * 64,
                        run_manifest_sha="c" * 64)

    def test_controller_binds_new_trainer_and_protocol(self):
        argv = ["train-epoch", "--protocol-sha256",
                stage.PROTOCOL_SHA256, "--output-dir", "/tmp/epoch67"]
        command = controller.command_for("train-epoch", argv)
        self.assertEqual(command[-len(argv):], argv)
        self.assertEqual(Path(command[2]).name,
                         "game_ops_compact_v2_epoch67_train.py")
        self.assertEqual(controller.ROLES["train-epoch"],
                         "epoch67_train_epoch")
        with self.assertRaisesRegex(qualify.GateError,
                                    "exact staged trainer"):
            controller.command_for("train-epoch", ["pilot-restore", *argv[1:]])

    def test_parent_pilot_needs_inference_and_adam_reload(self):
        with tempfile.TemporaryDirectory(dir=qualify.STUDY_LOCAL) as folder:
            root = Path(folder)
            pilots = root / "pilots"
            attempt = pilots / "pilot_0001"
            attempt.mkdir(parents=True)
            path = attempt / "PARENT_RESTORE_VERIFIED.json"
            value = {"schema": stage.PILOT_SCHEMA,
                     "status": "verified", "optimizer_updates": 0,
                     "protocol_sha256": stage.PROTOCOL_SHA256,
                     "parent_candidate_sha256": stage.PARENT_CANDIDATE_SHA,
                     "parent_adapter_sha256": stage.PARENT_ADAPTER_SHA,
                     "parent_optimizer_sha256": stage.PARENT_OPTIMIZER_SHA,
                     "source_manifest_sha256": stage.SOURCE_SHA256,
                     "dataset_manifest_sha256": stage.DATASET_SHA256,
                     "adapter_values_exact": True,
                     "adam_state_exact": True,
                     "adam_step": stage.PARENT_STEP,
                     "fixed_token_logit_max_abs": 0.0,
                     "inference_reload": {
                         "adapter_tensor_max_abs": 0.0,
                         "fixed_token_logit_max_abs": 0.0,
                         "optimizer_updates_after_reload": 0}}
            path.write_bytes(stage.canonical(value))
            with patch.object(stage, "PILOTS", pilots):
                stage.verify_pilot(path, {})
                value["inference_reload"]["adapter_tensor_max_abs"] = 1.0
                path.write_bytes(stage.canonical(value))
                with self.assertRaisesRegex(qualify.GateError,
                                            "adapter/Adam restore pilot"):
                    stage.verify_pilot(path, {})


if __name__ == "__main__":
    unittest.main()
