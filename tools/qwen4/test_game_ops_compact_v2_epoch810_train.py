"""Model-free gates for the immutable Research5 epoch-8/9/10 continuation."""
from __future__ import annotations

import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import game_ops_compact_v2_epoch810_controller as controller
import game_ops_compact_v2_epoch810_train as stage
import qualify


class Epoch810TrainingTests(unittest.TestCase):
    def test_protocol_pins_exact_parent_and_three_global_epochs(self):
        plan = stage.load_protocol(stage.PROTOCOL_SHA256)
        self.assertEqual(plan["training"]["global_epochs"], [8, 9, 10])
        self.assertEqual(plan["training"]["cumulative_updates"],
                         {8: 3120, 9: 3510, 10: 3900})
        self.assertEqual(plan["parent"]["epoch07_optimizer_sha256"],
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
        random.Random(stage.SEED + 8).shuffle(reference)
        eighth = stage.mixed_epoch(rows, 8, {"updates_per_epoch": 390})
        self.assertEqual([row["id"] for row in eighth],
                         [row["id"] for row in reference])
        self.assertEqual(len(eighth), 390)
        self.assertEqual(sum(row["id"] == stage.v2.DISCOVERY_ID
                             for row in eighth), 18)
        self.assertNotEqual(eighth, stage.mixed_epoch(
            rows, 9, {"updates_per_epoch": 390}))
        self.assertNotEqual(eighth, stage.mixed_epoch(
            rows, 10, {"updates_per_epoch": 390}))
        with self.assertRaisesRegex(qualify.GateError, "global epoch"):
            stage.mixed_epoch(rows, 7, {"updates_per_epoch": 390})

    def test_new_ledger_requires_cumulative_3120_and_no_partial_epoch9(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            epoch = run / "epoch08"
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
                "status": "complete", "candidate_role": "epoch810_monitor",
                "epoch": 8, "optimizer_updates": 3120,
                "updates_per_epoch": 390, "run_manifest_sha256": "a" * 64,
                "protocol_sha256": stage.PROTOCOL_SHA256,
                "source_manifest_sha256": stage.SOURCE_SHA256,
                "dataset_manifest_sha256": stage.DATASET_SHA256,
                "model_identity_sha256": stage.BASE_IDENTITY_SHA256,
                "target_mapping_sha256": stage.TARGET_MAPPING_SHA256,
                "parent_epoch07_candidate_sha256": stage.PARENT_CANDIDATE_SHA,
                "parent_epoch07_adapter_sha256": stage.PARENT_ADAPTER_SHA,
                "parent_epoch07_optimizer_sha256": stage.PARENT_OPTIMIZER_SHA,
                "rank": 16, "target_preset": "shared_block",
                "optimizer_initialization":
                    "exact_continuation_from_parent_epoch07",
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
            ledger.write_bytes(stage.canonical({"epoch": 8,
                "optimizer_updates": 3120, "candidate_path": str(path),
                "candidate_sha256": qualify.sha256(path)}))
            with patch.object(stage.qualify, "within_local",
                              side_effect=lambda path, **_: Path(path)):
                self.assertEqual(len(stage.checkpoint_records(
                    run, "a" * 64, {})), 1)
                (run / "epoch09").mkdir()
                with self.assertRaisesRegex(qualify.GateError, "Partial"):
                    stage.checkpoint_records(run, "a" * 64, {})
                (run / "epoch09").rmdir()
                candidate["optimizer_updates"] = 2730
                path.write_bytes(stage.canonical(candidate))
                ledger.write_bytes(stage.canonical({"epoch": 8,
                    "optimizer_updates": 3120, "candidate_path": str(path),
                    "candidate_sha256": qualify.sha256(path)}))
                with self.assertRaisesRegex(qualify.GateError,
                                            "candidate source or optimizer"):
                    stage.checkpoint_records(run, "a" * 64, {})

    def test_monitor_gate_rejects_tampered_audit(self):
        with tempfile.TemporaryDirectory(dir=qualify.STUDY_LOCAL) as folder:
            root = Path(folder)
            cohort = root / "epoch08"
            audits = cohort / "audits"
            audits.mkdir(parents=True)
            paths = {}
            hashes = {}
            time_paths = {}
            time_hashes = {}
            time_dir = root / "case_time" / "qwen4_r5_epoch08"
            time_dir.mkdir(parents=True)
            for seed in stage.DEV_SEEDS:
                path = audits / f"{seed}.json"
                path.write_bytes(stage.canonical({
                    "schema":
                      "research5.qwen4-game-ops-compact-v2-epoch810-game-audit.v1",
                    "phase": "monitor", "arm": "qwen4_r5_epoch08",
                    "seed": seed, "integrity_status": "verified",
                    "evidence_status": "audited_complete",
                    "replay_passed": True}))
                paths[str(seed)] = str(path.resolve())
                hashes[str(seed)] = qualify.sha256(path)
                time_path = time_dir / f"{seed}_qwen4_r5_epoch08.json"
                time_path.write_bytes(stage.canonical({
                    "schema":
                      "research5.qwen4-game-ops-compact-v2-epoch810-case-time-lease.v1",
                    "status": "sealed_case_time_replay_only",
                    "case": {"phase": "monitor", "arm": "qwen4_r5_epoch08",
                             "seed": seed}}))
                time_paths[str(seed)] = str(time_path.resolve())
                time_hashes[str(seed)] = qualify.sha256(time_path)
            profile = root / "profile.yaml"
            profile.write_text("sealed profile", encoding="utf-8")
            summary = cohort / "SUMMARY.json"
            summary.write_bytes(stage.canonical({
                "schema": stage.EVAL_SUMMARY_SCHEMA,
                "profile_id": stage.EVAL_PROFILE_ID,
                "profile_sha256": qualify.sha256(profile),
                "phase": "monitor", "arm": "qwen4_r5_epoch08",
                "seeds": list(stage.DEV_SEEDS),
                "planned_cases": 3, "attempted_cases": 3,
                "audited_complete": 3, "incomplete_unknown": 0,
                "survived_48h": 0,
                "candidate_sha256": "b" * 64,
                "run_manifest_sha256": "c" * 64,
                "case_audit_path_by_seed": paths,
                "case_audit_sha256": hashes,
                "case_time_receipt_path_by_seed": time_paths,
                "case_time_receipt_sha256": time_hashes}))
            with patch.object(stage, "MONITOR_ROOT", root), \
                 patch.object(stage, "CASE_TIME_ROOT", root / "case_time"), \
                 patch.object(stage, "tracked", return_value=profile):
                stage.verify_monitor_summary(summary,
                    arm="qwen4_r5_epoch08", candidate_sha="b" * 64,
                    run_manifest_sha="c" * 64)
                first_audit = audits / f"{stage.DEV_SEEDS[0]}.json"
                original_audit = first_audit.read_bytes()
                first_audit.write_text(
                    "tampered", encoding="utf-8")
                with self.assertRaisesRegex(qualify.GateError,
                                            "audit changed"):
                    stage.verify_monitor_summary(summary,
                        arm="qwen4_r5_epoch08", candidate_sha="b" * 64,
                        run_manifest_sha="c" * 64)
                first_audit.write_bytes(original_audit)
                (time_dir / f"{stage.DEV_SEEDS[0]}_qwen4_r5_epoch08.json").write_text(
                    "tampered", encoding="utf-8")
                with self.assertRaisesRegex(qualify.GateError,
                                            "case-time receipt changed"):
                    stage.verify_monitor_summary(summary,
                        arm="qwen4_r5_epoch08", candidate_sha="b" * 64,
                        run_manifest_sha="c" * 64)

    def test_epoch10_needs_adam3510_and_earlier_epoch8_monitor(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            prior = run / "epoch09"
            prior.mkdir()
            (prior / "CANDIDATE.json").write_bytes(stage.canonical({
                "adapter_sha256": "a" * 64}))
            reload_path = prior / "EPOCH_RELOAD_VERIFIED.json"
            reload = {"schema": stage.RELOAD_SCHEMA,
                      "status": "verified", "epoch": 9,
                      "optimizer_updates": 0,
                      "candidate_optimizer_updates": 3510,
                      "candidate_sha256": "9" * 64,
                      "adapter_sha256": "a" * 64,
                      "run_manifest_sha256": "m" * 64,
                      "protocol_sha256": stage.PROTOCOL_SHA256,
                      "adapter_values_exact": True,
                      "adam_state_exact": True, "adam_step": 3510,
                      "adapter_tensor_max_abs": 0,
                      "fixed_token_logit_max_abs": 0.0}
            reload_path.write_bytes(stage.canonical(reload))
            args = SimpleNamespace(
                previous_monitor_receipt=Path("prior9"),
                earlier_monitor_receipt=None,
                monitor_base_receipt=Path("base"),
                monitor_epoch05_receipt=Path("anchor5"),
                monitor_epoch07_receipt=Path("anchor7"))
            checkpoints = [{"candidate_sha256": "8" * 64},
                           {"candidate_sha256": "9" * 64}]
            with patch.object(stage, "verify_monitor_summary",
                              return_value={"summary_sha256": "s" * 64}):
                with self.assertRaisesRegex(qualify.GateError,
                                            "Epoch10 requires epoch8 monitor"):
                    stage.prior_epoch_gate(args, run, "m" * 64,
                                           checkpoints, 10)
                args.earlier_monitor_receipt = Path("earlier8")
                reload["adam_step"] = 3509
                reload_path.write_bytes(stage.canonical(reload))
                with self.assertRaisesRegex(qualify.GateError,
                                            "Previous epoch exact"):
                    stage.prior_epoch_gate(args, run, "m" * 64,
                                           checkpoints, 10)
                reload["adam_step"] = 3510
                reload_path.write_bytes(stage.canonical(reload))
            def verified(path, **kwargs):
                if path == Path("earlier8"):
                    raise qualify.GateError("tampered epoch8 monitor")
                return {"summary_sha256": "s" * 64}
            with patch.object(stage, "verify_monitor_summary",
                              side_effect=verified):
                with self.assertRaisesRegex(qualify.GateError,
                                            "tampered epoch8 monitor"):
                    stage.prior_epoch_gate(args, run, "m" * 64,
                                           checkpoints, 10)
            with patch.object(stage, "verify_monitor_summary",
                              return_value={"summary_sha256": "s" * 64}) as gate:
                row = stage.prior_epoch_gate(args, run, "m" * 64,
                                             checkpoints, 10)
                self.assertEqual(row["earlier"]["summary_sha256"], "s" * 64)
                self.assertTrue(any(call.args[0] == Path("earlier8") and
                    call.kwargs["arm"] == "qwen4_r5_epoch08" and
                    call.kwargs["candidate_sha"] == "8" * 64
                    for call in gate.call_args_list))

    def test_controller_binds_new_trainer_and_protocol(self):
        argv = ["train-epoch", "--protocol-sha256",
                stage.PROTOCOL_SHA256, "--output-dir", "/tmp/epoch810"]
        command = controller.command_for("train-epoch", argv)
        self.assertEqual(command[-len(argv):], argv)
        self.assertEqual(Path(command[2]).name,
                         "game_ops_compact_v2_epoch810_train.py")
        self.assertEqual(controller.ROLES["train-epoch"],
                         "epoch810_train_epoch")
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
