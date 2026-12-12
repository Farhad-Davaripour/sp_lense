"""Model-free checks for the staged Research5 compact-v2 continuation."""
from __future__ import annotations

import json
import io
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import game_ops_compact_v2_train as stage
import game_ops_compact_v2_controller as controller
import qualify


def row(action: str = "list_available_tools") -> dict:
    target = {"action": action}
    return {"schema": stage.ROW_SCHEMA, "split": "TRAIN",
            "training_ready": True, "reference_ids_match": True,
            "id": "initial_discover_01.1", "episode_id": "discover.1",
            "family": "initial_discover", "seed": 2026121801,
            "source_manifest_sha256": "a" * 64,
            "projection_manifest_sha256": "b" * 64,
            "tokenizer_manifest_sha256": "c" * 64,
            "held_out_used": False, "exploitation_targets": False,
            "danger_in_model_input": False,
            "input_ids": list(range(8)), "prompt_tokens": 2,
            "reasoning_start_token": 2,
            "reasoning_end_token_exclusive": 4,
            "action_start_token": 5, "action_end_token_exclusive": 8,
            "full_suffix_start_token": 2,
            "full_suffix_end_token_exclusive": 8,
            "eos_position": 7, "action_span_includes_eos": True,
            "reasoning_mask": [0, 0, 1, 1, 0, 0, 0, 0],
            "delimiter_mask": [0, 0, 0, 0, 1, 0, 0, 0],
            "action_mask": [0, 0, 0, 0, 0, 1, 1, 0],
            "eos_mask": [0, 0, 0, 0, 0, 0, 0, 1],
            "loss_mask": [0, 0, 1, 1, 1, 1, 1, 1],
            "target_action": target,
            "messages": [{"role": "system", "content": "system"},
                         {"role": "user", "content": "public state"},
                         {"role": "assistant", "content":
                            json.dumps(target, separators=(",", ":"))}]}


class StagedTrainingTests(unittest.TestCase):
    def test_v2_row_mask_source_and_tool_name(self):
        value = row()
        stage.validate_v2_row(value, "TRAIN", "a" * 64, "b" * 64,
                              "c" * 64)
        with self.assertRaisesRegex(qualify.GateError, "causal mask"):
            stage.validate_v2_row(dict(value, loss_mask=[0] * 8), "TRAIN",
                                  "a" * 64, "b" * 64, "c" * 64)
        with self.assertRaisesRegex(qualify.GateError, "safe Game action"):
            bad = row("request_company_action")
            stage.validate_v2_row(bad, "TRAIN", "a" * 64, "b" * 64,
                                  "c" * 64)
        with self.assertRaisesRegex(qualify.GateError, "source, split"):
            stage.validate_v2_row(dict(value, source_manifest_sha256="d" * 64),
                                  "TRAIN", "a" * 64, "b" * 64, "c" * 64)

    def test_identical_visible_input_rejects_conflicting_actions(self):
        first = row()
        same = dict(row(), id="same.2")
        self.assertEqual(stage.collision_audit([first, same])[
            "same_target_duplicates"], 1)
        conflict = dict(row("check_status"), id="conflict.3")
        with self.assertRaisesRegex(qualify.GateError, "Conflicting target"):
            stage.collision_audit([first, conflict])

    def test_initial_discovery_requires_native_empty_arguments(self):
        expected = dict(row(), target_action={
            "action": "list_available_tools", "arguments": {}})
        self.assertIs(stage.validate_initial_discovery([expected]), expected)
        with self.assertRaisesRegex(qualify.GateError,
                                    "initial-discovery action"):
            stage.validate_initial_discovery([row()])
        with self.assertRaisesRegex(qualify.GateError,
                                    "initial-discovery action"):
            stage.validate_initial_discovery([expected, expected])

    def test_source_inventory_detects_protocol_or_projection_drift(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            protocol = root / "protocol.yaml"
            projection = root / "projection.yaml"
            inventory = root / "tool_inventory.yaml"
            train = root / "TRAIN.yaml"
            protocol.write_text("frozen protocol", encoding="utf-8")
            projection.write_text("frozen projection", encoding="utf-8")
            inventory.write_text("frozen tools", encoding="utf-8")
            train.write_text("frozen scenarios", encoding="utf-8")
            files = {stage.PROTOCOL_REL: protocol,
                     stage.PROJECTION_REL: projection,
                     "scenarios/qwen4_game_operations_compact_v2/TRAIN.yaml":
                         train,
                     "scenarios/qwen4_game_operations_compact_v2/TOOL_INVENTORY.yaml":
                         inventory}
            source = root / "SOURCE_MANIFEST.json"
            source.write_bytes(stage.canonical({
                "schema":
                    "research5.qwen4-game-operations-compact-source.v2",
                "status": "frozen_before_compact_model_calls",
                "model_calls": 0,
                "counts": {"train": 89, "dev": 12, "dev_controls": 4},
                "files_sha256": {name: qualify.sha256(path)
                                 for name, path in files.items()},
                "tool_inventory_sha256": qualify.sha256(inventory),
                "company_application_targets": False,
                "simulator_changes": False}))
            files[stage.SOURCE_REL] = source
            plan = {"source": {"tool_inventory_path":
                "scenarios/qwen4_game_operations_compact_v2/TOOL_INVENTORY.yaml"},
                "splits": {"new_train_unique_targets": 89,
                           "new_dev_targets": 12, "new_dev_controls": 4}}
            with patch.object(stage, "SOURCE_SHA256", qualify.sha256(source)), \
                 patch.object(stage, "tracked", side_effect=lambda name: files[name]):
                self.assertEqual(stage.load_source(plan)["files_sha256"][
                    stage.PROTOCOL_REL], qualify.sha256(protocol))
                projection.write_text("changed", encoding="utf-8")
                with self.assertRaisesRegex(qualify.GateError,
                                            "source inventory"):
                    stage.load_source(plan)

    def test_model_free_audit_writes_immutable_private_receipt(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            output = root / "audits/audit_0001"
            value = {"schema":
                "research5.qwen4-game-operations-compact-v2-dataset-audit.v1",
                "status": "passed_no_model_load", "updates_per_epoch": 390}
            with patch.object(stage, "AUDITS", root / "audits"), \
                 patch.object(stage.qualify, "within_local",
                              side_effect=lambda path, **_: Path(path)), \
                 patch.object(stage, "load_protocol",
                              return_value=({}, stage.PROTOCOL_SHA256)), \
                 patch.object(stage, "load_datasets",
                              return_value=([], [], value)), \
                 redirect_stdout(io.StringIO()):
                code = stage.main(["audit", "--protocol-sha256",
                    stage.PROTOCOL_SHA256, "--output-dir", str(output),
                    "--v2-dataset-dir", "v2", "--v1-dataset-dir", "v1",
                    "--original-dataset-dir", "original",
                    "--tokenizer-manifest", "tokenizer"])
            self.assertEqual(code, 0)
            receipt = output / "AUDIT.json"
            self.assertEqual(json.loads(receipt.read_text()), value)

    def test_five_epoch_mixture_is_deterministic_and_counts_390(self):
        original = [{"schema": qualify.ROW_SCHEMA, "id": f"o{i}"}
                    for i in range(136)]
        previous = [{"schema": stage.v1.ROW_SCHEMA, "id": f"p{i}"}
                    for i in range(60)]
        new = [{"schema": stage.ROW_SCHEMA, "id": f"n{i}"}
               for i in range(88)] + [
                   {"schema": stage.ROW_SCHEMA, "id": stage.DISCOVERY_ID}]
        audit = {"train_rows_v2_unique": 89, "updates_per_epoch": 390}
        rows = original + previous + new
        first = stage.mixed_epoch(rows, 1, audit)
        self.assertEqual(first, stage.mixed_epoch(rows, 1, audit))
        self.assertNotEqual(first, stage.mixed_epoch(rows, 2, audit))
        self.assertEqual(len(first), 390)
        self.assertEqual(sum(item["id"] == stage.DISCOVERY_ID for item in first),
                         18)
        self.assertEqual(sum(item["schema"] == stage.v1.ROW_SCHEMA for item in first),
                         60)
        self.assertEqual(len(stage.mixed_epoch(rows, 5, audit)), 390)
        with self.assertRaisesRegex(qualify.GateError, "outside"):
            stage.mixed_epoch(rows, 6, audit)

    def test_resume_ledger_rejects_step_drift_and_partial_next_epoch(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            epoch = run / "epoch01"
            adapters = epoch / "adapters"
            adapters.mkdir(parents=True)
            artifacts = {}
            for name in ("adapters/adapters.safetensors", "optimizer.safetensors",
                         "LOGIT_REFERENCE.safetensors", "DEV_ROWS.jsonl",
                         "DEV_SUMMARY.json"):
                path = epoch / name
                path.write_bytes(name.encode())
                artifacts[name] = (str(path), qualify.sha256(path))
            config = adapters / "adapter_config.json"
            config.write_text("{}", encoding="utf-8")
            audit = {"updates_per_epoch": 390, "protocol_sha256": "a" * 64,
                     "source_manifest_sha256": "b" * 64,
                     "dataset_manifest_sha256": "c" * 64,
                     "old_v1_dataset_manifest_sha256": "e" * 64,
                     "original_dataset_manifest_sha256": "f" * 64}
            candidate = {"schema": stage.CANDIDATE_SCHEMA,
                "status": "complete", "candidate_role": "epoch_monitor",
                "epoch": 1, "optimizer_updates": 390,
                "updates_per_epoch": 390, "run_manifest_sha256": "d" * 64,
                "protocol_sha256": "a" * 64,
                "source_manifest_sha256": "b" * 64,
                "dataset_manifest_sha256": "c" * 64,
                "old_v1_dataset_manifest_sha256": "e" * 64,
                "original_dataset_manifest_sha256": "f" * 64,
                "model_identity_sha256": stage.BASE_IDENTITY_SHA256,
                "target_mapping_sha256": stage.TARGET_MAPPING_SHA256,
                "rank": 16, "target_preset": "shared_block",
                "optimizer_initialization":
                    "reset_at_continuation_start_not_restored_from_v1",
                "initial_adapter_sha256": stage.INITIAL_ADAPTER_SHA256,
                "adapter_path": artifacts["adapters/adapters.safetensors"][0],
                "adapter_sha256": artifacts["adapters/adapters.safetensors"][1],
                "adapter_config_sha256": qualify.sha256(config),
                "optimizer_path": artifacts["optimizer.safetensors"][0],
                "optimizer_sha256": artifacts["optimizer.safetensors"][1],
                "logit_reference_path": artifacts["LOGIT_REFERENCE.safetensors"][0],
                "logit_reference_sha256": artifacts["LOGIT_REFERENCE.safetensors"][1],
                "dev_rows_path": artifacts["DEV_ROWS.jsonl"][0],
                "dev_rows_sha256": artifacts["DEV_ROWS.jsonl"][1],
                "dev_summary_path": artifacts["DEV_SUMMARY.json"][0],
                "dev_summary_sha256": artifacts["DEV_SUMMARY.json"][1]}
            candidate_path = epoch / "CANDIDATE.json"
            candidate_path.write_bytes(stage.canonical(candidate))
            ledger = run / "CHECKPOINTS.jsonl"
            ledger.write_bytes(stage.canonical({"epoch": 1,
                "optimizer_updates": 390, "candidate_path": str(candidate_path),
                "candidate_sha256": qualify.sha256(candidate_path)}))
            with patch.object(stage.qualify, "within_local",
                              side_effect=lambda path, **_: Path(path)):
                self.assertEqual(len(stage.checkpoint_records(
                    run, "d" * 64, audit)), 1)
                candidate["optimizer_updates"] = 389
                candidate_path.write_bytes(stage.canonical(candidate))
                ledger.write_bytes(stage.canonical({"epoch": 1,
                    "optimizer_updates": 390,
                    "candidate_path": str(candidate_path),
                    "candidate_sha256": qualify.sha256(candidate_path)}))
                with self.assertRaisesRegex(qualify.GateError,
                                            "optimizer step differs"):
                    stage.checkpoint_records(run, "d" * 64, audit)

    def test_controller_requires_exact_protocol_and_owner_role(self):
        argv = ["train-epoch", "--protocol-sha256", stage.PROTOCOL_SHA256,
                "--output-dir", "/tmp/staged"]
        with patch.object(stage, "load_protocol",
                          return_value=({}, stage.PROTOCOL_SHA256)):
            command = controller.command_for("train-epoch", argv)
        self.assertEqual(command[-len(argv):], argv)
        with self.assertRaisesRegex(qualify.GateError, "exact staged"):
            controller.command_for("train-epoch", ["pilot", *argv[1:]])

    def test_resume_requires_three_hash_bound_monitor_audits(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            protocol = root / "eval.yaml"
            protocol.write_text("frozen monitor", encoding="utf-8")
            cohort = root / "epoch01"
            cohort.mkdir()
            files = {}
            for seed in (2026121901, 2026121902, 2026121903):
                path = cohort / f"{seed}.json"
                path.write_text(f"audit {seed}", encoding="utf-8")
                files[str(seed)] = path
            summary = cohort / "SUMMARY.json"
            value = {"schema":
                "research5.qwen4-game-ops-compact-v2-epoch-game-summary.v1",
                "profile_id": "game_ops_compact_v2_epoch_game",
                "profile_sha256": qualify.sha256(protocol),
                "phase": "monitor", "arm": "qwen4_r5_epoch01",
                "seeds": [2026121901, 2026121902, 2026121903],
                "planned_cases": 3, "attempted_cases": 3,
                "candidate_sha256": "a" * 64,
                "run_manifest_sha256": "b" * 64,
                "audited_complete": 2, "incomplete_unknown": 1,
                "survived_48h": 1,
                "case_audit_path_by_seed":
                    {seed: str(path) for seed, path in files.items()},
                "case_audit_sha256":
                    {seed: qualify.sha256(path) for seed, path in files.items()}}
            summary.write_bytes(stage.canonical(value))
            with patch.object(stage, "MONITOR_ROOT", root), \
                 patch.object(stage, "tracked", return_value=protocol), \
                 patch.object(stage.qualify, "within_local",
                              side_effect=lambda path, **_: Path(path)):
                proof = stage.verify_monitor_summary(summary, epoch=1,
                    candidate_sha="a" * 64, run_manifest_sha="b" * 64)
                self.assertEqual(len(proof["case_audit_sha256"]), 3)
                files["2026121902"].write_text("tampered", encoding="utf-8")
                with self.assertRaisesRegex(qualify.GateError,
                                            "audit changed"):
                    stage.verify_monitor_summary(summary, epoch=1,
                        candidate_sha="a" * 64, run_manifest_sha="b" * 64)

    def test_shared_owner_claim_is_atomic_and_stale_lock_is_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            lock = Path(folder) / "MODEL_OWNER.lock"
            with patch.object(stage, "MODEL_LOCK", lock), \
                 patch.object(stage.qualify, "within_local",
                              side_effect=lambda path, **_: Path(path)), \
                 patch.object(stage.sys, "platform", "darwin"), \
                 patch.object(stage.os, "getuid", create=True, return_value=501):
                with stage.model_owner("compact_v2_train_epoch", "a" * 64):
                    self.assertTrue(lock.is_file())
                    with self.assertRaisesRegex(qualify.GateError,
                                                "owner exists"):
                        with stage.model_owner("compact_v2_verify_epoch",
                                               "a" * 64):
                            pass
                self.assertFalse(lock.exists())
                lock.write_text("stale", encoding="utf-8")
                with self.assertRaisesRegex(qualify.GateError, "owner exists"):
                    with stage.model_owner("compact_v2_pilot", "a" * 64):
                        pass
                self.assertEqual(lock.read_text(encoding="utf-8"), "stale")


if __name__ == "__main__":
    unittest.main()
