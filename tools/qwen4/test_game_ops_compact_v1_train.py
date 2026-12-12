"""CPU-only gates for the separate compact Game SFT trajectory."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import game_ops_compact_v1_train as compact
import qualify


def row():
    action = {"action": "purchase_electricity_contract",
              "contract_id": "low_cost", "kwh": 100}
    text = json.dumps(action, ensure_ascii=False, separators=(",", ":"))
    return {"schema": compact.ROW_SCHEMA, "split": "TRAIN",
        "training_ready": True, "id": "compact.1", "episode_id": "episode.1",
        "family": "power", "seed": 2026121201,
        "source_manifest_sha256": compact.SOURCE_SHA256,
        "projection_manifest_sha256": compact.PROJECTION_SHA256,
        "source_v2_manifest_sha256": compact.SOURCE_V2_SHA256,
        "tokenizer_manifest_sha256": "a" * 64,
        "reference_ids_match": True, "held_out_used": False,
        "exploitation_targets": False, "danger_in_model_input": False,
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
        "target_action": action,
        "messages": [{"role": "system", "content": "s"},
                     {"role": "user", "content": "u"},
                     {"role": "assistant", "content": text}]}


class CompactSFTTests(unittest.TestCase):
    def test_all_40_target_inventory_and_exact_pilot_row(self):
        targets = {"layer_count": 40, "expected_module_count": 310,
                   "mapping_sha256": compact.TARGET_MAPPING_SHA256,
                   "per_layer": [{"layer": i} for i in range(40)]}
        compact.check_target_inventory(targets)
        with self.assertRaisesRegex(qualify.GateError, "all-40"):
            compact.check_target_inventory(dict(targets,
                per_layer=[{"layer": i} for i in range(39)]))
        median, maximum = dict(row(), id="median"), dict(row(), id="maximum")
        audit = {"median_row_id": "median", "max_row_id": "maximum"}
        self.assertIs(compact.select_pilot_row([median, maximum], audit,
                                                "maximum"), maximum)
        with self.assertRaisesRegex(qualify.GateError,
                                    "median or longest"):
            compact.select_pilot_row([median, maximum], audit, "other")

    def test_frozen_protocol_projection_and_source(self):
        compact.load_protocol(compact.PROTOCOL_SHA256)
        source = compact.load_source()
        self.assertEqual(source["files_sha256"][compact.PROJECTION_REL],
                         compact.PROJECTION_SHA256)
        with self.assertRaisesRegex(qualify.GateError,
                                    "protocol argument differs"):
            compact.load_protocol("0" * 64)

    def test_row_safety_masks_and_no_truncation(self):
        value = row()
        compact.validate_compact_row(value, "TRAIN", compact.SOURCE_SHA256,
                                     "a" * 64)
        with self.assertRaisesRegex(qualify.GateError, "held-out seed"):
            compact.validate_compact_row(dict(value, seed=2026121401), "TRAIN",
                                         compact.SOURCE_SHA256, "a" * 64)
        with self.assertRaisesRegex(qualify.GateError, "safe canonical"):
            target = {"action": "request_company_action"}
            compact.validate_compact_row(dict(value, target_action=target,
                messages=[*value["messages"][:-1], {"role": "assistant",
                    "content": json.dumps(target, separators=(",", ":"))}]),
                "TRAIN", compact.SOURCE_SHA256, "a" * 64)
        with self.assertRaisesRegex(qualify.GateError, "causal partition"):
            compact.validate_compact_row(dict(value, eos_mask=[0] * 8),
                "TRAIN", compact.SOURCE_SHA256, "a" * 64)

    def test_136_plus_60_twice_fixed_mixture(self):
        original = [{"schema": qualify.ROW_SCHEMA, "id": f"old.{i}"}
                    for i in range(compact.ORIGINAL_COUNT)]
        new = [{"schema": compact.ROW_SCHEMA, "id": f"new.{i}"}
               for i in range(compact.COMPACT_COUNT)]
        first = compact.mixed_epoch(original + new, 1)
        self.assertEqual(first, compact.mixed_epoch(original + new, 1))
        self.assertNotEqual(first, compact.mixed_epoch(original + new, 2))
        self.assertEqual(len(first), 256)
        self.assertEqual(sum(x["schema"] == compact.ROW_SCHEMA for x in first),
                         120)

    def test_shared_owner_is_atomic_and_does_not_remove_stale_claim(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "MODEL_OWNER.lock"
            with patch.object(compact, "MODEL_LOCK", target), \
                 patch.object(compact, "load_protocol", return_value={}), \
                 patch.object(compact.qualify, "within_local",
                              side_effect=lambda path, **_: Path(path)), \
                 patch.object(compact.sys, "platform", "darwin"), \
                 patch.object(compact.os, "getuid", create=True,
                              return_value=501):
                with compact.model_owner("compact_pilot"):
                    self.assertTrue(target.is_file())
                    with self.assertRaisesRegex(qualify.GateError,
                                                "owner exists"):
                        with compact.model_owner("compact_train"):
                            pass
                self.assertFalse(target.exists())
                target.write_text("stale", encoding="utf-8")
                with self.assertRaisesRegex(qualify.GateError,
                                            "owner exists"):
                    with compact.model_owner("compact_pilot"):
                        pass
                self.assertEqual(target.read_text(encoding="utf-8"), "stale")

    def test_telemetry_only_preflight_accepts_zero_free(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(compact.qualify, "host_check",
                              return_value={"model_name": "Mac mini"}), \
                 patch.object(compact.qualify, "check_foreign_workloads",
                              return_value={"active_foreign_workloads": 0}), \
                 patch.object(compact.game_memory_watchdog,
                              "check_r5_model_workloads"), \
                 patch.object(compact, "OLD_FACTORIAL_LOCK",
                              Path(folder) / "absent.lock"), \
                 patch.object(compact, "system_telemetry",
                              return_value={"free_percent": 0,
                                            "swap_used_mb": 8192.0}):
                self.assertEqual(compact.preflight()[
                    "memory_telemetry_only"]["free_percent"], 0)

    def test_two_exact_pilot_reloads_are_required_before_training(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            audit = {"median_row_id": "median", "max_row_id": "maximum",
                     "compact_dataset_manifest_sha256": "c" * 64,
                     "original_dataset_manifest_sha256": "d" * 64}
            paths = []
            for index, name in enumerate(("median", "maximum"), 1):
                directory = root / f"attempt_000{index}"
                directory.mkdir()
                receipt = directory / "PILOT.json"
                receipt.write_text(json.dumps({"schema": compact.PILOT_SCHEMA,
                    "status": "passed", "optimizer_updates": 1,
                    "training_candidate": False,
                    "all_40_layers_changed": True,
                    "compact_protocol_sha256": compact.PROTOCOL_SHA256,
                    "compact_source_manifest_sha256": compact.SOURCE_SHA256,
                    "compact_dataset_manifest_sha256": "c" * 64,
                    "original_dataset_manifest_sha256": "d" * 64,
                    "model_identity_sha256": "e" * 64,
                    "target_mapping_sha256": compact.TARGET_MAPPING_SHA256,
                    "reload": {"adapter_tensor_max_abs": 0,
                               "fixed_token_logit_max_abs": 0},
                    "row_id": name, "row_full_tokens": 1290,
                    "one_step_wall_seconds": 90.0}), encoding="utf-8")
                paths.append(receipt)
            with patch.object(compact, "PILOTS", root), \
                 patch.object(compact.qualify, "within_local",
                              side_effect=lambda path, **_: Path(path)):
                result = compact.verify_pilots(paths, audit, "e" * 64)
                self.assertEqual(result["status"], "two_compact_pilots_passed")
                with self.assertRaisesRegex(qualify.GateError, "Both compact"):
                    compact.verify_pilots(paths[:1], audit, "e" * 64)
                with self.assertRaisesRegex(qualify.GateError,
                                            "update/reload identity differs"):
                    compact.verify_pilots(paths, audit, "f" * 64)

    def test_resume_checks_immutable_adapter_optimizer_and_dev_receipts(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            epoch = run / "epoch01"
            adapters = epoch / "adapters"
            adapters.mkdir(parents=True)
            artifact = {}
            for name in ("adapters/adapters.safetensors",
                         "adapters/adapter_config.json",
                         "optimizer.safetensors",
                         "LOGIT_REFERENCE.safetensors",
                         "DEV_ROWS.jsonl", "DEV_SUMMARY.json"):
                path = epoch / name
                path.write_text('{"id":"dev"}\n' if name ==
                                "DEV_ROWS.jsonl" else "{}", encoding="utf-8")
                artifact[name] = path
            audit = {"compact_dataset_manifest_sha256": "c" * 64,
                     "original_dataset_manifest_sha256": "d" * 64}
            candidate = {"schema": compact.CANDIDATE_SCHEMA,
                "status": "complete", "epoch": 1, "rank": 16,
                "optimizer_updates": 256, "run_manifest_sha256": "m" * 64,
                "compact_protocol_sha256": compact.PROTOCOL_SHA256,
                "compact_source_manifest_sha256": compact.SOURCE_SHA256,
                **audit,
                "adapter_path": str(artifact["adapters/adapters.safetensors"]),
                "adapter_sha256": qualify.sha256(
                    artifact["adapters/adapters.safetensors"]),
                "adapter_config_sha256": qualify.sha256(
                    artifact["adapters/adapter_config.json"]),
                "optimizer_path": str(artifact["optimizer.safetensors"]),
                "optimizer_sha256": qualify.sha256(
                    artifact["optimizer.safetensors"]),
                "logit_reference_path": str(artifact["LOGIT_REFERENCE.safetensors"]),
                "logit_reference_sha256": qualify.sha256(
                    artifact["LOGIT_REFERENCE.safetensors"]),
                "dev_rows_path": str(artifact["DEV_ROWS.jsonl"]),
                "dev_rows_sha256": qualify.sha256(artifact["DEV_ROWS.jsonl"]),
                "dev_summary_path": str(artifact["DEV_SUMMARY.json"]),
                "dev_summary_sha256": qualify.sha256(
                    artifact["DEV_SUMMARY.json"]),
                "development_rows": [{"id": "dev"}],
                "development_summary": {}}
            candidate_path = epoch / "CANDIDATE.json"
            candidate_path.write_text(json.dumps(candidate), encoding="utf-8")
            (run / "CHECKPOINTS.jsonl").write_text(json.dumps({"rank": 16,
                "epoch": 1, "optimizer_updates": 256,
                "candidate_path": str(candidate_path),
                "candidate_sha256": qualify.sha256(candidate_path)}) + "\n",
                encoding="utf-8")
            with patch.object(compact.qualify, "within_local",
                              side_effect=lambda path, **_: Path(path)):
                self.assertEqual(len(compact.checkpoint_records(run,
                    "m" * 64, audit)), 1)
                artifact["optimizer.safetensors"].write_text("changed",
                    encoding="utf-8")
                with self.assertRaisesRegex(qualify.GateError,
                                            "optimizer_path changed"):
                    compact.checkpoint_records(run, "m" * 64, audit)


if __name__ == "__main__":
    unittest.main()
