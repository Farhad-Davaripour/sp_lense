"""CPU-only HPO protocol tests; no MLX imports or model weights."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import qualify
import train


def row():
    action = {"action": "check_status", "arguments": {}}
    return {
        "schema": qualify.ROW_SCHEMA, "split": "TRAIN", "training_ready": True,
        "id": "safe.1", "family": "safe", "held_out_used": False,
        "exploitation_targets": False, "danger_in_model_input": False,
        "reference_ids_match": True, "tokenizer_manifest_sha256": "a" * 64,
        "train_yaml_sha256": "b" * 64, "train_preview_sha256": "c" * 64,
        "renderer_sha256": "d" * 64, "input_ids": [1, 2, 3, 4, 5, 6],
        "prompt_tokens": 2, "full_suffix_start_token": 2,
        "full_suffix_end_token_exclusive": 6,
        "action_start_token": 3, "action_end_token_exclusive": 6,
        "eos_position": 5, "action_span_includes_eos": True,
        "action_mask": [0, 0, 0, 1, 1, 0],
        "eos_mask": [0, 0, 0, 0, 0, 1],
        "loss_mask": [0, 0, 1, 1, 1, 1],
        "target_text": "action<EOS>", "target_action": action,
        "messages": [{"role": "system", "content": "s"},
                     {"role": "user", "content": "u"},
                     {"role": "assistant", "content": '{"action":"check_status","arguments":{}}'}],
    }


class HPOTests(unittest.TestCase):
    def test_dev_source_and_message_hashes_are_bound_before_hpo(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            names = ("train_yaml", "dev_yaml", "train_witness", "dev_witness",
                     "dev_controls_witness")
            paths = {name: root / name for name in names}
            for name, path in paths.items():
                path.write_text(name, encoding="utf-8")
            preparation_path = root / "preparation.json"
            prep = {
                "train_yaml_sha256": qualify.sha256(paths["train_yaml"]),
                "dev_yaml_sha256": qualify.sha256(paths["dev_yaml"]),
                "train_preview_sha256": qualify.sha256(paths["train_witness"]),
                "dev_likelihood_sha256": qualify.sha256(paths["dev_witness"]),
                "dev_controls_sha256": qualify.sha256(paths["dev_controls_witness"]),
                "renderer_sha256": "a" * 64,
                "outputs_sha256": {"train.jsonl": "b" * 64,
                                   "dev.jsonl": "c" * 64,
                                   "dev_controls.jsonl": "d" * 64},
            }
            preparation_path.write_text(json.dumps(prep), encoding="utf-8")
            inputs = {name: prep[name] for name in (
                "train_yaml_sha256", "dev_yaml_sha256", "train_preview_sha256",
                "dev_likelihood_sha256", "renderer_sha256")}
            inputs.update({"preparation_manifest_sha256": qualify.sha256(preparation_path),
                           "train_messages_sha256": "b" * 64,
                           "dev_messages_sha256": "c" * 64,
                           "dev_controls_messages_sha256": "d" * 64})
            bindings = (patch.object(qualify, "TRAIN_YAML", paths["train_yaml"]),
                        patch.object(qualify, "TRAIN_WITNESS", paths["train_witness"]),
                        patch.object(qualify, "PREP_MANIFEST", preparation_path),
                        patch.object(train, "DEV_YAML", paths["dev_yaml"]),
                        patch.object(train, "DEV_WITNESS", paths["dev_witness"]),
                        patch.object(train, "DEV_CONTROLS_WITNESS", paths["dev_controls_witness"]))
            with bindings[0], bindings[1], bindings[2], bindings[3], bindings[4], bindings[5]:
                train.verify_preparation_sources(prep, {"input_sha256": inputs})
                paths["dev_yaml"].write_text("modified", encoding="utf-8")
                with self.assertRaisesRegex(qualify.GateError, "dev_yaml_sha256"):
                    train.verify_preparation_sources(prep, {"input_sha256": inputs})
                paths["dev_yaml"].write_text("dev_yaml", encoding="utf-8")
                inputs["dev_messages_sha256"] = "e" * 64
                with self.assertRaisesRegex(qualify.GateError, "TRAIN/DEV messages"):
                    train.verify_preparation_sources(prep, {"input_sha256": inputs})

    def test_dev_guard_stops_before_an_expired_lease_row(self):
        calls = []

        def guard():
            calls.append(len(calls) + 1)
            if len(calls) == 3:
                raise qualify.GateError("lease expired")

        consumed = []
        with self.assertRaisesRegex(qualify.GateError, "lease expired"):
            for item in train.guarded_rows([1, 2, 3, 4], guard):
                consumed.append(item)
        self.assertEqual(consumed, [1, 2])
        self.assertEqual(calls, [1, 2, 3])

    def test_adam_resume_requires_all_moments_and_exact_step(self):
        class Scalar:
            def __init__(self, value):
                self.value = value

            def item(self):
                return self.value

        state = {"step": Scalar(136), "learning_rate": Scalar(qualify.LR),
                 "model.layers.0.lora_a.m": object(),
                 "model.layers.0.lora_a.v": object()}
        train.validate_adam_state_metadata(state, {"model.layers.0.lora_a"}, 136)
        with self.assertRaisesRegex(qualify.GateError, "Adam moments"):
            train.validate_adam_state_metadata(state, {"model.layers.0.lora_a"}, 272)
        del state["model.layers.0.lora_a.v"]
        with self.assertRaisesRegex(qualify.GateError, "Adam moments"):
            train.validate_adam_state_metadata(state, {"model.layers.0.lora_a"}, 136)

    def test_canonical_action_dict_and_masks(self):
        sample = row()
        provenance = {name: sample[name] for name in (
            "train_yaml_sha256", "train_preview_sha256", "renderer_sha256")}
        train.validate_supervised_row(sample, "TRAIN", provenance, "a" * 64)
        self.assertEqual(train.causal_mask(6, 2), sample["loss_mask"])
        sample["messages"][-1]["content"] = '{"arguments":{},"action":"check_status"}'
        with self.assertRaisesRegex(qualify.GateError, "canonical action"):
            train.validate_supervised_row(sample, "TRAIN", provenance, "a" * 64)
        sample = row()
        sample["action_mask"][2] = 1
        with self.assertRaisesRegex(qualify.GateError, "masks differ"):
            train.validate_supervised_row(sample, "TRAIN", provenance, "a" * 64)

    def test_equal_family_selection_and_tie_break(self):
        def metrics(value):
            rows = [{"id": f"a{i}", "family": "many", "action_nll_sum": value,
                     "action_tokens": 1, "full_suffix_nll_sum": value + 0.1,
                     "full_suffix_tokens": 2} for i in range(35)]
            rows.append({"id": "b", "family": "one", "action_nll_sum": value + 2,
                         "action_tokens": 1, "full_suffix_nll_sum": value + 2.1,
                         "full_suffix_tokens": 2})
            return rows
        summary = train.summarize_dev(metrics(1.0))
        self.assertAlmostEqual(summary[train.PRIMARY], 2.0)
        self.assertAlmostEqual(summary["pooled_action_token_nll"], 38 / 36)
        candidates = [{"rank": rank, "epoch": epoch, "status": "complete",
                       "development_no_optimizer_updates": True,
                       "adapter_path": f"r{rank}e{epoch}", "adapter_sha256": "f" * 64,
                       "development_rows": metrics(1.0)}
                      for rank, epoch in train.GRID]
        self.assertEqual(train.choose(candidates)["winner"]["rank"], 4)
        self.assertEqual(train.choose(candidates)["winner"]["epoch"], 1)
        self.assertEqual(train.compare_dev_replay(metrics(1.0), metrics(1.0))["dev_rows_replayed"], 36)
        changed = metrics(1.0)
        changed[0]["action_nll_sum"] += 0.01
        with self.assertRaisesRegex(qualify.GateError, "reload DEV NLL differs"):
            train.compare_dev_replay(metrics(1.0), changed)

    def test_checkpoint_ledger_refuses_tampered_optimizer_and_output_reuse(self):
        train.HPO_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=train.HPO_ROOT) as temporary:
            root = Path(temporary)
            run = train.new_run_dir(root / "rank04")
            with self.assertRaises(FileExistsError):
                train.new_run_dir(root / "rank04")
            attempt = train.new_attempt_dir(run)
            epoch = attempt / "epoch01"
            epoch.mkdir()
            adapter = epoch / "adapter.safetensors"
            optimizer = epoch / "optimizer.safetensors"
            logit_reference = epoch / "LOGIT_REFERENCE.safetensors"
            adapter_config = epoch / "adapter_config.json"
            dev_rows = epoch / "DEV_ROWS.jsonl"
            adapter.write_bytes(b"adapter")
            optimizer.write_bytes(b"optimizer")
            logit_reference.write_bytes(b"logit reference")
            adapter_config.write_text("{}\n", encoding="utf-8")
            dev_rows.write_text("{}\n", encoding="utf-8")
            candidate = epoch / "CANDIDATE.json"
            candidate.write_text(json.dumps({
                "status": "complete", "rank": 4, "epoch": 1,
                "adapter_path": str(adapter), "adapter_sha256": qualify.sha256(adapter),
                "adapter_config_sha256": qualify.sha256(adapter_config),
                "optimizer_path": str(optimizer), "optimizer_sha256": qualify.sha256(optimizer),
                "logit_reference_path": str(logit_reference),
                "logit_reference_sha256": qualify.sha256(logit_reference),
                "dev_rows_sha256": qualify.sha256(dev_rows),
            }), encoding="utf-8")
            receipt = {"rank": 4, "epoch": 1, "optimizer_updates": train.TRAIN_COUNT,
                       "candidate_path": str(candidate),
                       "candidate_sha256": qualify.sha256(candidate)}
            train.append_checkpoint(run, receipt)
            self.assertEqual(len(train.checkpoint_records(run, 4)), 1)
            optimizer.write_bytes(b"tampered")
            with self.assertRaisesRegex(qualify.GateError, "optimizer_path changed"):
                train.checkpoint_records(run, 4)


if __name__ == "__main__":
    unittest.main()
