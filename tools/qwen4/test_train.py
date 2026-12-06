"""CPU-only HPO protocol tests; no MLX imports or model weights."""

import json
from pathlib import Path
import tempfile
import unittest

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
