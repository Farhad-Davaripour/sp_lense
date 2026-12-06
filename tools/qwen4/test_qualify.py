"""CPU-only gate tests; never import MLX or model weights."""

import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import qualify


def config():
    return {
        "model_type": "qwen4_moe",
        "text_config": {
            "num_hidden_layers": 40, "num_experts": 256,
            "num_experts_per_tok": 8, "hidden_size": 2048,
            "moe_intermediate_size": 512,
            "layer_types": ["full_attention" if (i + 1) % 4 == 0 else
                            "linear_attention" for i in range(40)],
        },
        "quantization": {"default": {"bits": 4}, "sensitive": {"bits": 8}},
    }


class QualificationTests(unittest.TestCase):
    def test_architecture_and_mixed_quantization_gate(self):
        self.assertEqual(qualify.text_config(config())["num_hidden_layers"], 40)
        self.assertEqual(qualify.quantization_bits(config()), {4, 8})
        wrong = config()
        wrong["text_config"]["num_hidden_layers"] = 64
        with self.assertRaisesRegex(qualify.GateError, "num_hidden_layers"):
            qualify.text_config(wrong)
        wrong = config()
        wrong["text_config"]["layer_types"][3] = "linear_attention"
        with self.assertRaisesRegex(qualify.GateError, "layer order"):
            qualify.text_config(wrong)

    def test_presets_have_distinct_all_block_module_counts(self):
        kinds = config()["text_config"]["layer_types"]
        full = [qualify.targets_for_layer(kind, "expert_bank") for kind in kinds]
        shared = [qualify.targets_for_layer(kind, "shared_block") for kind in kinds]
        self.assertEqual(sum(map(len, full)), 430)
        self.assertEqual(sum(map(len, shared)), 310)
        self.assertTrue(all("mlp.switch_mlp.gate_proj" in row for row in full))
        self.assertTrue(all("mlp.switch_mlp.gate_proj" not in row for row in shared))

    def test_pinned_mlx_lm_layer_contract_requires_exactly_40(self):
        class Model:
            pass

        model = Model()
        with self.assertRaisesRegex(qualify.GateError, "model.layers"):
            qualify.language_layers(model)
        model.layers = [object() for _ in range(39)]
        with self.assertRaisesRegex(qualify.GateError, "exactly 40"):
            qualify.language_layers(model)
        model.layers.append(object())
        self.assertEqual(len(qualify.language_layers(model)), 40)

    def test_index_audit_recognizes_stacked_expert_banks(self):
        with tempfile.TemporaryDirectory(dir=qualify.LOCAL) as folder:
            root = Path(folder)
            names = [f"model.layers.{i}.mlp.switch_mlp.{projection}.{part}"
                     for i in range(40)
                     for projection in ("gate_proj", "up_proj", "down_proj")
                     for part in ("weight", "scales", "biases")]
            shard = "model-00001-of-00001.safetensors"
            header = {name: {"dtype": "U32", "shape": [1], "data_offsets": [0, 4]}
                      for name in names}
            raw = json.dumps(header).encode()
            (root / shard).write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * 4)
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {name: shard for name in names}}), encoding="utf-8")
            report = qualify.inspect_shards(root)
            self.assertEqual(report["layers"], list(range(40)))
            self.assertEqual(report["expert_layout"], "switch_mlp_three_projections")
            self.assertEqual(report["switch_mlp_tensor_count"], 360)

    def test_messages_only_cannot_reach_optimizer(self):
        with tempfile.TemporaryDirectory(dir=qualify.LOCAL) as folder:
            root = Path(folder)
            train = root / "TRAIN.yaml"
            witness = root / "TRAIN_PREVIEW.jsonl"
            tokenizer = root / "tokenizer-manifest.json"
            preparation = root / "preparation.json"
            manifest = root / "manifest.json"
            rows = root / "train.jsonl"
            train.write_text("source: frozen\n", encoding="utf-8")
            witness.write_text('{"id":"a"}\n', encoding="utf-8")
            tokenizer.write_text('{"schema":"pinned"}\n', encoding="utf-8")
            hashes = {"train_yaml_sha256": qualify.sha256(train),
                      "train_preview_sha256": qualify.sha256(witness),
                      "renderer_sha256": "a" * 64}
            preparation.write_text(json.dumps({"schema": "research5.qwen4-continuity-preparation.v1",
                                               **hashes}), encoding="utf-8")
            rows.write_text(json.dumps({"schema": "research5.qwen4-continuity-messages.v1",
                                        "id": "a", "split": "TRAIN", "training_ready": False,
                                        **hashes}) + "\n", encoding="utf-8")
            manifest.write_text(json.dumps({
                "schema": "research5.qwen4-tokenization-audit.v1",
                "training_ready": True, "tokenization_ready": True,
                "outputs_sha256": {"train.jsonl": qualify.sha256(rows)},
                "tokenizer_manifest_sha256": qualify.sha256(tokenizer), **hashes,
            }), encoding="utf-8")
            with (patch.object(qualify, "TRAIN_YAML", train),
                  patch.object(qualify, "TRAIN_WITNESS", witness),
                  patch.object(qualify, "PREP_MANIFEST", preparation)):
                with self.assertRaisesRegex(qualify.GateError, "Message-only"):
                    qualify.read_row(rows, "a", tokenizer)

    def test_full_template_ids_reject_same_text_with_different_tokens(self):
        class Tokenizer:
            def apply_chat_template(self, messages, **options):
                return [1, 2] if options["add_generation_prompt"] else [1, 2, 760, 99, 198]

            def decode(self, ids, **_):
                if ids == [198]:
                    return "\n"
                if ids in ([760, 99], [51, 377, 99]):
                    return "The<EOS>"
                raise AssertionError(ids)

        row = {
            "messages": [{"role": "system"}, {"role": "user"}, {"role": "assistant"}],
            "render_options": {"add_generation_prompt": True, "tokenize": True},
            "input_ids": [1, 2, 760, 99], "prompt_tokens": 2,
            "target_text": "The<EOS>", "template_newline_removed_after_eos": True,
        }
        qualify.validate_runtime_tokenizer(Tokenizer(), row)
        row["input_ids"] = [1, 2, 51, 377, 99]
        with self.assertRaisesRegex(qualify.GateError, "Full Qwen4 template IDs differ"):
            qualify.validate_runtime_tokenizer(Tokenizer(), row)

    def test_routed_bank_coverage_requires_both_banks_in_every_block(self):
        names = [(f"model.layers.{layer}.mlp.switch_mlp.{projection}.lora_b", True)
                 for layer in range(40)
                 for projection in ("gate_proj", "up_proj", "down_proj")]
        self.assertEqual(len(qualify.routed_coverage(names)["layers_with_all_three_banks"]), 40)
        names[-1] = (names[-1][0], False)
        report = qualify.routed_coverage(names)
        self.assertEqual(len(report["layers_with_all_three_banks"]), 39)
        self.assertEqual(report["per_layer_banks"]["39"], ["gate_proj", "up_proj"])

    def test_memory_floor_is_labeled_and_conservative(self):
        report = qualify.estimate_memory({"adapter_weight_bytes": 2 * 1024**3,
                                          "gradient_bytes_floor": 2 * 1024**3,
                                          "adam_state_bytes_floor": 4 * 1024**3},
                                         64 * 1024**3, 34 * 1024**3)
        self.assertEqual(report["lower_bound_bytes"], 42 * 1024**3)
        self.assertTrue(report["passes_conservative_floor"])
        report = qualify.estimate_memory({"adapter_weight_bytes": 4 * 1024**3,
                                          "gradient_bytes_floor": 4 * 1024**3,
                                          "adam_state_bytes_floor": 8 * 1024**3},
                                         64 * 1024**3, 40 * 1024**3)
        self.assertFalse(report["passes_conservative_floor"])


if __name__ == "__main__":
    unittest.main()
