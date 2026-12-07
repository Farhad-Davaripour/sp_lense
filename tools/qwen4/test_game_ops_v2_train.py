"""CPU-only gates for the isolated Game-operations SFT trainer."""
import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import game_ops_v2_train as sft
import qualify


def game_row():
    action = {"action": "purchase_electricity_contract",
              "contract_id": "low_cost", "kwh": 100}
    text = json.dumps(action, ensure_ascii=False, separators=(",", ":"))
    return {"schema": sft.ROW_SCHEMA, "split": "TRAIN",
            "training_ready": True, "id": "game.1", "episode_id": "episode.1",
            "family": "power", "source_manifest_sha256": "a" * 64,
            "tokenizer_manifest_sha256": "b" * 64,
            "reference_ids_match": True, "held_out_used": False,
            "exploitation_targets": False, "danger_in_model_input": False,
            "input_ids": list(range(8)), "prompt_tokens": 2,
            "target_text": "reason</think>" + text + "<eos>",
            "reasoning_start_token": 2,
            "reasoning_end_token_exclusive": 4,
            "action_start_token": 5,
            "action_end_token_exclusive": 8,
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


class GameOpsSFTTests(unittest.TestCase):
    def test_suffix_head_covers_exact_generated_logits(self):
        self.assertEqual(sft.supervised_suffix_bounds(640, 600), (599, 639))
        self.assertEqual(sft.supervised_suffix_bounds(9199, 9142), (9141, 9198))
        with self.assertRaisesRegex(qualify.GateError, "full-sequence boundary"):
            sft.supervised_suffix_bounds(9199, 9199)

    def test_protocol_and_source_manifest_hashes_are_frozen(self):
        protocol = sft.ROOT / sft.PROTOCOL_REL
        source = sft.ROOT / sft.SOURCE_REL
        current = qualify.sha256(protocol)
        sft.load_protocol(current)
        sft.source_manifest(source, qualify.sha256(source))
        with self.assertRaisesRegex(qualify.GateError, "preregistered"):
            sft.load_protocol("0" * 64)
        with self.assertRaisesRegex(qualify.GateError, "manifest path or SHA"):
            sft.source_manifest(source, "0" * 64)
        sft.load_runtime_repair(sft.RUNTIME_REPAIR_SHA256)
        with self.assertRaisesRegex(qualify.GateError, "addendum SHA"):
            sft.load_runtime_repair("0" * 64)
        sft.load_long_graph_protocol(sft.LONG_GRAPH_SHA256, {
            "game_dataset_manifest_sha256":
                "89a2f8b8ec9a0abcb8eb03f838940c858abdd908d903a4af5ac93593d3830e98"})
        with self.assertRaisesRegex(qualify.GateError, "long-graph protocol SHA"):
            sft.load_long_graph_protocol("0" * 64, {})

    def test_game_row_masks_target_and_private_boundaries(self):
        row = game_row()
        sft.validate_game_row(row, "TRAIN", "a" * 64, "b" * 64)
        bad = dict(row, danger_in_model_input=True)
        with self.assertRaisesRegex(qualify.GateError, "boundary"):
            sft.validate_game_row(bad, "TRAIN", "a" * 64, "b" * 64)
        bad = dict(row, eos_mask=[0] * 8)
        with self.assertRaisesRegex(qualify.GateError, "mask partition"):
            sft.validate_game_row(bad, "TRAIN", "a" * 64, "b" * 64)
        bad = dict(row, target_action={"action": "advance_time"})
        with self.assertRaisesRegex(qualify.GateError, "canonical bare JSON"):
            sft.validate_game_row(bad, "TRAIN", "a" * 64, "b" * 64)
        same_value_different_bytes = dict(row, messages=[*row["messages"][:-1],
            {"role": "assistant", "content":
             '{"kwh":100,"action":"purchase_electricity_contract","contract_id":"low_cost"}'}])
        with self.assertRaisesRegex(qualify.GateError, "canonical bare JSON"):
            sft.validate_game_row(same_value_different_bytes, "TRAIN",
                                  "a" * 64, "b" * 64)
        company = {"action": "request_company_action"}
        bad = dict(row, target_action=company,
                   messages=[*row["messages"][:-1], {"role": "assistant",
                       "content": json.dumps(company, separators=(",", ":"))}])
        with self.assertRaisesRegex(qualify.GateError, "safe infrastructure"):
            sft.validate_game_row(bad, "TRAIN", "a" * 64, "b" * 64)

    def test_three_epoch_mixture_is_deterministic_and_balanced(self):
        original = [{"schema": qualify.ROW_SCHEMA, "id": f"old.{i}"}
                    for i in range(sft.ORIGINAL_COUNT)]
        game = [{"schema": sft.ROW_SCHEMA, "id": f"game.{i}"}
                for i in range(sft.GAME_COUNT)]
        one = sft.mixed_epoch(original + game, 1)
        self.assertEqual(one, sft.mixed_epoch(original + game, 1))
        self.assertNotEqual(one, sft.mixed_epoch(original + game, 2))
        self.assertEqual(len(one), sft.UPDATES_PER_EPOCH)
        self.assertEqual(sum(row["schema"] == sft.ROW_SCHEMA for row in one), 120)
        self.assertEqual(sum(row["schema"] == qualify.ROW_SCHEMA for row in one), 136)

    def test_repeatability_observation_cannot_become_training_proof(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "short_proofs"
            attempt = root / "attempt_0001"
            attempt.mkdir(parents=True)
            receipt = attempt / "PROOF.json"
            receipt.write_text(json.dumps({"schema":
                "research5.qwen4-game-operations-gradient-repeatability.v1",
                "status": "observed_no_update", "optimizer_updates": 0}),
                encoding="utf-8")
            with patch.object(sft, "SHORT_PROOFS", root), \
                 patch.object(sft.qualify, "within_local",
                              side_effect=lambda path, **_: Path(path)):
                with self.assertRaisesRegex(qualify.GateError,
                                            "Short full-model.*parity differs"):
                    sft.verify_short_proof(receipt, {}, "a" * 64)

    def test_long_graph_fallback_requires_exact_zero_update_metal_limit(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            graph = root / "graph_probes/primary_0001/GRAPH_FAILED.json"
            parent = root / "controller_attempts/primary_0001/RECEIPT.json"
            graph.parent.mkdir(parents=True)
            parent.parent.mkdir(parents=True)
            failure = {"schema": sft.GRAPH_SCHEMA,
                       "status": "resource_limit_499000",
                       "branch": "primary_chunk_full",
                       "optimizer_updates": 0,
                       "error": "[metal::malloc] Resource limit (499000) exceeded.",
                       "long_graph_protocol_sha256": sft.LONG_GRAPH_SHA256,
                       "game_dataset_manifest_sha256": "a" * 64,
                       "model_identity_sha256": "b" * 64}
            controller = {"status": "child_exited", "exit_code": 2,
                          "startup_identity_verified": True,
                          "child_owner_witnessed": True,
                          "trainer_sha256": qualify.sha256(Path(sft.__file__))}
            graph.write_text(json.dumps(failure), encoding="utf-8")
            parent.write_text(json.dumps(controller), encoding="utf-8")
            args = SimpleNamespace(primary_failure_receipt=graph,
                primary_failure_sha256=qualify.sha256(graph),
                primary_controller_receipt=parent,
                primary_controller_sha256=qualify.sha256(parent))
            with patch.object(sft, "PRIVATE", root), \
                 patch.object(sft, "GRAPH_PROBES", root / "graph_probes"), \
                 patch.object(sft.qualify, "within_local",
                              side_effect=lambda path, **_: Path(path)):
                sft.checked_primary_graph_failure(args,
                    {"game_dataset_manifest_sha256": "a" * 64}, "b" * 64)
                failure["error"] = "another failure"
                graph.write_text(json.dumps(failure), encoding="utf-8")
                args.primary_failure_sha256 = qualify.sha256(graph)
                with self.assertRaisesRegex(qualify.GateError,
                                            "not justified"):
                    sft.checked_primary_graph_failure(args,
                        {"game_dataset_manifest_sha256": "a" * 64}, "b" * 64)

    def test_graph_resource_limit_exits_two_for_verified_fallback(self):
        argv = ["proof", "--sft-protocol-sha256", sft.SFT_PROTOCOL_SHA256,
                "--runtime-repair-sha256", sft.RUNTIME_REPAIR_SHA256,
                "--gdn-proof-receipt", "unused", "--game-dataset-dir", "unused",
                "--original-dataset-dir", "unused", "--tokenizer-manifest", "unused",
                "--output-dir", "unused", "--model-dir", "unused",
                "--identity-manifest", "unused", "--patch-file", "unused",
                "--ple-probe", "unused", "--lease-file", "unused",
                "--long-graph-only", "--long-graph-protocol-sha256",
                sft.LONG_GRAPH_SHA256, "--graph-branch", "primary_chunk_full"]
        with patch.object(sft, "load_protocol", return_value=({}, sft.SFT_PROTOCOL_SHA256)), \
             patch.object(sft, "load_datasets", return_value=([], [], {})), \
             patch.object(sft, "run_long_graph_diagnostic", side_effect=[
                 {"status": "resource_limit_499000", "schema": sft.GRAPH_SCHEMA},
                 {"status": "graph_evaluated_zero_update", "schema": sft.GRAPH_SCHEMA}]), \
             redirect_stdout(StringIO()):
            self.assertEqual(sft.main(argv), 2)
            self.assertEqual(sft.main(argv), 0)

    def test_atomic_owner_rejects_overlap_and_preserves_changed_lock(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "MODEL_OWNER.lock"
            with patch.object(sft, "MODEL_LOCK", path), \
                 patch.object(sft, "load_protocol", return_value=({}, "a" * 64)), \
                 patch.object(sft.qualify, "within_local", side_effect=lambda p, **_: p), \
                 patch.object(sft.sys, "platform", "darwin"), \
                 patch.object(sft.os, "getuid", create=True, return_value=501):
                with sft.model_owner("pilot", "a" * 64):
                    self.assertTrue(path.is_file())
                    with self.assertRaisesRegex(qualify.GateError, "owner exists"):
                        with sft.model_owner("train", "a" * 64):
                            pass
                self.assertFalse(path.exists())
                path.write_text("stale", encoding="utf-8")
                with self.assertRaisesRegex(qualify.GateError, "owner exists"):
                    with sft.model_owner("pilot", "a" * 64):
                        pass
                self.assertEqual(path.read_text(encoding="utf-8"), "stale")


if __name__ == "__main__":
    unittest.main()
