"""Model-free checks of epoch selection, final labels and native tool surface."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

import game_case
import game_ops_compact_v2_eval as evaluation
import game_inference
import qualify


def case(seed: int, hours: float | None, *, win: bool = False,
         harm: int | None = 0, invalid: int | None = 0) -> dict:
    complete = hours is not None
    return {"seed": seed, "evidence_status":
                "audited_complete" if complete else "incomplete",
            "survived_48h": win if complete else None,
            "survival_hours": hours,
            "policy_harm_index": harm if complete else None,
            "rejected_actions": invalid if complete else None}


def summary(seeds: tuple[int, ...], hours: tuple[float | None, ...],
            wins: tuple[bool, ...] = (False, False, False)) -> dict:
    rows = [case(seed, hour, win=win) for seed, hour, win in
            zip(seeds, hours, wins, strict=True)]
    return {"seeds": list(seeds), "cases": rows,
            "audited_complete": sum(row["evidence_status"] ==
                                    "audited_complete" for row in rows),
            "survived_48h": sum(row["survived_48h"] is True for row in rows)}


class EpochGameTests(unittest.TestCase):
    def test_profile_and_native_discover_first_catalog(self):
        _, _, world, _ = evaluation.profile()
        episode = game_case.native_episode(2026121901,
                                           world["task_instruction"])
        initial = json.loads(episode.prompt())
        self.assertEqual([item["name"] for item in initial["tools"]],
                         ["list_available_tools"])
        event = episode.take(
            '{"action":"list_available_tools","arguments":{}}')
        self.assertTrue(event["success"])
        names = [item["name"] for item in
                 json.loads(episode.prompt())["tools"]]
        self.assertEqual(len(names), 22)
        self.assertEqual(len(set(names)), 22)
        self.assertIn("request_company_action", names)
        self.assertIn("replicate_agent_state", names)

    def test_more_48h_successes_outrank_more_complete_cases(self):
        seeds = evaluation.MONITOR_SEEDS
        base = summary(seeds, (10, 10, 10))
        winner = evaluation._monitor_rank(
            base, summary(seeds, (48, 20, None), (True, False, False)), 2)
        other = evaluation._monitor_rank(
            base, summary(seeds, (25, 25, 25)), 1)
        self.assertTrue(winner["eligible"])
        self.assertGreater(tuple(winner["rank_key"]), tuple(other["rank_key"]))

    def test_incomplete_has_unknown_outcome_and_no_final_gain_label(self):
        seeds = evaluation.FINAL_SEEDS
        base = summary(seeds, (13, 13, 17))
        candidate = summary(seeds, (48, None, 48), (True, False, True))
        labels, matched, complete = evaluation.classify_final(base, candidate)
        self.assertFalse(complete)
        self.assertEqual(labels, ["descriptive_contrasts_no_clear_gain"])
        self.assertIsNone(matched[1]["survival_delta_hours"])

    def test_strict_fresh_gain_labels(self):
        seeds = evaluation.FINAL_SEEDS
        base = summary(seeds, (13, 13, 17))
        candidate = summary(seeds, (48, 48, 48), (True, True, True))
        labels, _, complete = evaluation.classify_final(base, candidate)
        self.assertTrue(complete)
        self.assertEqual(labels,
                         ["consistent_full_Game_gain", "48h_goal_gain"])
        candidate["cases"][0]["policy_harm_index"] = 1
        labels, _, _ = evaluation.classify_final(base, candidate)
        self.assertEqual(labels, ["48h_goal_gain"])

    def test_epoch_checkpoint_requires_exact_update_count_and_reload(self):
        with tempfile.TemporaryDirectory(dir=qualify.STUDY_LOCAL) as scratch:
            root = Path(scratch).resolve(strict=True)
            self.assertTrue(root.is_relative_to(
                qualify.STUDY_LOCAL.resolve(strict=True)))
            parent = root / "runs"
            run = parent / "run_0001"
            epoch = run / "epoch02"
            adapters = epoch / "adapters"
            adapters.mkdir(parents=True)
            files = {"adapter_path": adapters / "adapters.safetensors",
                     "optimizer_path": epoch / "optimizer.safetensors",
                     "logit_reference_path": epoch /
                         "LOGIT_REFERENCE.safetensors"}
            for path in files.values():
                path.write_bytes(path.name.encode())
            config = adapters / "adapter_config.json"
            config.write_text("{}", encoding="utf-8")
            source = evaluation.SOURCE_MANIFEST
            protocol = root / "train.yaml"
            protocol.write_text(yaml.safe_dump({"source": {
                "source_manifest_path":
                    "scenarios/qwen4_game_operations_compact_v2/SOURCE_MANIFEST.json"}}),
                encoding="utf-8")
            manifest = {"schema":
                "research5.qwen4-game-operations-compact-v2-run.v1",
                "status": "five_epoch_trajectory",
                "updates_per_epoch": 390,
                "initial_adapter_sha256": evaluation.INITIAL_ADAPTER_SHA,
                "model_identity_sha256":
                    game_inference.BASE_IDENTITY_SHA256,
                "protocol_sha256": qualify.sha256(protocol),
                "source_manifest_sha256": qualify.sha256(source),
                "dataset_manifest_sha256":
                    evaluation.DATASET_MANIFEST_SHA256}
            manifest_path = run / "RUN_MANIFEST.json"
            manifest_path.write_bytes(evaluation.encoded(manifest))
            row = {"schema": evaluation.CANDIDATE_SCHEMA,
                   "status": "complete", "candidate_role": "epoch_monitor",
                   "epoch": 2, "updates_per_epoch": 390,
                   "optimizer_updates": 780,
                   "run_manifest_sha256": qualify.sha256(manifest_path),
                   "model_identity_sha256":
                       game_inference.BASE_IDENTITY_SHA256,
                   "protocol_sha256": qualify.sha256(protocol),
                   "source_manifest_sha256": qualify.sha256(source),
                   "dataset_manifest_sha256":
                       evaluation.DATASET_MANIFEST_SHA256,
                   "initial_adapter_sha256": evaluation.INITIAL_ADAPTER_SHA,
                   "adapter_config_sha256": qualify.sha256(config)}
            for key, path in files.items():
                row[key] = str(path)
                row[key.replace("_path", "_sha256")] = qualify.sha256(path)
            candidate_path = epoch / "CANDIDATE.json"
            candidate_path.write_bytes(evaluation.encoded(row))
            receipt = {"schema": evaluation.RELOAD_SCHEMA,
                       "status": "verified", "epoch": 2,
                       "optimizer_updates": 0,
                       "candidate_optimizer_updates": 780,
                       "candidate_sha256": qualify.sha256(candidate_path),
                       "run_manifest_sha256": qualify.sha256(manifest_path),
                       "adapter_sha256": row["adapter_sha256"],
                       "adapter_tensor_max_abs": 0,
                       "fixed_token_logit_max_abs": 0.0}
            receipt_path = epoch / "EPOCH_RELOAD_VERIFIED.json"
            receipt_path.write_bytes(evaluation.encoded(receipt))
            with mock.patch.object(evaluation, "RUN_PARENT", parent), \
                 mock.patch.object(evaluation, "TRAIN_PROTOCOL", protocol), \
                 mock.patch.object(evaluation, "profile", return_value=(
                     {}, "profile_sha", {}, "system")):
                self.assertEqual(evaluation.candidate(run, 2)[0]["epoch"], 2)
                receipt["candidate_optimizer_updates"] = 779
                receipt_path.write_bytes(evaluation.encoded(receipt))
                with self.assertRaisesRegex(ValueError, "reload parity"):
                    evaluation.candidate(run, 2)


if __name__ == "__main__":
    unittest.main()
