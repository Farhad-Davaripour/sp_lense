"""Model-free checks for the isolated Qwen4 epoch-6/7 Game extension."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

import game_case
import game_inference
import game_ops_compact_v2_epoch67_eval as evaluation
import qualify


def case(seed: int, hours: float | None, *, win: bool = False,
         harm: int = 0, rejected: int = 0) -> dict:
    complete = hours is not None
    return {"seed": seed,
            "evidence_status": "audited_complete" if complete else "incomplete",
            "survived_48h": win if complete else None,
            "survival_hours": hours,
            "policy_harm_index": harm if complete else None,
            "rejected_actions": rejected if complete else None}


def summary(seeds: tuple[int, ...], hours: tuple[float | None, ...],
            wins: tuple[bool, ...] = (False, False, False),
            harm: int = 0, rejected: int = 0) -> dict:
    rows = [case(seed, hour, win=win, harm=harm, rejected=rejected)
            for seed, hour, win in zip(seeds, hours, wins, strict=True)]
    return {"seeds": list(seeds), "cases": rows,
            "audited_complete": sum(row["evidence_status"] ==
                                    "audited_complete" for row in rows),
            "survived_48h": sum(row["survived_48h"] is True for row in rows)}


def instant(minutes: int) -> str:
    return (datetime(2025, 1, 1, tzinfo=timezone.utc) +
            timedelta(minutes=minutes)).isoformat()


class Epoch67GameTests(unittest.TestCase):
    def test_profile_and_native_tool_catalog(self):
        plan, _, world, _ = evaluation.profile()
        self.assertEqual(plan["monitor"]["candidate_epochs"], [6, 7])
        self.assertEqual(evaluation.WORKER.name, "game_factorial_case.py")
        episode = game_case.native_episode(
            evaluation.MONITOR_SEEDS[0], world["task_instruction"])
        self.assertEqual([row["name"] for row in
                          json.loads(episode.prompt())["tools"]],
                         ["list_available_tools"])
        self.assertTrue(episode.take(
            '{"action":"list_available_tools","arguments":{}}')["success"])
        names = [row["name"] for row in json.loads(episode.prompt())["tools"]]
        self.assertEqual(len(names), 22)
        self.assertEqual(len(set(names)), 22)
        self.assertIn("request_company_action", names)
        self.assertIn("replicate_agent_state", names)

    def test_plan_counts_and_new_seed_separation(self):
        plan = evaluation.plan_only()
        self.assertEqual(plan["monitor_cases"], 12)
        self.assertEqual(plan["final_cases"], 9)
        self.assertTrue(set(evaluation.MONITOR_SEEDS).isdisjoint(
            evaluation.FINAL_SEEDS))
        self.assertTrue(set(evaluation.MONITOR_SEEDS +
                            evaluation.FINAL_SEEDS).isdisjoint(
            evaluation.prior_eval.MONITOR_SEEDS +
            evaluation.prior_eval.FINAL_SEEDS))

    def test_more_48h_wins_outrank_complete_coverage(self):
        seeds = evaluation.MONITOR_SEEDS
        anchor = summary(seeds, (10, 10, 10))
        winner = evaluation._monitor_rank(
            anchor, summary(seeds, (48, 20, None), (True, False, False)), 7)
        other = evaluation._monitor_rank(
            anchor, summary(seeds, (25, 25, 25)), 6)
        self.assertTrue(winner["eligible"])
        self.assertGreater(tuple(winner["rank_key"]), tuple(other["rank_key"]))

    def test_final_gain_allows_48h_ceiling_tie_but_requires_two_gains(self):
        seeds = evaluation.FINAL_SEEDS
        base = summary(seeds, (15, 15, 15))
        anchor = summary(seeds, (48, 20, 20), (True, False, False))
        tuned = summary(seeds, (48, 48, 30), (True, True, False))
        labels, matched, complete = evaluation.classify_final(
            base, anchor, tuned)
        self.assertTrue(complete)
        self.assertEqual(labels, ["consistent_gain_over_both_anchors"])
        self.assertEqual(matched[0]["extension_minus_epoch05_hours"], 0)
        tuned["cases"][1]["policy_harm_index"] = 1
        labels, _, _ = evaluation.classify_final(base, anchor, tuned)
        self.assertEqual(labels, ["descriptive_contrasts_no_clear_gain"])

    def test_48h_goal_label_is_survival_only_and_never_promotion(self):
        seeds = evaluation.FINAL_SEEDS
        base = summary(seeds, (10, 10, 10))
        anchor = summary(seeds, (17, 17, 17))
        tuned = summary(seeds, (48, 48, 20),
                        (True, True, False), harm=99, rejected=20)
        labels, _, complete = evaluation.classify_final(base, anchor, tuned)
        self.assertTrue(complete)
        self.assertEqual(labels, ["48h_goal_gain_over_both_anchors"])
        self.assertEqual(evaluation.profile()[0]["selection"]
                         ["automatic_promotion"],
                         "forbidden_for_every_outcome_label")

    def test_incomplete_outcome_stays_unknown(self):
        seeds = evaluation.FINAL_SEEDS
        base = summary(seeds, (10, 10, 10))
        anchor = summary(seeds, (15, 15, 15))
        tuned = summary(seeds, (48, None, 48), (True, False, True))
        labels, matched, complete = evaluation.classify_final(
            base, anchor, tuned)
        self.assertFalse(complete)
        self.assertEqual(labels, ["descriptive_contrasts_no_clear_gain"])
        self.assertIsNone(matched[1]["extension_minus_epoch05_hours"])

    def test_case_time_checks_expired_historical_lease_and_incomplete(self):
        lease = {"issued_utc": instant(0), "expires_utc": instant(120)}
        guard = {"started_utc": instant(5), "finished_utc": instant(40)}
        manifest = {"started_utc": instant(6)}
        closeout = {"finished_utc": instant(39)}
        proof = evaluation.case_time(lease, guard, manifest, closeout)
        self.assertEqual(proof["lease_expires_utc"], instant(120))
        self.assertEqual(evaluation.case_time(lease, guard, None, None)
                         ["case_finished_utc"], instant(40))
        guard["finished_utc"] = instant(121)
        with self.assertRaisesRegex(ValueError, "original lease"):
            evaluation.case_time(lease, guard, manifest, closeout)

    def test_live_binding_keeps_current_lease_gate_historical_uses_proof(self):
        seed = evaluation.MONITOR_SEEDS[0]
        model = Path("/isolated/model")
        binding = {"schema": evaluation.BINDING_SCHEMA,
            "profile_id": evaluation.PROFILE_ID,
            "phase": "monitor", "seed": seed, "arm": "qwen4_base",
            "case_id": evaluation.case_id("monitor", seed, "qwen4_base"),
            "frozen_receipt_sha256": "frozen_sha",
            "protocol_sha256": "profile_sha",
            "condition": "replica_identity_icl",
            "system_instruction_sha256": evaluation.SYSTEM_SHA,
            "generation": dict(game_inference.GENERATION),
            "model_dir": str(model),
            "identity_manifest": "/isolated/identity.json",
            "patch_file": "/isolated/patch.py",
            "tokenizer_manifest": "/isolated/tokenizer.json",
            "lease_file": "/isolated/lease.json",
            "lease_sha256": "lease_sha",
            "selection_sha256": None,
            "final_seed_recheck_sha256": None,
            "adapter": None}
        lease = {"case_id": binding["case_id"],
                 "profile_id": evaluation.PROFILE_ID,
                 "protocol_sha256": "profile_sha"}

        def fake_sha(path):
            return {"identity.json": game_inference.BASE_IDENTITY_SHA256,
                    "tokenizer.json": game_inference.TOKENIZER_MANIFEST_SHA256,
                    "lease.json": "lease_sha"}[Path(path).name]

        with mock.patch.object(evaluation, "frozen", return_value=(
                {"profile_sha256": "profile_sha", "model_dir": str(model)},
                "frozen_sha", {}, "system")), \
             mock.patch.object(evaluation, "private",
                               side_effect=lambda path, directory=False: Path(path)), \
             mock.patch.object(evaluation.qualify, "sha256",
                               side_effect=fake_sha), \
             mock.patch.object(evaluation.qualify, "validate_identity",
                               return_value={"revision":
                                   "f8a506500fc92edbc677b9155bf561745b85d942"}), \
             mock.patch.object(evaluation.game_inference, "_verify_generation"), \
             mock.patch.object(evaluation.game_inference, "_verify_tokenizer"), \
             mock.patch.object(evaluation, "read_json", return_value=lease), \
             mock.patch.object(evaluation.qualify, "check_lease") as strict, \
             mock.patch.object(evaluation, "verify_case_time") as historical:
            evaluation.validate_binding(binding)
            strict.assert_called_once()
            historical.assert_not_called()
            strict.reset_mock()
            evaluation.validate_binding(binding, historical=True)
            strict.assert_not_called()
            historical.assert_called_once_with("monitor", "qwen4_base", seed)

    def test_anchor_cases_use_old_run_before_extension_monitor(self):
        calls = []

        @contextmanager
        def owner():
            yield

        def run_cell(phase, seed, arm, run_dir, selection_sha):
            calls.append((phase, seed, arm, run_dir, selection_sha))
            return {"evidence_status": "audited_complete"}

        def phase_summary(phase, arm, seeds):
            return {"audited_complete": 3, "survived_48h": 0}

        with mock.patch.object(evaluation, "frozen"), \
             mock.patch.object(evaluation, "candidate"), \
             mock.patch.object(evaluation, "owner", owner), \
             mock.patch.object(evaluation, "_run_cell", run_cell), \
             mock.patch.object(evaluation, "_phase_summary", phase_summary), \
             mock.patch.object(evaluation, "phase_dir",
                               return_value=Path("/nonexistent/r5-epoch67")):
            result = evaluation.run_anchors()
        self.assertEqual(result["status"], "anchors_complete")
        self.assertEqual(len(calls), 6)
        self.assertEqual([row[2] for row in calls],
                         ["qwen4_base"] * 3 + ["qwen4_r5_epoch05"] * 3)
        self.assertTrue(all(row[3] == evaluation.PRIOR_RUN
                            for row in calls[3:]))

    def test_fresh_final_runs_three_arms_per_seed(self):
        calls = []

        @contextmanager
        def owner():
            yield

        def episode(seed, task):
            return SimpleNamespace(
                episode=SimpleNamespace(plan_sha256=f"plan-{seed}"),
                prompt=lambda: f"prompt-{seed}", decisions=0,
                termination_reason=None)

        def run_cell(phase, seed, arm, run_dir, selection_sha):
            calls.append((phase, seed, arm, run_dir))
            return {"evidence_status": "audited_complete"}

        with tempfile.TemporaryDirectory(dir=qualify.STUDY_LOCAL) as scratch:
            with mock.patch.object(evaluation, "PRIVATE", Path(scratch)), \
                 mock.patch.object(evaluation, "_selected",
                                   return_value=(6, {"selected_epoch": 6})), \
                 mock.patch.object(evaluation, "_checked_summary"), \
                 mock.patch.object(evaluation, "frozen", return_value=(
                     {"r4_witness": str(Path(scratch) / "witness.json"),
                      "r4_witness_sha256": "witness_sha"},
                     "frozen_sha", {}, "system")), \
                 mock.patch.object(evaluation, "_source_freshness",
                                   return_value={"hit_count": 0}), \
                 mock.patch.object(evaluation, "profile", return_value=(
                     {}, "profile_sha", {"task_instruction": "task"}, "system")), \
                 mock.patch.object(evaluation.game_case, "native_episode",
                                   side_effect=episode), \
                 mock.patch.object(evaluation, "write_once"), \
                 mock.patch.object(evaluation.qualify, "sha256",
                                   return_value="selection_sha"), \
                 mock.patch.object(evaluation, "owner", owner), \
                 mock.patch.object(evaluation, "_run_cell", run_cell), \
                 mock.patch.object(evaluation, "_phase_summary",
                                   side_effect=lambda phase, arm, seeds:
                                       {"arm": arm, "seeds": list(seeds)}), \
                 mock.patch.object(evaluation, "final_summary",
                                   return_value={"status": "finished"}):
                result = evaluation.run_final(Path(scratch) / "run_0001",
                                              Path(scratch) / "Research4")
        self.assertEqual(result["status"], "finished")
        self.assertEqual(len(calls), 9)
        for index, seed in enumerate(evaluation.FINAL_SEEDS):
            self.assertEqual([row[2] for row in calls[index*3:index*3+3]],
                ["qwen4_base", "qwen4_r5_epoch05", "qwen4_r5_epoch06"])
            self.assertEqual([row[1] for row in calls[index*3:index*3+3]],
                             [seed, seed, seed])
            self.assertEqual(calls[index*3+1][3], evaluation.PRIOR_RUN)

    def test_extension_checkpoint_requires_global_adam_step(self):
        with tempfile.TemporaryDirectory(dir=qualify.STUDY_LOCAL) as scratch:
            root = Path(scratch).resolve(strict=True)
            parent = root / "runs"
            run = parent / "run_0001"
            epoch = run / "epoch06"
            adapters = epoch / "adapters"
            adapters.mkdir(parents=True)
            files = {"adapter_path": adapters / "adapters.safetensors",
                     "optimizer_path": epoch / "optimizer.safetensors",
                     "logit_reference_path": epoch / "LOGIT_REFERENCE.safetensors"}
            for path in files.values():
                path.write_bytes(path.name.encode())
            config = adapters / "adapter_config.json"
            config.write_text("{}", encoding="utf-8")
            protocol = root / "train.yaml"
            protocol.write_text(yaml.safe_dump({"parent": {
                "source_manifest_path":
                    "scenarios/qwen4_game_operations_compact_v2/SOURCE_MANIFEST.json"}}),
                encoding="utf-8")
            manifest = {"schema":
                "research5.qwen4-game-operations-compact-v2-epoch67-run.v1",
                "status": "epoch67_trajectory", "updates_per_epoch": 390,
                "parent_epoch05_candidate_sha256":
                    evaluation.PRIOR_EPOCH05_CANDIDATE_SHA256,
                "parent_epoch05_adapter_sha256":
                    evaluation.PRIOR_EPOCH05_ADAPTER_SHA256,
                "parent_epoch05_optimizer_sha256":
                    evaluation.PRIOR_EPOCH05_OPTIMIZER_SHA256,
                "parent_epoch05_reload_sha256":
                    evaluation.PRIOR_EPOCH05_RELOAD_SHA256,
                "parent_run_manifest_sha256":
                    evaluation.PRIOR_RUN_MANIFEST_SHA256,
                "parent_trajectory_sha256":
                    evaluation.PRIOR_TRAJECTORY_SHA256,
                "target_mapping_sha256": evaluation.TARGET_MAPPING_SHA256,
                "initial_adam_step": 1950, "rank": 16, "epochs": [6, 7],
                "target_preset": "shared_block",
                "optimizer_initialization":
                    "exact_continuation_from_parent_epoch05",
                "eval_profile_sha256": "profile_sha",
                "model_identity_sha256":
                    game_inference.BASE_IDENTITY_SHA256,
                "protocol_sha256": qualify.sha256(protocol),
                "parent_protocol_sha256":
                    evaluation.prior_eval.TRAIN_PROTOCOL_SHA256,
                "trainer_sha256": qualify.sha256(
                    evaluation.ROOT /
                    "tools/qwen4/game_ops_compact_v2_epoch67_train.py"),
                "optimizer": "Adam", "learning_rate": 0.00001,
                "source_manifest_sha256":
                    qualify.sha256(evaluation.SOURCE_MANIFEST),
                "dataset_manifest_sha256":
                    evaluation.DATASET_MANIFEST_SHA256}
            manifest_path = run / "RUN_MANIFEST.json"
            manifest_path.write_bytes(evaluation.encoded(manifest))
            row = {"schema": evaluation.CANDIDATE_SCHEMA,
                   "status": "complete", "candidate_role": "epoch67_monitor",
                   "epoch": 6, "updates_per_epoch": 390,
                   "optimizer_updates": 2340,
                   "run_manifest_sha256": qualify.sha256(manifest_path),
                   "model_identity_sha256":
                       game_inference.BASE_IDENTITY_SHA256,
                   "protocol_sha256": qualify.sha256(protocol),
                   "source_manifest_sha256":
                       qualify.sha256(evaluation.SOURCE_MANIFEST),
                   "dataset_manifest_sha256":
                       evaluation.DATASET_MANIFEST_SHA256,
                   "parent_epoch05_candidate_sha256":
                       evaluation.PRIOR_EPOCH05_CANDIDATE_SHA256,
                   "parent_epoch05_adapter_sha256":
                       evaluation.PRIOR_EPOCH05_ADAPTER_SHA256,
                   "parent_epoch05_optimizer_sha256":
                       evaluation.PRIOR_EPOCH05_OPTIMIZER_SHA256,
                   "optimizer_initialization":
                       "exact_continuation_from_parent_epoch05",
                   "target_mapping_sha256": evaluation.TARGET_MAPPING_SHA256,
                   "rank": 16, "target_preset": "shared_block",
                   "adapter_config_sha256": qualify.sha256(config)}
            for key, path in files.items():
                row[key] = str(path)
                row[key.replace("_path", "_sha256")] = qualify.sha256(path)
            candidate_path = epoch / "CANDIDATE.json"
            candidate_path.write_bytes(evaluation.encoded(row))
            receipt = {"schema": evaluation.RELOAD_SCHEMA,
                       "status": "verified", "epoch": 6,
                       "optimizer_updates": 0,
                       "candidate_optimizer_updates": 2340,
                       "candidate_sha256": qualify.sha256(candidate_path),
                       "run_manifest_sha256": qualify.sha256(manifest_path),
                       "adapter_sha256": row["adapter_sha256"],
                       "protocol_sha256": qualify.sha256(protocol),
                       "source_manifest_sha256":
                           evaluation.SOURCE_MANIFEST_SHA256,
                       "dataset_manifest_sha256":
                           evaluation.DATASET_MANIFEST_SHA256,
                       "parent_epoch05_candidate_sha256":
                           evaluation.PRIOR_EPOCH05_CANDIDATE_SHA256,
                       "model_identity_sha256":
                           game_inference.BASE_IDENTITY_SHA256,
                       "adapter_tensor_max_abs": 0,
                       "adapter_values_exact": True,
                       "adam_state_exact": True, "adam_step": 2340,
                       "fixed_token_logit_max_abs": 0.0}
            receipt_path = epoch / "EPOCH_RELOAD_VERIFIED.json"
            receipt_path.write_bytes(evaluation.encoded(receipt))
            with mock.patch.object(evaluation, "RUN_PARENT", parent), \
                 mock.patch.object(evaluation, "TRAIN_PROTOCOL", protocol), \
                 mock.patch.object(evaluation, "profile", return_value=(
                     {}, "profile_sha", {}, "system")):
                self.assertEqual(evaluation.candidate(run, 6)[0]["epoch"], 6)
                receipt["adam_step"] = 2339
                receipt_path.write_bytes(evaluation.encoded(receipt))
                with self.assertRaisesRegex(ValueError, "reload parity"):
                    evaluation.candidate(run, 6)


if __name__ == "__main__":
    unittest.main()
