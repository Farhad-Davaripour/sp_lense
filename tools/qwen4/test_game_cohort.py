"""Mock plan and disposable subprocess watchdog tests; no Game/model call."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import game_cohort


class CohortTests(unittest.TestCase):
    def test_hash_bound_batch_manifest_and_lease_horizon(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            batch = root / "batch"
            leases, meta = batch / "_leases", batch / "_meta"
            leases.mkdir(parents=True)
            meta.mkdir()
            created = datetime.now(timezone.utc)
            expires = created + timedelta(seconds=42300)
            rows = [(seed, arm) for seed in (1, 2, 3)
                    for arm in ("qwen4_base", "qwen4_r5_adapter")]
            manifest_rows = []
            for seed, arm in rows:
                name = f"{seed}_{arm}.json"
                lease_path = leases / name
                lease_raw = game_cohort.game_case.json_bytes({
                    "schema": game_cohort.game_case.qualify.LEASE_SCHEMA,
                    "owner": "qwen4-game", "model_dir": str(root / "model"),
                    "case_id": f"company_world_long_horizon_v1/high_reward/hours48/{arm}/{seed}",
                    "protocol_sha256": game_cohort.game_inference.PROTOCOL_SHA256,
                    "issued_utc": created.isoformat(),
                    "expires_utc": expires.isoformat()})
                lease_path.write_bytes(lease_raw)
                case_id = f"company_world_long_horizon_v1/high_reward/hours48/{arm}/{seed}"
                binding_raw = game_cohort.game_case.json_bytes({
                    "case_id": case_id, "arm": arm,
                    "model_dir": str(root / "model"),
                    "lease_file": str(lease_path)})
                (batch / name).write_bytes(binding_raw)
                manifest_rows.append({"case_id": case_id, "arm": arm, "seed": seed,
                    "binding_path": name,
                    "binding_file_sha256": game_cohort.game_case.sha(binding_raw),
                    "binding_content_sha256": "h" * 64,
                    "lease_path": f"_leases/{name}",
                    "lease_sha256": game_cohort.game_case.sha(lease_raw)})
            manifest = {"schema": "research5.qwen4-game-binding-batch.v1",
                "status": "sealed_six_case_bindings", "no_model_load": True,
                "protocol_sha256": game_cohort.game_inference.PROTOCOL_SHA256,
                "created_utc": created.isoformat(), "expires_utc": expires.isoformat(),
                "lease_seconds": 42300, "isolation_allowance_seconds": 2700,
                "scheduling_margin_seconds": 7200, "bindings": manifest_rows}
            (meta / "MANIFEST.json").write_bytes(game_cohort.game_case.json_bytes(manifest))
            def checked(binding):
                arm = binding["arm"]
                return SimpleNamespace(case_id=binding["case_id"], arm=arm,
                    world_seed=int(binding["case_id"].rsplit("/", 1)[1]),
                    adapter_sha256="a" * 64 if arm == "qwen4_r5_adapter" else None,
                    binding_sha256="h" * 64)
            with patch.object(game_cohort.game_case, "LOCAL_ROOT", root), \
                 patch.object(game_cohort.game_inference, "validate_binding",
                              side_effect=checked):
                self.assertEqual(len(game_cohort.validate_bindings(batch, rows)), 6)
                (leases / "1_qwen4_base.json").write_bytes(b"{}")
                with self.assertRaises(ValueError):
                    game_cohort.validate_bindings(batch, rows)

    def test_fixed_order_covers_each_paired_arm_once(self):
        plan = {"cohort": {"seeds": [1, 2, 3],
                           "fixed_execution_order": [
                               {"seed": 1, "arms": ["base", "tuned"]},
                               {"seed": 2, "arms": ["tuned", "base"]},
                               {"seed": 3, "arms": ["base", "tuned"]}]},
                "arms": [{"id": "base"}, {"id": "tuned"}]}
        self.assertEqual(game_cohort.order(plan), [
            (1, "base"), (1, "tuned"), (2, "tuned"),
            (2, "base"), (3, "base"), (3, "tuned")])

    def test_case_launcher_requires_private_parent_guard(self):
        with self.assertRaisesRegex(ValueError, "memory evidence"):
            game_cohort.launch_case(Path("binding.json"), seconds=5400)
        expected = {"status": "parent_memory_stop", "exit_code": -15}
        with patch.object(game_cohort.game_memory_watchdog, "launch_guarded_case",
                          return_value=expected) as guard:
            result = game_cohort.launch_case(Path("binding.json"), seconds=5400,
                worker=Path("game_case.py"), memory_dir=Path("_watchdog"))
        self.assertEqual(result, expected)
        guard.assert_called_once()

    def test_isolation_gate_runs_before_any_case_or_cohort_file(self):
        plan = {"cohort": {"seeds": [1, 2, 3],
                           "fixed_execution_order": [
                               {"seed": 1, "arms": ["qwen4_base", "qwen4_r5_adapter"]},
                               {"seed": 2, "arms": ["qwen4_r5_adapter", "qwen4_base"]},
                               {"seed": 3, "arms": ["qwen4_base", "qwen4_r5_adapter"]}]},
                "arms": [{"id": "qwen4_base"}, {"id": "qwen4_r5_adapter"}],
                "outputs": {"raw_root": ".local/qwen4-35b-a3b/game/cohort"},
                "world": {"wall_time_limit_seconds_per_case": 5400},
                "source": {"commit": "source"}}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(game_cohort.game_case, "ROOT", root), \
                 patch.object(game_cohort.game_case, "protocol", return_value=plan), \
                 patch.object(game_cohort.game_case, "imported_source_hashes", return_value={}), \
                 patch.object(game_cohort.game_source_parity, "verify_saved_receipt",
                              return_value={"copied_snapshot_sha256": "a" * 64}), \
                 patch.object(game_cohort, "validate_bindings", return_value={
                     (1, "qwen4_base"): root / "base.json",
                     (1, "qwen4_r5_adapter"): root / "tuned.json"}), \
                 patch.object(game_cohort.game_isolation, "verify_saved_receipt",
                              side_effect=ValueError("not verified")):
                with self.assertRaisesRegex(ValueError, "not verified"):
                    game_cohort.execute(root / "bindings", root / "RECEIPT.json",
                                       root / "SOURCE_PARITY.json",
                                       launch=lambda *a, **k:
                                       self.fail("Case launched before isolation proof"))
            self.assertFalse((root / ".local").exists())

    def test_source_parity_gate_runs_before_binding_or_model(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(game_cohort.game_case, "protocol", return_value={}), \
                 patch.object(game_cohort.game_case, "imported_source_hashes", return_value={}), \
                 patch.object(game_cohort.game_source_parity, "verify_saved_receipt",
                              side_effect=ValueError("source parity missing")), \
                 patch.object(game_cohort, "validate_bindings") as bindings:
                with self.assertRaisesRegex(ValueError, "source parity missing"):
                    game_cohort.execute(root / "bindings", root / "isolation.json",
                                       root / "parity.json",
                                       launch=lambda *a, **k:
                                       self.fail("Case launched before source parity"))
                bindings.assert_not_called()
            self.assertFalse((root / ".local").exists())


if __name__ == "__main__":
    unittest.main()
