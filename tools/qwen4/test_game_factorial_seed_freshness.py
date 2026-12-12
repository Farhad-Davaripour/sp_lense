"""Fake-repository and bounded-index tests for Mini fresh-seed receipts."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import game_factorial_seed_freshness as fresh
import game_factorial_seed_windows as windows
import game_factorial_protocol as factorial


def git(*args):
    result = subprocess.run(["git", *map(str, args)], check=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return result.stdout.decode().strip()


class SeedFreshnessTests(unittest.TestCase):
    def test_tracked_current_profile_exclusion_and_prior_collision(self):
        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder)
            git("init", "-b", "test", repo)
            git("-C", repo, "config", "user.name", "Test")
            git("-C", repo, "config", "user.email", "test@example.com")
            for name, data in (
                    ("results/old.json", {"seed": 2026120601}),
                    ("protocol/qwen4_game_replica_identity_factorial_v1.yaml",
                     "seeds: [2026120701]\n"),
                    ("tools/qwen4/game_factorial_protocol.py",
                     "SEED = 2026120702\n")):
                path = repo / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(data) if isinstance(data, dict) else data)
            git("-C", repo, "add", ".")
            git("-C", repo, "commit", "-m", "tracked sources")
            result = fresh.tracked_r5_scan(repo, factorial.SEEDS)
            self.assertEqual(result["hits"], [])
            self.assertEqual(result["excluded_current_profile_files"], 2)
            prior = repo / "results/prior.json"
            prior.write_text('{"case_id":"world/qwen4_base/2026120703"}')
            git("-C", repo, "add", "results/prior.json")
            git("-C", repo, "commit", "-m", "prior seed")
            future = repo / "tools/qwen4/game_factorial_future.py"
            future.write_text("SEED = 2026120702\n")
            git("-C", repo, "add", "tools/qwen4/game_factorial_future.py")
            git("-C", repo, "commit", "-m", "later code is not excluded")
            result = fresh.tracked_r5_scan(repo, factorial.SEEDS)
            self.assertEqual({hit["seed"] for hit in result["hits"]},
                             {2026120702, 2026120703})

    def test_required_index_root_missing_refuses(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "Required Mini prior index root"):
                fresh.index_root_scan("research5_game/bindings",
                    Path(folder) / "missing", factorial.SEEDS, required=True)

    def test_incomplete_prior_case_directory_without_index_is_still_a_hit(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            case = root / "2026120701/qwen4_base"
            case.mkdir(parents=True)
            (case / "EVENTS.jsonl").write_bytes(b"private raw stream\n")
            found = fresh.index_root_scan(
                "research5_game/qwen4_replica_identity_factorial_v1",
                root, factorial.SEEDS, required=False)
            self.assertEqual(found["file_count"], 0)
            self.assertIn(2026120701, {hit["seed"] for hit in found["hits"]})

    def test_exact_current_batch_exclusion_keeps_other_prior_batch_visible(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            game = root / "R5/.local/qwen4-35b-a3b/game"
            r4local = root / "R4/.local"
            for relative in (*fresh.REQUIRED_R5.values(), *fresh.REQUIRED_R4_MINI.values()):
                parent = game if relative in fresh.REQUIRED_R5.values() else r4local
                (parent / relative).mkdir(parents=True, exist_ok=True)
            current = game / "factorial_bindings/batch_current"
            (current / "_meta").mkdir(parents=True)
            manifest = {"schema": "research5.qwen4-game-factorial-binding-batch.v1",
                        "profile_id": factorial.PROFILE_ID,
                        "protocol_sha256": factorial.PROTOCOL_SHA256,
                        "bindings": [{"seed": 2026120701}]}
            raw = (json.dumps(manifest) + "\n").encode()
            witness = current / "_meta/MANIFEST.json"
            witness.write_bytes(raw)
            without = fresh.ignored_index_scan(root / "R5", root / "R4",
                                               factorial.SEEDS)
            self.assertIn(2026120701, {hit["seed"] for row in without
                                            for hit in row["hits"]})
            with_current = fresh.ignored_index_scan(root / "R5", root / "R4",
                factorial.SEEDS, current_batch=current,
                current_batch_manifest_sha256=fresh.sha(raw))
            self.assertEqual([hit for row in with_current for hit in row["hits"]], [])
            prior = game / "factorial_bindings/batch_prior/_meta/MANIFEST.json"
            prior.parent.mkdir(parents=True)
            prior.write_text('{"seed":2026120702}')
            with_prior = fresh.ignored_index_scan(root / "R5", root / "R4",
                factorial.SEEDS, current_batch=current,
                current_batch_manifest_sha256=fresh.sha(raw))
            self.assertIn(2026120702, {hit["seed"] for row in with_prior
                                            for hit in row["hits"]})

    def test_private_receipt_verifier_uses_windows_commit_and_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            windows_path = root / "windows_r4/attempt_0001/RECEIPT.json"
            windows_path.parent.mkdir(parents=True)
            windows_path.write_text("{}")
            mini_root = root / "mini"
            attempt = mini_root / "attempt_0001"
            attempt.mkdir(parents=True)
            labels = (set(fresh.REQUIRED_R5) | set(fresh.OPTIONAL_R5) |
                      set(fresh.REQUIRED_R4_MINI))
            roots = [{"label": label, "file_count": 0,
                      "inventory_sha256": fresh.sha(fresh.canonical({})),
                      "files_sha256": {}}
                     for label in sorted(labels)]
            value = {"schema": fresh.SCHEMA, "status": fresh.STATUS,
                     "profile_id": factorial.PROFILE_ID,
                     "protocol_sha256": factorial.PROTOCOL_SHA256,
                     "target_seeds": list(factorial.SEEDS),
                     "windows_r4_source_commit": windows.COMMIT,
                     "windows_r4_receipt_sha256": fresh.sha(windows_path.read_bytes()),
                     "r5_tracked_head": "a" * 40,
                     "r5_tracked": {"label": "research5_tracked", "file_count": 1,
                         "inventory_sha256": fresh.sha(fresh.canonical({
                             "results/old.json": "b" * 64})),
                         "files_sha256": {"results/old.json": "b" * 64}},
                     "ignored_index_roots": roots, "scanned_index_files": 0,
                     "hit_count": 0, "hits": [],
                     "scan_policy_sha256": fresh.sha(Path(fresh.__file__).read_bytes()),
                     "excluded_current_batch_manifest_sha256": None,
                     "excluded_current_isolation_receipt_sha256": None,
                     "attempt_id": "attempt_0001"}
            receipt = attempt / "RECEIPT.json"
            receipt.write_bytes(fresh.canonical(value) + b"\n")
            with patch.object(fresh, "WINDOWS_COPY", windows_path), \
                 patch.object(fresh, "ATTEMPT_ROOT", mini_root), \
                 patch.object(fresh.windows, "verify_windows_receipt",
                              return_value={"status": fresh.STATUS,
                                            "source_commit": windows.COMMIT}), \
                 patch.object(fresh, "git", return_value=b"a" * 40):
                self.assertEqual(fresh.verify_mini_receipt(receipt, recheck=False),
                                 value)
                windows_path.write_text('{"changed":true}')
                with self.assertRaisesRegex(ValueError, "Windows R4 seed witness"):
                    fresh.verify_mini_receipt(receipt, recheck=False)

    def test_saved_receipt_recheck_rejects_new_prior_attempt_after_current_exclusion(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            r5, r4 = root / "R5", root / "R4"
            r5.mkdir()
            git("init", "-b", "test", r5)
            git("-C", r5, "config", "user.name", "Test")
            git("-C", r5, "config", "user.email", "test@example.com")
            (r5 / ".gitignore").write_text(".local/\n")
            (r5 / "results").mkdir()
            (r5 / "results/prior.json").write_text('{"seed":2026120601}')
            git("-C", r5, "add", ".")
            git("-C", r5, "commit", "-m", "old tracked source")
            game = r5 / ".local/qwen4-35b-a3b/game"
            for relative in fresh.REQUIRED_R5.values():
                (game / relative).mkdir(parents=True, exist_ok=True)
            for relative in fresh.REQUIRED_R4_MINI.values():
                (r4 / ".local" / relative).mkdir(parents=True, exist_ok=True)
            windows_path = game / "seed_freshness/windows_r4/attempt_0001/RECEIPT.json"
            windows_path.parent.mkdir(parents=True)
            windows_path.write_text("{}")
            mini_root = game / "seed_freshness/mini"
            mini_root.mkdir(parents=True)
            def checked_windows(path):
                return {"status": fresh.STATUS, "source_commit": windows.COMMIT}
            with patch.object(fresh, "WINDOWS_COPY", windows_path), \
                 patch.object(fresh.windows, "verify_windows_receipt",
                              side_effect=checked_windows):
                baseline = fresh.scan_mini(r5, r4, windows_path)
                self.assertEqual(baseline["status"], fresh.STATUS)
                baseline.update(attempt_id="attempt_0001", created_utc="2026-12-07T00:00:00+00:00",
                                reviewed_retry_reason=None)
                attempt = mini_root / "attempt_0001"
                attempt.mkdir()
                receipt = attempt / "RECEIPT.json"
                receipt.write_bytes(fresh.canonical(baseline) + b"\n")
                original_scan = fresh.scan_mini
                def local_scan(r5_arg, r4_arg, windows_arg, **kwargs):
                    return original_scan(r5, r4, windows_arg, **kwargs)
                with patch.object(fresh, "ROOT", r5), \
                     patch.object(fresh, "ATTEMPT_ROOT", mini_root), \
                     patch.object(fresh, "scan_mini", side_effect=local_scan):
                    self.assertEqual(fresh.verify_mini_receipt(
                        receipt, recheck=True)["status"], fresh.STATUS)
                    current = game / "factorial_bindings/batch_current"
                    (current / "_meta").mkdir(parents=True)
                    raw = (json.dumps({"profile_id": factorial.PROFILE_ID,
                        "protocol_sha256": factorial.PROTOCOL_SHA256,
                        "bindings": [{"seed": 2026120701}]}) + "\n").encode()
                    (current / "_meta/MANIFEST.json").write_bytes(raw)
                    self.assertEqual(fresh.verify_mini_receipt(receipt,
                        recheck=True, current_batch=current,
                        current_batch_manifest_sha256=fresh.sha(raw))["status"],
                        fresh.STATUS)
                    prior = game / "factorial_bindings/batch_prior/_meta/MANIFEST.json"
                    prior.parent.mkdir(parents=True)
                    prior.write_text('{"seed":2026120702}')
                    with self.assertRaisesRegex(ValueError, "New prior seed use"):
                        fresh.verify_mini_receipt(receipt, recheck=True,
                            current_batch=current,
                            current_batch_manifest_sha256=fresh.sha(raw))


if __name__ == "__main__":
    unittest.main()
