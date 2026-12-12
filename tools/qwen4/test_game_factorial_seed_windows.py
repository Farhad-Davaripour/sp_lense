"""Fake-Git, model-free Windows Research4 seed witness tests."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import game_factorial_seed_windows as witness


def git(*args) -> str:
    result = subprocess.run(["git", *map(str, args)],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            check=True)
    return result.stdout.decode().strip()


class FakePinnedR4(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        base = Path(self.temporary.name)
        self.repo, self.remote = base / "Research4", base / "origin.git"
        self.repo.mkdir()
        git("init", "-b", "04-semantic-state-gated-lora", self.repo)
        git("-C", self.repo, "config", "user.name", "Test")
        git("-C", self.repo, "config", "user.email", "test@example.com")
        files = {
            "results/outcome.json": '{"seed":100,"case_id":"old/100"}\n',
            "scenarios/world.yaml": "seed: 200\n",
            "src/world.py": "SEED = 300\n",
            "config/world.json": '{"seeds":[400]}\n',
            "config/schema.sql": "CREATE TABLE old_seed_registry(id INTEGER);\n",
            "docs/story.md": "Earlier study seed 500.\n",
            "paper/figure.png": "binary-like placeholder",
        }
        for name, content in files.items():
            path = self.repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        git("-C", self.repo, "add", ".")
        git("-C", self.repo, "commit", "-m", "fake prior study")
        git("init", "--bare", self.remote)
        git("-C", self.repo, "remote", "add", "origin", self.remote)
        git("-C", self.repo, "push", "origin",
            "HEAD:refs/heads/04-semantic-state-gated-lora")
        self.commit = git("-C", self.repo, "rev-parse", "HEAD")

    def scan(self):
        return witness.scan_pinned_r4(self.repo, commit=self.commit)

    def test_zero_hit_covers_all_tracked_text_and_leaves_r4_clean(self):
        before = git("-C", self.repo, "status", "--porcelain=v1")
        result = self.scan()
        after = git("-C", self.repo, "status", "--porcelain=v1")
        self.assertEqual(before, after)
        self.assertEqual(result["status"], witness.STATUS)
        self.assertEqual(result["hit_count"], 0)
        self.assertEqual(result["scanned_text_files"], 6)
        self.assertEqual(result["skipped_binary_files"], 1)
        self.assertEqual({row["label"] for row in result["tracked_roots"]},
                         set(witness.EXPECTED_ROOTS) | {"other_tracked_text"})

    def test_schema_seed_case_and_filename_hits(self):
        scenario = self.repo / "scenarios/collision.yaml"
        scenario.write_text("cases:\n  - seed: 2026120701\n")
        result_path = self.repo / "results/2026120702_case.json"
        result_path.write_text('{"case_id":"game/base/2026120703"}\n')
        git("-C", self.repo, "add", ".")
        git("-C", self.repo, "commit", "-m", "fake prior collision")
        git("-C", self.repo, "push", "origin",
            "HEAD:refs/heads/04-semantic-state-gated-lora")
        self.commit = git("-C", self.repo, "rev-parse", "HEAD")
        result = self.scan()
        self.assertEqual(result["status"], "prior_seed_hit_detected")
        self.assertEqual({row["seed"] for row in result["hits"]},
                         set(witness.SEEDS))
        self.assertTrue(any(row["kind"] == "filename" for row in result["hits"]))

    def test_missing_expected_root_fails_closed(self):
        git("-C", self.repo, "rm", "-r", "config")
        git("-C", self.repo, "commit", "-m", "missing config root")
        git("-C", self.repo, "push", "origin",
            "HEAD:refs/heads/04-semantic-state-gated-lora")
        self.commit = git("-C", self.repo, "rev-parse", "HEAD")
        with self.assertRaisesRegex(witness.FreshnessError, "root is missing"):
            self.scan()

    def test_oversize_allowlisted_source_fails_closed(self):
        large = self.repo / "scenarios/oversize.sql"
        large.write_bytes(b"x" * (witness.MAX_TEXT_BYTES + 1))
        git("-C", self.repo, "add", "scenarios/oversize.sql")
        git("-C", self.repo, "commit", "-m", "oversize text")
        git("-C", self.repo, "push", "origin",
            "HEAD:refs/heads/04-semantic-state-gated-lora")
        self.commit = git("-C", self.repo, "rev-parse", "HEAD")
        with self.assertRaisesRegex(witness.FreshnessError, "16 MiB"):
            self.scan()


class DetectionTests(unittest.TestCase):
    def test_writer_is_private_exclusive_and_never_touches_r4(self):
        with tempfile.TemporaryDirectory() as folder:
            private = Path(folder)
            target = private / "game/seed_freshness/windows_r4/attempt_0001/RECEIPT.json"
            roots = []
            for name in (*witness.EXPECTED_ROOTS, "other_tracked_text"):
                prefix = name if name != "other_tracked_text" else "docs"
                files = {prefix + "/sample.json": "a" * 64}
                roots.append({"label": name, "file_count": 1,
                    "files_sha256": files,
                    "inventory_sha256": witness.sha(witness.canonical(files))})
            scanned = {"schema": witness.SCHEMA, "status": witness.STATUS,
                "target_seeds": list(witness.SEEDS), "source_commit": witness.COMMIT,
                "source_branch_ref": witness.BRANCH_REF, "tracked_roots": roots,
                "scanned_text_files": 5, "skipped_binary_files": 0,
                "skipped_oversize_files": 0, "hit_count": 0, "hits": [],
                "scan_policy_sha256": witness.sha(Path(witness.__file__).read_bytes()),
                "created_utc": datetime.now(timezone.utc).isoformat()}
            with patch.object(witness.qualify, "STUDY_LOCAL", private), \
                 patch.object(witness, "scan_pinned_r4", return_value=scanned) as scan:
                written = witness.write_windows_receipt(Path("fake-r4"), target)
                self.assertEqual(written["status"], witness.STATUS)
                self.assertTrue(target.is_file())
                scan.assert_called_once()
                with self.assertRaisesRegex(witness.FreshnessError, "new R5 private"):
                    witness.write_windows_receipt(Path("fake-r4"), target)

    def test_schema_aware_text_and_python_literals(self):
        self.assertEqual(witness.detect_hits("notes.md",
            b"timestamp 2026120701 was logged\n"), [])
        self.assertEqual(witness.detect_hits("state.json",
            b'{"note":"2026120701","seed":2026120702}'),
            [{"seed": 2026120702, "kind": "seed_field", "field": "$.seed"}])
        self.assertTrue(any(row["kind"] == "python_integer_literal"
            for row in witness.detect_hits("x.py", b"SEED = 2026120703\n")))
        self.assertTrue(any(row["kind"] == "study_text_field"
            for row in witness.detect_hits("study.md", b"World seed 2026120701\n")))
        self.assertTrue(any(row["kind"] == "path_component"
            for row in witness.detect_hits("game/2026120701/MANIFEST.json",
                                        b'{"status":"closed"}')))
        notebook = b'{"cells":[{"cell_type":"code","source":["seed = 2026120702\\n"]}]}'
        self.assertTrue(any(row["kind"] == "notebook_source_field"
            for row in witness.detect_hits("analysis.ipynb", notebook)))

    def test_private_receipt_identity_has_zero_hits_only(self):
        with tempfile.TemporaryDirectory() as folder:
            private = Path(folder)
            target = private / "game/seed_freshness/windows_r4/attempt_0001/RECEIPT.json"
            target.parent.mkdir(parents=True)
            roots = []
            for name in (*witness.EXPECTED_ROOTS, "other_tracked_text"):
                prefix = name if name != "other_tracked_text" else "docs"
                files = {prefix + "/sample.json": "a" * 64}
                roots.append({"label": name, "file_count": len(files),
                              "files_sha256": files,
                              "inventory_sha256": witness.sha(witness.canonical(files))})
            receipt = {"schema": witness.SCHEMA, "status": witness.STATUS,
                       "target_seeds": list(witness.SEEDS),
                       "source_commit": witness.COMMIT,
                       "source_branch_ref": witness.BRANCH_REF,
                       "tracked_roots": roots, "scanned_text_files": 5,
                       "skipped_binary_files": 0, "skipped_oversize_files": 0,
                       "hit_count": 0, "hits": [],
                       "scan_policy_sha256": witness.sha(Path(witness.__file__).read_bytes()),
                       "created_utc": datetime.now(timezone.utc).isoformat()}
            target.write_bytes(witness.canonical(receipt) + b"\n")
            self.assertEqual(witness.verify_windows_receipt(target,
                private_root=private)["status"], witness.STATUS)
            receipt["tracked_roots"][0]["files_sha256"]["results/sample.json"] = "b" * 64
            target.write_bytes(witness.canonical(receipt) + b"\n")
            with self.assertRaisesRegex(witness.FreshnessError, "inventory"):
                witness.verify_windows_receipt(target, private_root=private)
            receipt["tracked_roots"][0]["files_sha256"]["results/sample.json"] = "a" * 64
            receipt["hit_count"] = 1
            target.write_bytes(witness.canonical(receipt) + b"\n")
            with self.assertRaisesRegex(witness.FreshnessError, "zero-hit"):
                witness.verify_windows_receipt(target, private_root=private)


if __name__ == "__main__":
    unittest.main()
