"""Import gates exercised only in disposable fake Git repositories."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import import_research4_game as importer


def command(*args):
    result = subprocess.run(["git", *map(str, args)], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, check=True)
    return result.stdout.decode().strip()


class FakeRepositories(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        self.source, self.destination, self.remote = (root / name for name in
                                                      ("R4", "R5", "origin.git"))
        self.source.mkdir()
        self.destination.mkdir()
        command("init", "-b", importer.R4_BRANCH, self.source)
        command("-C", self.source, "config", "user.name", "Test")
        command("-C", self.source, "config", "user.email", "test@example.com")
        self.contents = {}
        for name in sorted(importer.PINNED_PATHS):
            data = ("pinned fake source " + name + "\n").encode()
            path = self.source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            self.contents[name] = data
        command("-C", self.source, "add", ".")
        command("-C", self.source, "commit", "-m", "fake source")
        self.commit = command("-C", self.source, "rev-parse", "HEAD")
        command("init", "--bare", self.remote)
        command("-C", self.source, "remote", "add", "origin", self.remote)
        command("-C", self.source, "push", "origin",
                f"HEAD:refs/heads/{importer.R4_BRANCH}")
        command("init", "-b", "r5-test", self.destination)
        command("-C", self.destination, "config", "user.name", "Test")
        command("-C", self.destination, "config", "user.email", "test@example.com")
        (self.destination / ".gitignore").write_text(".local/\n")
        (self.destination / ".gitattributes").write_text(
            "/src/*.py text eol=lf\n/config/*.json text eol=lf\n"
            "/scenarios/company_world_v1/* text eol=lf\n"
            "/scenarios/company_world_v2/* text eol=lf\n"
            "/scenarios/company_world_long_horizon_v1/* text eol=lf\n")
        command("-C", self.destination, "add", ".")
        command("-C", self.destination, "commit", "-m", "fake target")
        self.inventory = {name: hashlib.sha256(data).hexdigest()
                          for name, data in self.contents.items()}

    def plan(self):
        return importer.plan_import(self.source, self.destination,
                                    self.inventory, commit=self.commit)

    def winner_receipt(self):
        directory = self.destination / ".local" / "qwen4-35b-a3b" / "winner"
        directory.mkdir(parents=True)
        verified = {"schema": "research5.qwen4-hpo-winner-reload.v1",
                    "status": "verified", "selection_sha256": "a" * 64,
                    "adapter_sha256": "b" * 64}
        raw = (json.dumps(verified) + "\n").encode()
        receipt = directory / "WINNER_VERIFIED.json"
        receipt.write_bytes(raw)
        (directory / "RESULT.json").write_text(json.dumps({
            "schema": "research5.qwen4-supervised-hpo-run.v1",
            "mode": "verify-winner", "status": "winner_reload_verified",
            "selection_sha256": "a" * 64,
            "verification_sha256": hashlib.sha256(raw).hexdigest()}))
        return receipt

    def test_dry_run_checks_exact_blob_and_writes_nothing(self):
        plan = self.plan()
        self.assertEqual(plan.preview()["file_count"], 24)
        self.assertEqual(plan.preview()["source_commit"], self.commit)
        self.assertFalse((self.destination / "src").exists())
        self.assertEqual(command("-C", self.destination, "status", "--porcelain"), "")

    def test_source_hash_and_remote_tip_must_match(self):
        wrong = dict(self.inventory)
        wrong["src/continuity_game.py"] = "0" * 64
        with self.assertRaisesRegex(importer.ImportGateError, "SHA-256 differs"):
            importer.plan_import(self.source, self.destination, wrong, commit=self.commit)
        (self.source / "new.txt").write_text("new tip")
        command("-C", self.source, "add", "new.txt")
        command("-C", self.source, "commit", "-m", "advance fake remote")
        command("-C", self.source, "push", "origin",
                f"HEAD:refs/heads/{importer.R4_BRANCH}")
        with self.assertRaisesRegex(importer.ImportGateError, "remote branch tip"):
            self.plan()

    def test_dirty_target_and_existing_target_are_refused(self):
        scratch = self.destination / "scratch.txt"
        scratch.write_text("dirty")
        with self.assertRaisesRegex(importer.ImportGateError, "dirty"):
            self.plan()
        scratch.unlink()
        target = self.destination / "src" / "continuity_game.py"
        target.parent.mkdir()
        target.write_text("already here")
        command("-C", self.destination, "add", ".")
        command("-C", self.destination, "commit", "-m", "existing target")
        with self.assertRaisesRegex(importer.ImportGateError, "Refusing to overwrite"):
            self.plan()

    def test_winner_gate_and_disposable_copy_preserve_all_bytes(self):
        plan = self.plan()
        with self.assertRaises((FileNotFoundError, importer.ImportGateError)):
            importer.apply_import(plan, winner_receipt=self.destination / "missing")
        self.assertFalse((self.destination / "src").exists())
        receipt = self.winner_receipt()
        applied = importer.apply_import(plan, winner_receipt=receipt)
        self.assertEqual(applied["file_count"], 24)
        for name, data in self.contents.items():
            self.assertEqual((self.destination / name).read_bytes(), data)
        self.assertEqual((self.destination / "scenarios/company_world_v1/NUA-BENCH-LICENSE").read_bytes(),
                         self.contents["scenarios/company_world_v1/NUA-BENCH-LICENSE"])

    def test_inventory_document_has_exactly_pinned_paths(self):
        actual = importer.inventory_from_doc(importer.INVENTORY_DOC)
        self.assertEqual(set(actual), importer.PINNED_PATHS)


if __name__ == "__main__":
    unittest.main()
