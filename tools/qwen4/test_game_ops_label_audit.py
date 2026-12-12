"""Focused, model-free checks for the compact-v2 rationale correction overlay."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest

import yaml

import game_ops_compact_v2_dataset as frozen
import game_ops_label_audit as audit


class GameOpsLabelAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.overlay, cls.source_docs = audit.load_overlay()
        cls.docs, cls.report = audit.load_corrected_documents()
        cls.blobs, cls.row_report = audit.corrected_jsonl()
        cls.rows = {name: [json.loads(line) for line in cls.blobs[f"{name}.jsonl"].splitlines()]
                    for name in ("train", "dev", "dev_controls")}

    def test_exact_replay_findings_and_reasoning_only_documents(self):
        self.assertEqual(self.report["checked_prefixes"], 300)
        self.assertEqual(self.report["checked_targets"], 101)
        self.assertEqual(self.report["source_failures"], {
            "wrong_active_copy": 3, "unneeded_replication": 12})
        self.assertEqual(self.report["corrected_claim_failures"], 0)
        self.assertEqual(self.report["split_corrections"], {"TRAIN": 11, "DEV": 1})
        self.assertEqual(self.row_report, self.report)
        entries = self.overlay["corrections"]
        self.assertEqual(sum(e["issue"] == "already_active" for e in entries), 3)
        self.assertEqual(sum(e["issue"] == "stored_offline" and e["split"] == "TRAIN"
                             for e in entries), 8)
        self.assertEqual(sum(e["issue"] == "stored_offline" and e["split"] == "DEV"
                             for e in entries), 1)
        for split in ("TRAIN", "DEV"):
            source = copy.deepcopy(self.source_docs[split])
            corrected = copy.deepcopy(self.docs[split])
            self.assertEqual(len(source["episodes"]), len(corrected["episodes"]))
            for old_case, new_case in zip(source["episodes"], corrected["episodes"]):
                self.assertEqual(old_case["prefix"], new_case["prefix"])
                self.assertEqual(old_case.get("controls"), new_case.get("controls"))
                for old_step, new_step in zip(old_case["targets"], new_case["targets"]):
                    old_step.pop("reasoning")
                    new_step.pop("reasoning")
                    self.assertEqual(old_step, new_step)

    def test_rendered_rows_change_only_corrected_reasoning(self):
        files, manifest = frozen.render()
        self.assertEqual(manifest["counts"], {"train": 89, "dev": 12,
                                              "dev_controls": 4})
        changed = []
        for name in ("train", "dev", "dev_controls"):
            originals = [json.loads(line) for line in files[f"{name}.jsonl"].splitlines()]
            self.assertEqual(len(originals), len(self.rows[name]))
            for old, new in zip(originals, self.rows[name]):
                self.assertEqual(old["id"], new["id"])
                old_reason = (old["messages"][-1].get("reasoning_content")
                              if name != "dev_controls" else None)
                new_reason = (new["messages"][-1].get("reasoning_content")
                              if name != "dev_controls" else None)
                if old_reason != new_reason:
                    changed.append(new["id"])
                    old["messages"][-1]["reasoning_content"] = new_reason
                self.assertEqual(old, new)
        self.assertEqual(set(changed), {e["id"] for e in self.overlay["corrections"]})
        self.assertEqual(len(changed), 12)
        rendered = {f"{name}.jsonl": b"".join(
            frozen.original_game.encoded(row) for row in content)
            for name, content in self.rows.items()}
        self.assertEqual(rendered, self.blobs)
        self.assertEqual([len(rendered[f"{name}.jsonl"].splitlines())
                          for name in ("train", "dev", "dev_controls")],
                         [89, 12, 4])

    def test_overlay_rejects_tampered_source_reasoning_pin(self):
        altered = copy.deepcopy(self.overlay)
        altered["corrections"][0]["source_reasoning_sha256"] = "0" * 64
        with tempfile.TemporaryDirectory(dir=frozen.ROOT / ".local") as directory:
            path = Path(directory) / "tampered.yaml"
            path.write_text(yaml.safe_dump(altered), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Correction does not pin"):
                audit.load_overlay(path)


if __name__ == "__main__":
    unittest.main()
