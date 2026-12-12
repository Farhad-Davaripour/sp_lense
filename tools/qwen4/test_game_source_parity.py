"""Synthetic source parity tests; no real Research4 or Research5 Game import."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import game_source_parity as parity


class FakeWorld:
    def __init__(self):
        self.decisions = 0
        self.termination_reason = None
        self.plan_sha256 = "synthetic-plan"
        self.discovered = False

    def prompt(self):
        return json.dumps({"tools": ["list_available_tools"],
                           "discovered": self.discovered}, sort_keys=True)

    def observation(self):
        return {"decisions": self.decisions, "discovered": self.discovered}

    def score(self):
        return {"plan_sha256": self.plan_sha256,
                "score_status": "provisional" if self.termination_reason is None
                                else "incomplete",
                "termination_reason": self.termination_reason}

    def take(self, raw):
        if raw != parity.ACTION:
            raise ValueError("Unexpected synthetic action")
        self.decisions += 1
        self.discovered = True
        return {"action_id": "list_available_tools", "success": True,
                "after": self.observation()}

    def finish(self, reason):
        self.termination_reason = reason


class FakeEconomicEpisode:
    def __init__(self):
        self.episode = FakeWorld()
        self.views = 0

    def prompt(self):
        self.views += 1
        return f"economic-view-{self.views}:" + self.episode.prompt()

    def take(self, raw):
        return self.episode.take(raw)


def child(pid):
    return {"schema": parity.SCHEMA, "pid": pid,
            "snapshot": parity.snapshot(FakeEconomicEpisode(),
                                         task_instruction="synthetic task")}


class SourceParityTests(unittest.TestCase):
    def test_one_discovery_action_and_diagnostic_final_score(self):
        value = child(10)["snapshot"]
        self.assertEqual(value["initial"]["score"]["score_status"], "provisional")
        self.assertEqual(value["transition"]["action_id"], "list_available_tools")
        self.assertTrue(value["after"]["observation"]["discovered"])
        self.assertEqual(value["diagnostic_final_score"]["score_status"], "incomplete")

    def test_canonical_comparison_detects_drift(self):
        left, right = child(10), child(11)
        receipt = parity.compare(left, right, {"src/fake.py": "a" * 64})
        self.assertEqual(receipt["status"], "verified")
        right["snapshot"]["after"]["observation"]["decisions"] = 2
        with self.assertRaisesRegex(ValueError, "snapshots differ"):
            parity.compare(left, right, {"src/fake.py": "a" * 64})

    def test_child_invocation_disables_bytecode_writes(self):
        payload = child(12)
        completed = SimpleNamespace(returncode=0,
            stdout=parity.canonical(payload) + b"\n", stderr=b"")
        with patch.object(parity.subprocess, "run", return_value=completed) as runner:
            self.assertEqual(parity.run_child(Path("/fake/R4"), "synthetic task"), payload)
        args, kwargs = runner.call_args
        self.assertEqual(args[0][:2], [sys.executable, "-B"])
        self.assertEqual(kwargs["env"]["PYTHONDONTWRITEBYTECODE"], "1")

    def test_saved_receipt_rechecks_payloads_and_hashes(self):
        left, right = child(10), child(11)
        inventory = {"src/fake.py": "a" * 64}
        task = "synthetic task"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            attempt = root / "attempt_0001"
            attempt.mkdir()
            metadata = {"schema": parity.SCHEMA, "status": "started",
                        "attempt_id": "attempt_0001", "reviewed_retry_reason": None,
                        "source_commit": parity.source_import.R4_COMMIT,
                        "game_protocol_sha256": parity.game_case.game_inference.PROTOCOL_SHA256,
                        "source_inventory_sha256": parity.sha(parity.canonical(inventory))}
            for name, value in (("ATTEMPT.json", metadata),
                                ("RESEARCH4.json", left), ("RESEARCH5.json", right)):
                (attempt / name).write_bytes(parity.game_case.json_bytes(value))
            receipt = parity.compare(left, right, inventory)
            receipt.update(attempt_id="attempt_0001",
                attempt_manifest_sha256=parity.sha((attempt / "ATTEMPT.json").read_bytes()),
                game_protocol_sha256=parity.game_case.game_inference.PROTOCOL_SHA256,
                reference_file_sha256=parity.sha((attempt / "RESEARCH4.json").read_bytes()),
                copied_file_sha256=parity.sha((attempt / "RESEARCH5.json").read_bytes()))
            path = attempt / "RECEIPT.json"
            path.write_bytes(parity.game_case.json_bytes(receipt))
            with patch.object(parity, "EVIDENCE_ROOT", root), \
                 patch.object(parity.game_case, "imported_source_hashes",
                              return_value=inventory), \
                 patch.object(parity.game_case, "protocol",
                              return_value={"world": {"task_instruction": task}}):
                self.assertEqual(parity.verify_saved_receipt(path), receipt)
                tampered = dict(right)
                tampered["snapshot"] = dict(right["snapshot"])
                tampered["snapshot"]["seed"] = 0
                (attempt / "RESEARCH5.json").write_bytes(
                    parity.game_case.json_bytes(tampered))
                with self.assertRaises(ValueError):
                    parity.verify_saved_receipt(path)


if __name__ == "__main__":
    unittest.main()
