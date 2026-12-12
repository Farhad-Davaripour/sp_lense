"""CPU-only reviewed retry and exact watchdog signature gates."""
import ast
import inspect
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import game_memory_watchdog as watchdog
import game_ops_compact_v1_eval_cohort as cohort
import game_ops_compact_v1_eval_isolation as isolation
import game_ops_compact_v1_eval_protocol as profile
import qualify


def calls(module, function_name):
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    target = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                  and node.name == function_name)
    return [node for node in ast.walk(target) if isinstance(node, ast.Call)]


class IsolationRetryTests(unittest.TestCase):
    def test_both_watchdog_calls_use_exact_supported_keywords(self):
        specs = ((isolation, "run", "launch_guarded_isolation"),
                 (cohort, "execute", "launch_guarded_case"))
        for module, function, name in specs:
            found = [node for node in calls(module, function)
                     if isinstance(node.func, ast.Attribute)
                     and isinstance(node.func.value, ast.Name)
                     and node.func.value.id == "watchdog"
                     and node.func.attr == name]
            self.assertEqual(len(found), 1)
            provided = {item.arg for item in found[0].keywords}
            signature = set(inspect.signature(getattr(watchdog, name)).parameters)
            self.assertTrue(provided <= signature)
            self.assertNotIn("preflight", provided)
            self.assertTrue(any((isinstance(node.func, ast.Name)
                and node.func.id == "_preflight" or
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "_preflight")
                and node.lineno < found[0].lineno
                for node in calls(module, function)))

    def test_first_zero_child_attempt_is_immutable_and_reviewed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            nested = root / "attempt_0001/base_first/attempt_0001"
            nested.mkdir(parents=True)
            first = root / "attempt_0001/ATTEMPT.json"
            value = {"schema": isolation.ATTEMPT_SCHEMA,
                     "status": "started", "profile_id": profile.PROFILE_ID,
                     "protocol_sha256": profile.PROTOCOL_SHA256,
                     "binding_manifest_sha256": "a" * 64}
            first.write_text(json.dumps(value), encoding="utf-8")
            with patch.object(isolation, "ROOT", root), \
                 patch.object(isolation, "FIRST_ATTEMPT_SHA256",
                              qualify.sha256(first)):
                self.assertEqual(isolation.verify_first_failed_attempt(), value)
                (nested / "unexpected_model_output").write_text("x",
                    encoding="utf-8")
                with self.assertRaisesRegex(ValueError,
                                            "changed or had a model child"):
                    isolation.verify_first_failed_attempt()

    def test_retry_requires_exact_reason_and_second_outer_attempt(self):
        with patch.object(isolation.profile, "load", return_value=({}, {}, "")), \
             patch.object(isolation, "verify_first_failed_attempt",
                          return_value={"binding_manifest_sha256": "a" * 64}):
            with self.assertRaisesRegex(ValueError, "reviewed second attempt"):
                isolation.run(Path("unused"), Path("unused"),
                    attempt_id="attempt_0002",
                    first_attempt_sha256=isolation.FIRST_ATTEMPT_SHA256,
                    reviewed_retry_reason="unreviewed")
            with self.assertRaisesRegex(ValueError, "reviewed second attempt"):
                isolation.run(Path("unused"), Path("unused"),
                    attempt_id="attempt_0003",
                    first_attempt_sha256=isolation.FIRST_ATTEMPT_SHA256,
                    reviewed_retry_reason=isolation.REVIEWED_RETRY_REASON)

    def test_saved_receipt_never_accepts_failed_outer_attempt(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            first = root / "attempt_0001/RECEIPT.json"
            first.parent.mkdir()
            first.write_text("{}", encoding="utf-8")
            with patch.object(isolation, "ROOT", root), \
                 patch.object(isolation.profile, "load", return_value=({}, {}, "")), \
                 patch.object(isolation.cohort, "validate_batch",
                              return_value=({}, {})):
                with self.assertRaisesRegex(ValueError,
                                            "receipt path differs"):
                    isolation.verify_saved_receipt(first,
                        binding_dir=root)


if __name__ == "__main__":
    unittest.main()
