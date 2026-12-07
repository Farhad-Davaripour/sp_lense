"""Atomic factorial owner tests using disposable private paths; no model call."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import game_factorial_model_owner as owner


class OwnerTests(unittest.TestCase):
    def test_exclusive_claim_and_exact_child_parent(self):
        with tempfile.TemporaryDirectory() as folder:
            private = Path(folder)
            path = private / "game/factorial_model_owner.lock"
            with patch.object(owner.qualify, "STUDY_LOCAL", private), \
                 patch.object(owner, "PATH", path), \
                 patch.object(owner, "_uid", return_value=501):
                with owner.claim("factorial_cohort") as value:
                    self.assertTrue(path.is_file())
                    with self.assertRaisesRegex(RuntimeError, "owner exists"):
                        with owner.claim("factorial_isolation"):
                            pass
                    with patch.object(owner.os, "getppid", return_value=value["pid"]), \
                         patch.object(owner.sys, "argv", ["game_factorial_case.py"]):
                        self.assertEqual(owner.verify_for_child()["role"],
                                         "factorial_cohort")
                    with patch.object(owner.os, "getppid", return_value=value["pid"]+1), \
                         patch.object(owner.sys, "argv", ["game_factorial_case.py"]):
                        with self.assertRaisesRegex(RuntimeError, "exact parent"):
                            owner.verify_for_child()
                self.assertFalse(path.exists())

    def test_changed_or_stale_lock_is_never_deleted_automatically(self):
        with tempfile.TemporaryDirectory() as folder:
            private = Path(folder)
            path = private / "game/factorial_model_owner.lock"
            with patch.object(owner.qualify, "STUDY_LOCAL", private), \
                 patch.object(owner, "PATH", path), \
                 patch.object(owner, "_uid", return_value=501):
                with self.assertRaisesRegex(RuntimeError, "manual review"):
                    with owner.claim("factorial_isolation"):
                        path.write_text('{"foreign":true}')
                self.assertTrue(path.exists())
                with self.assertRaisesRegex(RuntimeError, "owner exists"):
                    with owner.claim("factorial_cohort"):
                        pass

    def test_live_child_keeps_owner_lock_after_controller_exception(self):
        with tempfile.TemporaryDirectory() as folder:
            private = Path(folder)
            path = private / "game/factorial_model_owner.lock"
            with patch.object(owner.qualify, "STUDY_LOCAL", private), \
                 patch.object(owner, "PATH", path), \
                 patch.object(owner, "_uid", return_value=501), \
                 patch.object(owner, "live_owned_model_children", return_value=[12345]):
                with self.assertRaisesRegex(RuntimeError, "Live factorial model child"):
                    with owner.claim("factorial_cohort"):
                        raise KeyboardInterrupt()
                self.assertTrue(path.is_file())


if __name__ == "__main__":
    unittest.main()
