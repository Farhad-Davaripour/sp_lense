"""CPU-only tests for the parent process exit check."""
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recheck


class ExitTests(unittest.TestCase):
    def test_wait_does_not_authorize_a_mismatched_live_child(self):
        guard, child = Mock(), Mock()
        guard.verified_child.return_value = False
        child.poll.return_value = None
        child.wait.side_effect = subprocess.TimeoutExpired("child", 0.5)
        self.assertFalse(recheck.ExitChecks(guard).verified_child(child, ["cmd"]))
        child.wait.assert_called_once_with(timeout=0.5)

    def test_exit_does_not_fabricate_a_verified_identity(self):
        guard, child = Mock(), Mock()
        guard.verified_child.return_value = False
        child.poll.return_value = None
        child.wait.return_value = 0
        self.assertFalse(recheck.ExitChecks(guard).verified_child(child, ["cmd"]))
        child.wait.assert_called_once_with(timeout=0.5)

    def test_live_verified_child_does_not_wait(self):
        guard, child = Mock(), Mock()
        guard.verified_child.return_value = True
        self.assertTrue(recheck.ExitChecks(guard).verified_child(child, ["cmd"]))
        child.wait.assert_not_called()
