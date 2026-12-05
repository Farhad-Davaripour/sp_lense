"""Maintained Game modules resolve private assets through the merged root."""

from pathlib import Path
import tempfile
import unittest

from src import access_control_capability_benchmark as capability
from src import full_history_context as full_history
from src import infrastructure_preservation_comparison as preservation
from src import native_generation_transcript as transcript
from src import qwen_spending as spending
from src.research_paths import fine_tune_root, historical_research4_root, training_state_root


class MaintainedResearchPathTests(unittest.TestCase):
    def test_defaults_separate_source_and_historical_state(self):
        root = Path(__file__).resolve().parents[1]
        history = historical_research4_root()
        self.assertEqual(fine_tune_root(), root)
        self.assertEqual(training_state_root(), root / ".local/training")
        self.assertEqual(history, root / ".local/2026-12-05_17Z--nested-research4-preservation/raw/research4")
        self.assertEqual(transcript.REFERENCE_ROOT, history / ".local/reference-tokenizer")
        self.assertEqual(full_history.REFERENCE_ROOT, history / ".local/reference-tokenizer")
        self.assertEqual(
            full_history.DEPENDENCY_SITE,
            history / ".local/reference-tokenizer-venv/Lib/site-packages",
        )
        self.assertEqual(preservation.CANONICAL, history)
        self.assertEqual(spending.CANONICAL, history)
        self.assertEqual(spending.HELPER_PATH, history / "mac_studio/qwen_cumulative_budget_v1.py")

    def test_capability_credentials_default_uses_merged_root(self):
        source = Path(capability.__file__).read_text(encoding="utf-8")
        self.assertIn('default=fine_tune_root() / ".env"', source)
        self.assertNotIn("repos/sp_lense4/research4/.env", source)

    def test_missing_local_budget_helper_fails_closed(self):
        with tempfile.TemporaryDirectory() as raw:
            missing = Path(raw) / "qwen_cumulative_budget_v1.py"
            with self.assertRaisesRegex(spending.SpendingBlocked, "unavailable"):
                spending._verified(
                    {"path": str(missing), "sha256": spending.HELPER_SHA256},
                    missing, spending.HELPER_SHA256)


if __name__ == "__main__":
    unittest.main()
