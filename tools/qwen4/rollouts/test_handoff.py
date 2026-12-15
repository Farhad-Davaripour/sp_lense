"""Fixture-only checks. Never register a real service or open a real checkpoint."""
from contextlib import nullcontext
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import common as c
import handoff as h
from test_seed_fixture import seeded


class HandoffTests(unittest.TestCase):
    def setUp(self):
        root=Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        s=h.schedule
        self.enterContext(patch.object(c,"RUN",root))
        self.enterContext(patch.object(s,"STATE",root/"schedule"))
        s.STATE.mkdir()
        self.enterContext(patch.object(s,"scheduler_lock",return_value=nullcontext(True)))
        self.enterContext(patch.object(s,"competing_workload",return_value=None))
        self.busy=self.enterContext(patch.object(s,"lock_reason",return_value=None))
        self.enterContext(patch.object(h,"check_agent",return_value=root/"test.plist"))
        self.running=self.enterContext(patch.object(h,"running",return_value=True))
        self.call=self.enterContext(patch.object(h.subprocess,"run"))
        self.pin=self.enterContext(seeded(bootstrap=False))
        self.doc=c.SFT/"run_0001/COMPLETE.json"
        self.enterContext(patch.object(h,"AGENTS",root))
        self.enterContext(patch.object(h,"PRIOR",c.sha(self.doc)))
        c.write(h.archive()/"ARMED.json",h.binding())
        (h.archive()/"PREVIOUS.json").write_bytes(self.doc.read_bytes())
        self.enabled=s.STATE/"ENABLED.json"

    def test_wait_for_completion_and_release(self):
        tmp=self.doc.with_suffix(".pending")
        self.doc.rename(tmp)
        self.assertEqual(h.tick(),"waiting_for_supervised_completion")
        tmp.rename(self.doc)
        self.busy.return_value="model_owner"
        self.assertEqual(h.tick(),"waiting_for_device")
        self.assertFalse(self.enabled.exists())
        self.call.assert_not_called()

    def test_manual_stop_persists(self):
        c.write(c.SFT/"STOP.json",{})
        self.assertEqual(h.tick(),"stopped")
        self.assertFalse(self.enabled.exists())

    def test_wrong_runtime_fails_closed(self):
        with patch.object(c,"runtime_id",return_value="other"):
            with self.assertRaisesRegex(ValueError,"runtime"):
                h.tick()
        self.assertFalse(self.enabled.exists())

    def test_unverified_finish_is_not_sufficient(self):
        self.doc.write_text("{}")
        with self.assertRaises((KeyError,ValueError)):
            h.tick()
        self.assertFalse(self.enabled.exists())

    def test_idempotent_after_verified_finish(self):
        self.assertEqual(h.tick(),"enabled")
        self.assertTrue(self.enabled.exists())
        self.assertEqual(h.registry.pointer()["current"],self.pin)
        self.assertEqual(h.tick(),"activated")
        self.assertEqual(c.read(h.archive()/"ACTIVATED.json")["checkpoint"],self.pin)
        self.call.assert_not_called()
