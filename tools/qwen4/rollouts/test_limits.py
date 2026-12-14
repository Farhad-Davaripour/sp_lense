"""Offline policy and controller boundary checks."""
from pathlib import Path
import subprocess
from datetime import datetime,timezone
import sys
from unittest import TestCase
from unittest.mock import Mock, patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import common
import worker
import schedule


class LimitChecks(TestCase):
    def test_abt_boundaries_in_utc_even_with_stale_tzdata(self):
        with patch.object(schedule,"ZoneInfo",side_effect=AssertionError("Stale database")):
            dawn=datetime(2026,12,14,13,tzinfo=timezone.utc)
            night=datetime(2026,12,15,4,tzinfo=timezone.utc)
            next_day=datetime(2026,12,15,13,tzinfo=timezone.utc)
            self.assertEqual(schedule.window(dawn.timestamp()),("2026-12-14",True,night.timestamp()))
            self.assertEqual(schedule.window(night.timestamp()),("2026-12-14",False,next_day.timestamp()))

    def test_only_ps_timeouts_are_retried(self):
        timeout = subprocess.TimeoutExpired(["ps","-axo"],10)
        with patch.object(common.time,"sleep"):
            ok=Mock(side_effect=[timeout,"ok"])
            self.assertEqual(common.process_check(ok),"ok")
            failed=Mock(side_effect=timeout)
            with self.assertRaises(subprocess.TimeoutExpired):
                common.process_check(failed)
            self.assertEqual(failed.call_count,3)
            for exc in (subprocess.TimeoutExpired(["other"],10),ValueError("busy")):
                fn=Mock(side_effect=exc)
                with self.assertRaises(type(exc)):
                    common.process_check(fn)
                self.assertEqual(fn.call_count,1)

    def test_dispatches_cover_independent_train_worlds(self):
        cfg=common.cfg_for_day("2026-12-14")
        for pairs in (1,2,4,8):
            cfg.update(pairs_per_dispatch=pairs,max_groups=16//pairs)
            all_entries=[r for i in range(1,cfg["max_groups"]+1)
                         for r in worker.entries(Path("irrelevant"), cfg, i)]
            self.assertEqual(len(all_entries),16)
            self.assertEqual(len({r[2] for r in all_entries}),16)
            self.assertEqual([r[1] for r in all_entries],
                             [cfg["day"] + f"_{i:04d}" for i in range(1,17)])
            with self.assertRaises(ValueError):
                worker.entries(Path("irrelevant"),cfg,cfg["max_groups"]+1)
