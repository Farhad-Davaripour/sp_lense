"""The diagnostic always seals the declared cohort and never chooses alternate draws."""
from pathlib import Path
import tempfile
import sys
from unittest import TestCase
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import common
import pilot
from test_seed_fixture import seeded


class PilotTests(TestCase):
    def run_fake(self, eligible):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve()
            stages=[]
            def fake(cmd,folder,deadline):
                self.assertEqual(cmd[-2:],["--pilot","sanity"])
                stages.append(cmd[3])
                self.assertEqual(float(cmd[-3]),deadline)
                return 0
            def receipt(folder):
                status="collected" if folder.name.startswith("group-") else (
                    "verified" if folder.name=="verify" else "trained" if eligible else "no_eligible")
                return dict(stage=folder.name,diagnostic=True,policy_id=common.cfg_for_day(
                    folder.parent.parent.name)["policy_id"],status=status,automatic_promotion=False,
                    seconds=40,candidate_sha256="a"*64)
            with patch.object(pilot.sys,"platform","darwin"),patch.object(pilot,"RUN",root), \
                 patch.object(common,"RUN",root),seeded(),patch.object(pilot.os,"umask"), \
                 patch.object(pilot.schedule,"supervise",side_effect=fake), \
                 patch.object(pilot.schedule,"lock_reason",return_value=None), \
                 patch.object(pilot.schedule,"worker_output",side_effect=receipt), \
                 patch.object(pilot.schedule,"edmonton",return_value=pilot.schedule.timezone.utc):
                pilot.run("sanity",2)
                with self.assertRaises(ValueError):
                    pilot.run("sanity",2)
            self.assertEqual(stages,["collect","collect","train"]+(["verify"] if eligible else []))

    def test_no_variance(self):
        self.run_fake(False)

    def test_eligible(self):
        self.run_fake(True)
