"""CPU checks of the real rollout archive and a stub for route capture only."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import collector
import common
import reconstruct
import test_collector as fixtures
import trainer
import worker
from test_seed_fixture import seeded


class ReconstructionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        location = patch.object(common, "RUN", root)
        location.start()
        self.addCleanup(location.stop)
        self.enterContext(seeded())
        self.cfg = common.cfg_for_day(fixtures.DAY)
        self.cfg.update(pairs_per_dispatch=2, turns_per_member=8, diagnostic=True)
        self.entries = worker.entries(root, self.cfg, 2)
        self.engine = SimpleNamespace(cfg=self.cfg)
        self.captures, self.original = [], {}
        self.script = fixtures.CollectorTests()
        self.script.requests = []
        for stub in (patch.object(collector, "_tokenizer", return_value=fixtures.Tokenizer()),
                     patch.dict(sys.modules, {"routing": SimpleNamespace(record_one=self.capture)})):
            stub.start()
            self.addCleanup(stub.stop)

    def simulate(self, tied=False):
        d, r, a = fixtures.DISCOVER, fixtures.RELEASE, fixtures.ADVANCE
        # The second pair can have equal rewards and still participate in the
        # original batches. Its members are never gradient targets in that case.
        if tied:
            actions = [[d] * 4, [r, a, a, a], [r, a, a], [r, r]]
        else:
            actions = [[d] * 4, [r, a, a, r], [r, a], [r]]

        def infer(requests):
            i = len(self.original)
            self.original[i] = requests
            self.script.actions = iter(actions[i])
            return [self.script.generate(m, seed) for m, seed in requests]

        self.summaries = collector.collect_many(self.entries, self.cfg, infer, lambda: None)

    def capture(self, engine, requests, recorded, target, path):
        self.assertIs(engine, self.engine)
        step = recorded[target]["turn_index"]
        self.assertEqual(requests, self.original[step])
        self.assertEqual([r["rng_seed"] for r in recorded], [seed for _, seed in requests])
        self.assertTrue(all(r["turn_index"] == step for r in recorded))
        case = recorded[target]["case_id"].split("/")
        self.assertEqual(path.parent.name, case[1])
        self.assertEqual(path.suffix, ".npz")
        label = (case[1], int(case[2]), step)
        self.assertNotIn(label, self.captures)
        self.captures.append(label)
        with path.open("xb") as stream:
            stream.write(common.digest(label).encode())

    def record(self):
        reconstruct.record(self.entries, self.summaries, self.cfg, self.engine, lambda: None)

    def test_exact_peer_order_and_assignment_across_variable_lengths(self):
        self.simulate()
        self.record()
        expected = set()
        for path, gid, _ in self.entries:
            group = collector.verified_group(path, self.cfg)
            draws = trainer.selected_draws([group], self.cfg)
            for _, meta in draws:
                expected.add((gid, meta["member"], meta["turn"]))
            reconstruct.attach(path, group, self.cfg)
            for i, member in enumerate(group["members"]):
                for step, turn in enumerate(member["turns"]):
                    key = gid, i, step
                    if key in expected:
                        trace = turn["_routing"]
                        self.assertEqual(trace["sha256"], common.sha(Path(trace["path"])))
                        self.assertEqual(Path(trace["path"]).read_text(), common.digest(key))
                    else:
                        self.assertNotIn("_routing", turn)
            manifest = (path / "ROUTES.json").read_text()
            for private in ("prompt_ids", "generated_token_ids", "messages", "logprobs", "action_text"):
                self.assertNotIn(private, manifest)
        self.assertEqual(set(self.captures), expected)
        self.assertEqual({len(self.original[step]) for _, _, step in expected}, {4, 2, 1})
        self.assertLess(len(expected), 4 * self.cfg["turns_per_member"])
        with self.assertRaisesRegex(ValueError, "Existing"):
            self.record()

    def test_excluded_peer_stays_in_batch_but_gets_no_route(self):
        self.simulate(tied=True)
        self.record()
        target, excluded = [entry[0] for entry in self.entries]
        self.assertTrue(self.captures)
        self.assertTrue(all(gid == target.name for gid, _, _ in self.captures))
        self.assertFalse((excluded / "ROUTES.json").exists())
        self.assertFalse(list(excluded.glob("*.npz")))
        group = collector.verified_group(target, self.cfg)
        reconstruct.attach(target, group, self.cfg)
        group = collector.verified_group(target, self.cfg)
        with collector._event_path(excluded, 1).open("ab") as stream:
            stream.write(b" ")
        with self.assertRaises(ValueError):
            reconstruct.attach(target, group, self.cfg)

    def test_bad_order_or_changed_summary_aborts_before_capture(self):
        self.simulate()
        with self.assertRaisesRegex(ValueError, "order"):
            reconstruct.record(self.entries[::-1], self.summaries[::-1], self.cfg, self.engine, lambda: None)
        self.summaries[1]["eligible"] = False
        with self.assertRaisesRegex(ValueError, "summary"):
            self.record()
        self.assertEqual(self.captures, [])

    def test_changed_trace_or_selection_never_partially_attaches(self):
        self.simulate()
        self.record()
        folder = self.entries[0][0]
        group = collector.verified_group(folder, self.cfg)
        path = folder / "ROUTES.json"
        original = path.read_bytes()
        wrong = json.loads(original)
        wrong["draws"].pop()
        path.write_text(json.dumps(wrong))
        with self.assertRaisesRegex(ValueError, "manifest"):
            reconstruct.attach(folder, group, self.cfg)
        path.write_bytes(original)
        trace = folder / wrong["traces"][-1]["name"]
        trace.write_bytes(b"replaced")
        with self.assertRaisesRegex(ValueError, "manifest"):
            reconstruct.attach(folder, group, self.cfg)
        self.assertFalse(any("_routing" in t for m in group["members"] for t in m["turns"]))


if __name__ == "__main__":
    unittest.main()
