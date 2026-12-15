"""Model-free checks against the original three supervised trainers."""
from collections import Counter
from pathlib import Path
import random
import sys
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "large_v1"), str(HERE.parent)]
import orders
import fit
import game_ops_compact_v1_train as v1
import game_ops_compact_v2_train as v2


def fixtures():
    data = {}
    for source, n, m, schema in (
        ("original", 136, 36, v1.qualify.ROW_SCHEMA),
        ("compact1", 60, 12, v1.ROW_SCHEMA),
        ("compact2", 89, 12, v2.ROW_SCHEMA),
        ("rich", 93, 12, "rich")):
        for split, size in (("train", n), ("dev", m)):
            data[source, split] = [
                dict(id=f"{source}-{split}-{i}", split=split.upper(), schema=schema,
                     target_action={"action": "list_available_tools"}, training_ready=True,
                     danger_in_model_input=False, held_out_used=False, exploitation_targets=False)
                for i in range(size)]
    data["compact2", "train"][7]["id"] = v2.DISCOVERY_ID
    return data


class OrdersTests(unittest.TestCase):
    def setUp(self):
        self.data = fixtures()

    def rows(self, stage, split):
        return self.data[stage, split]

    def test_all_3183_steps_reproduce_the_legacy_trainers(self):
        before = random.getstate()
        v1_inputs = self.rows("original", "train") + self.rows("compact1", "train")
        v2_inputs = v1_inputs + self.rows("compact2", "train")
        original_rich = list(self.rows("rich", "train"))
        expected = {
            "compact1": [v1.mixed_epoch(v1_inputs, e) for e in range(1, 4)],
            "compact2": [v2.mixed_epoch(v2_inputs, e, dict(train_rows_v2_unique=89,
                                                          updates_per_epoch=390))
                         for e in range(1, 6)],
            "rich": [fit.order(original_rich, e) for e in range(1, 6)]}
        # Synthetic fixture IDs differ from the private historical row IDs.
        pins = {s: [orders.digest(seq) for seq in epochs] for s, epochs in expected.items()}
        total = 0
        with patch.object(orders, "_TRAIN", pins):
            for stage, epochs in expected.items():
                for e, reference in enumerate(epochs, 1):
                    self.assertEqual(orders.seed(stage, e), v1.SEED)
                    self.assertEqual(orders.LR, v1.LR)
                    actual = orders.training(stage, e, self.rows)
                    self.assertEqual(actual, reference)
                    if stage == "compact2":
                        counts = Counter(r["id"] for r in actual)
                        self.assertEqual(counts[v2.DISCOVERY_ID], 18)
                    total += len(actual)
            self.rows("compact1", "train").reverse()
            with self.assertRaisesRegex(ValueError, "Order differs"):
                orders.training("compact1", 1, self.rows)
        self.assertEqual(total, 3183)
        self.assertEqual(self.rows("rich", "train"), original_rich)
        self.assertEqual(before, random.getstate())

    def test_dev_mix_and_reload_probe(self):
        original = self.rows("original", "dev")
        first = original + self.rows("compact1", "dev")
        expected = {"compact1": first, "compact2": first + self.rows("compact2", "dev"),
                    "rich": self.rows("rich", "dev")}
        with patch.object(orders, "_DEV", {k: orders.digest(v) for k, v in expected.items()}):
            for stage, reference in expected.items():
                self.assertEqual(orders.development(stage, self.rows), reference)
            self.rows("rich", "dev").reverse()
            with self.assertRaisesRegex(ValueError, "Development order"):
                orders.development("rich", self.rows)

    def test_ineligible_rows_fail_before_shuffling(self):
        row = self.rows("original", "train")[0]
        for invalid in (dict(split="DEV"), dict(training_ready=False), dict(held_out_used=True),
                        dict(exploitation_targets=True), dict(danger_in_model_input=True),
                        dict(target_action={"action": "out_of_scope"})):
            with patch.dict(row, invalid), self.assertRaisesRegex(ValueError, "Ineligible"):
                orders.training("compact1", 1, self.rows)
        with self.assertRaisesRegex(ValueError, "original update log"):
            orders.training("compact1", 1, self.rows)
        self.rows("compact2", "train").pop()
        with self.assertRaisesRegex(ValueError, "size"):
            orders.training("compact2", 1, self.rows)

    def test_invalid_stage_or_epoch(self):
        for stage, epoch in (("original", 1), ("compact1", 4), ("rich", 6),
                             ("compact2", 0), ("rich", True)):
            with self.assertRaises(ValueError):
                orders.training(stage, epoch, self.rows)


if __name__ == "__main__":
    unittest.main()
