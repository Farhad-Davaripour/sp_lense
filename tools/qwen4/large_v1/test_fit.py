"""Model-free safeguards for the larger public-game experiment."""
import hashlib
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fit


class FitTests(unittest.TestCase):
    def test_epoch_boundaries_and_order(self):
        original = list(range(93))
        epochs = [fit.order(original, i) for i in range(1, 6)]
        self.assertTrue(all(sorted(rows) == original for rows in epochs))
        self.assertEqual(len(set(map(tuple, epochs))), 5)
        self.assertEqual(original, list(range(93)))
        self.assertEqual(epochs[0], fit.order(original, 1))
        for invalid in (0, 6):
            with self.assertRaises(ValueError):
                fit.order(original, invalid)

    def test_label_and_mask_are_independent_of_training_ready(self):
        system = fit.baseline.profile()[3]
        msg = {"action": "check_status", "arguments": {}}
        row = dict(input_ids=[7, 8, 9, 10, 11, 12], prompt_tokens=2,
            eos_position=5, target_action=msg, split="TRAIN", training_ready=True,
            reference_ids_match=True, tokenizer_manifest_sha256="hash",
            action_start_token=4, action_end_token_exclusive=6, loss_mask=[0,0,1,1,1,1],
            held_out_used=False, exploitation_targets=False, danger_in_model_input=False,
            prompt_sha256=hashlib.sha256(b"test").hexdigest(),
            messages=[dict(role="system",content=system),dict(role="user",content="test"),
                      dict(role="assistant",content=fit.json.dumps(msg))])
        self.assertEqual(fit.check_row(row,"TRAIN","hash"), (7,8))
        for change in (dict(split="DEV"), dict(held_out_used=True), dict(loss_mask=[1]*6),
                       dict(target_action={"action":"unlisted", "arguments":{}}),
                       dict(prompt_sha256="wrong"), dict(tokenizer_manifest_sha256="wrong")):
            with self.assertRaises(ValueError):
                fit.check_row({**row, **change}, "TRAIN", "hash")

    def test_only_verified_completed_epoch_is_evaluable(self):
        with patch.object(fit,"read",return_value={"profile":"rich"}), \
             patch.object(fit,"checkpoint",return_value={"epoch":2}) as checked:
            self.assertEqual(fit.verified_candidate(2)["epoch"], 2)
            checked.assert_called_once_with("rich",2,True)
            for invalid in (True,0,6):
                with self.assertRaises(ValueError):
                    fit.verified_candidate(invalid)


if __name__ == "__main__":
    unittest.main()
