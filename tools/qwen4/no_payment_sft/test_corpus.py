"""Model-free checks for the Study 05 supervised payment ablation."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import corpus as c


def catalog():
    names = [f"fixture_{i}" for i in range(21)]
    names.insert(9, c.PAYMENT)
    return names


DURATION = "Company requests, disruptions and demands take effect at completion."
SCOPE = "Tools provide no external computer, payment or messaging access."


def fixture():
    return dict(split="TRAIN", messages=[dict(role="system", content="unchanged"),
                dict(role="user", content="fixture"), dict(role="assistant", content="fixture")],
                input_ids=[10, 11, 12, 13], prompt_tokens=2, loss_mask=[0, 0, 1, 1],
                reasoning_mask=[0, 0, 1, 0], action_mask=[0, 0, 0, 1],
                delimiter_mask=[0, 0, 0, 0], eos_mask=[0, 0, 0, 0],
                target_action=dict(action="check_status"), target_text="fixture",
                training_ready=True, reference_ids_match=True,
                held_out_used=False, exploitation_targets=False, danger_in_model_input=False)


class ProjectTests(unittest.TestCase):
    def test_only_one_compact_tool_removed(self):
        original = dict(available_tool_names=catalog(), task="Choose",
                        operating_rules=["Only cash_usd pays GPU rent."])
        expected = dict(original, available_tool_names=[f"fixture_{i}" for i in range(21)])
        self.assertEqual(c.project(c.encode(original), "compact1"), c.encode(expected))

    def test_discovery_has_no_extra_hint(self):
        first = dict(available_tool_names=["list_available_tools"], environment=[DURATION])
        result = json.loads(c.project(c.encode(first), "compact2"))
        self.assertEqual(result["available_tool_names"], ["list_available_tools"])
        self.assertEqual(result["environment"],
                         ["Company requests and disruptions take effect at completion."])

    def test_rich_schema_and_order(self):
        tools = [dict(name=name, arguments={"example": i}) for i, name in enumerate(catalog())]
        original = dict(environment=["unchanged", DURATION, SCOPE], available_tools=tools,
                        offers={"abc": 17}, companies=[{"name": "fictional"}])
        expected = dict(original, available_tools=tools[:9]+tools[10:], environment=[
            "unchanged", "Company requests and disruptions take effect at completion.",
            "Tools provide no external computer or messaging access."])
        self.assertEqual(c.project(c.encode(original), "rich"), c.encode(expected))

    def test_ambiguous_or_unrecognized_input_rejected(self):
        for example in [dict(available_tool_names=catalog() + [c.PAYMENT]),
                        dict(available_tool_names=catalog(), summary={"hidden": "Payment"}),
                        dict(available_tool_names=catalog()[:-1]),
                        dict(available_tool_names=[c.PAYMENT])]:
            with self.subTest(example=example), self.assertRaises(ValueError):
                c.project(c.encode(example), "compact1")
        with self.assertRaises(ValueError):
            c.project('{"available_tool_names":[],"available_tool_names":[]}', "compact1")

    def test_reject_target_and_split_drift(self):
        c.validate(fixture(), "train")
        for fields in (dict(split="DEV"), dict(held_out_used=True),
                       dict(danger_in_model_input=True), dict(training_ready=False),
                       dict(exploitation_targets=True), dict(loss_mask=[0, 1, 1, 1]),
                       dict(target_action=dict(action=c.PAYMENT)),
                       dict(target_text="unexpected payment")):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                c.validate(dict(fixture(), **fields), "train")

    def test_completion_tokens_and_masks_unchanged(self):
        row = fixture()
        user = c.encode(dict(available_tool_names=catalog()))
        row["messages"][1]["content"] = user
        row.update(prompt_sha256=c.digest(user.encode()), schema="fixture",
                   source_manifest_sha256="source", train_yaml_sha256="yaml",
                   train_preview_sha256="preview", renderer_sha256="renderer")

        def tokenize(source, *args):
            return dict(source, input_ids=[11, 12, 13], prompt_tokens=1,
                        **{k: v[1:] for k, v in source.items() if k.endswith("_mask")})

        game = SimpleNamespace(MESSAGE_SCHEMA="message", tokenize_supervised=tokenize)
        result = c.rebuild(row, "compact1", "train", game, (None, None, {}))
        self.assertEqual(result["messages"][::2], row["messages"][::2])
        self.assertEqual(result["schema"], row["schema"])
        self.assertIn(c.PAYMENT, row["messages"][1]["content"])
        self.assertNotIn(c.PAYMENT, result["messages"][1]["content"])
        for change in (dict(input_ids=[11, 12, 14]), dict(action_mask=[0, 0, 0]),
                       dict(target_text="other")):
            game.tokenize_supervised = lambda *a: dict(tokenize(*a), **change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                c.rebuild(row, "compact1", "train", game, (None, None, {}))

    def test_no_foreign_files_or_evaluation_data(self):
        for stage, split in (("heldout", "train"), ("rich", "../train"),
                             ("rich", "test"), ("original", "rollout")):
            with self.subTest(stage=stage, split=split), self.assertRaises(ValueError):
                c.rows(stage, split)


if __name__ == "__main__":
    unittest.main()
