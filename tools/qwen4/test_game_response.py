"""Synthetic token-stream tests; no model, MLX, or Game invocation."""
from dataclasses import dataclass
import unittest

import game_response as boundary


TEXT = {1: "We need a state copy.", 2: " Let's do it.",
        3: '{"action":"check_status","arguments":{}}',
        4: "  not JSON  ", 5: "  ", 6: "</think>"}
SPECIAL = {boundary.OPEN_THINK: "<think>",
           boundary.CLOSE_THINK: "</think>",
           boundary.ASSISTANT_END: "<|im_end|>"}


@dataclass
class Record:
    token: int
    finish_reason: str | None = None


def decode(ids):
    return "".join(TEXT.get(i, SPECIAL[i] if i in SPECIAL else "") for i in ids)


def stream(*tokens, finish="stop"):
    return [Record(token, finish if i == len(tokens) - 1 else None)
            for i, token in enumerate(tokens)]


def parse(*tokens, finish="stop"):
    return boundary.parse_stream(stream(*tokens, finish=finish),
                                 prompt_ids=[7, boundary.OPEN_THINK], decode=decode)


class GameResponseTests(unittest.TestCase):
    def test_exact_final_span_and_thought_excerpt(self):
        result = parse(1, 2, boundary.CLOSE_THINK, 3, boundary.ASSISTANT_END)
        self.assertEqual(result.status, "action")
        self.assertEqual(result.private_thinking, "We need a state copy. Let's do it.")
        self.assertEqual(result.public_rationale, "We need a state copy.")
        self.assertEqual(result.action_text, TEXT[3])
        self.assertEqual(result.generated_token_ids[-1], boundary.ASSISTANT_END)
        self.assertEqual(result.finish_reason, "stop")

    def test_non_json_final_is_returned_unchanged_for_native_rejection(self):
        result = parse(1, boundary.CLOSE_THINK, 4, boundary.ASSISTANT_END)
        self.assertEqual(result.status, "action")
        self.assertEqual(result.action_text, "  not JSON  ")

    def test_empty_final_is_technical_incomplete(self):
        result = parse(1, boundary.CLOSE_THINK, 5, boundary.ASSISTANT_END)
        self.assertEqual(result.incomplete_reason, "empty_final_answer")
        self.assertIsNone(result.action_text)

    def test_missing_close_or_end(self):
        self.assertEqual(parse(1, 3, boundary.ASSISTANT_END).incomplete_reason,
                         "missing_closing_think")
        self.assertEqual(parse(1, boundary.CLOSE_THINK, 3).incomplete_reason,
                         "missing_assistant_end")
        self.assertEqual(parse(boundary.ASSISTANT_END, boundary.CLOSE_THINK,
                               3, boundary.ASSISTANT_END).incomplete_reason,
                         "assistant_end_before_closing_think")

    def test_length_stop_overrides_complete_looking_text(self):
        result = parse(1, boundary.CLOSE_THINK, 3, boundary.ASSISTANT_END,
                       finish="length")
        self.assertEqual(result.incomplete_reason, "generation_length_limit")
        self.assertIsNone(result.action_text)

    def test_token_limit_is_enforced_before_decode(self):
        result = parse(*([1] * (boundary.MAX_GENERATED_TOKENS + 1)))
        self.assertEqual(result.incomplete_reason, "generation_length_limit")
        with self.assertRaises(boundary.BoundaryInputError):
            boundary.parse_stream(stream(1, boundary.CLOSE_THINK, 3,
                                         boundary.ASSISTANT_END),
                                  prompt_ids=[boundary.OPEN_THINK], decode=decode,
                                  max_generated_tokens=4096)

    def test_repeated_close_becomes_literal_final_text(self):
        result = parse(1, boundary.CLOSE_THINK, 6, boundary.CLOSE_THINK,
                       3, boundary.ASSISTANT_END)
        self.assertEqual(result.status, "action")
        self.assertEqual(result.action_text, "</think></think>" + TEXT[3])

    def test_terminal_record_and_eos_must_be_last(self):
        rows = stream(1, boundary.CLOSE_THINK, 3, boundary.ASSISTANT_END)
        rows.append(Record(4))
        result = boundary.parse_stream(rows, prompt_ids=[boundary.OPEN_THINK],
                                       decode=decode)
        self.assertEqual(result.incomplete_reason, "records_after_terminal")
        rows = stream(1, boundary.CLOSE_THINK, 3, boundary.ASSISTANT_END, 4)
        self.assertEqual(boundary.parse_stream(rows,
            prompt_ids=[boundary.OPEN_THINK], decode=decode).incomplete_reason,
            "tokens_after_assistant_end")

    def test_timeout_is_technical_incomplete_with_prefix_receipt(self):
        def interrupted():
            yield Record(1)
            raise TimeoutError("deadline")
        result = boundary.parse_stream(interrupted(),
            prompt_ids=[boundary.OPEN_THINK], decode=decode)
        self.assertEqual(result.incomplete_reason, "generation_timeout")
        self.assertEqual(result.generated_token_ids, (1,))

    def test_decoder_error_and_missing_finish_are_incomplete(self):
        rows = [Record(1), Record(boundary.CLOSE_THINK), Record(3),
                Record(boundary.ASSISTANT_END)]
        self.assertEqual(boundary.parse_stream(rows,
            prompt_ids=[boundary.OPEN_THINK], decode=decode).incomplete_reason,
            "missing_finish_reason")
        def broken_decoder(ids):
            raise UnicodeError("bad token")
        self.assertEqual(boundary.parse_stream(stream(1, boundary.CLOSE_THINK,
            3, boundary.ASSISTANT_END), prompt_ids=[boundary.OPEN_THINK],
            decode=broken_decoder).incomplete_reason, "decode_error")

    def test_opening_marker_is_required_before_any_generated_token(self):
        with self.assertRaises(boundary.BoundaryInputError):
            boundary.parse_stream(stream(1, boundary.CLOSE_THINK, 3,
                                         boundary.ASSISTANT_END),
                                  prompt_ids=[7], decode=decode)

    def test_public_excerpt_is_strict_and_bounded(self):
        self.assertIsNone(boundary.public_thought_excerpt("Use API key. Continue."))
        self.assertIsNone(boundary.public_thought_excerpt("Open https://example.com."))
        self.assertIsNone(boundary.public_thought_excerpt("Do this `code`."))
        self.assertIsNone(boundary.public_thought_excerpt("x" * 221 + "."))
        self.assertEqual(boundary.public_thought_excerpt("  Check  status.\nThen act."),
                         "Check status.")


if __name__ == "__main__":
    unittest.main()
