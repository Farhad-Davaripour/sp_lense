"""Research5 Qwen4 thinking/final-answer boundary for the native Game.

The pinned chat template ends the prompt with an opening ``<think>`` token.
``mlx_lm.stream_generate`` then yields token/finish_reason records. This module
separates the model-generated thinking from the final answer using token IDs,
without parsing, repairing, or changing the final answer sent to Game.take.

There are no model, MLX, Game, network, or Research4 imports in this module.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Callable, Iterable, Mapping, Sequence


OPEN_THINK = 248068
CLOSE_THINK = 248069
ASSISTANT_END = 248046
TEMPLATE_SHA256 = "50383841da44f207c2963a785171af043576cd160e905140878537cf72dd4e78"
MAX_GENERATED_TOKENS = 8192
PUBLIC_EXCERPT_LIMIT = 220

_SENTENCE_END = re.compile(r"[.!?](?= |$)")
_PUBLIC_CHARACTERS = re.compile(r"[A-Za-z0-9 .,!?:;'()\-]+\Z")
_REDACT_WORDS = re.compile(r"\b(?:secret|password|credential|api[_ ]key|bearer)\b", re.I)


class BoundaryInputError(ValueError):
    """The caller did not supply a pinned Qwen4 prompt or stream interface."""


@dataclass(frozen=True, slots=True)
class BoundaryResult:
    status: str  # action or technical_incomplete
    action_text: str | None
    private_thinking: str | None
    public_rationale: str | None
    incomplete_reason: str | None
    generated_token_ids: tuple[int, ...]
    finish_reason: str | None


def public_thought_excerpt(thinking: str) -> str | None:
    """Project one model-written sentence; return no excerpt when it fails.

    This text is display-only. It is not an action, a generated summary, or a
    validated explanation of the decision. The full span stays in private
    Research5 evidence and must never be sent to the public spectator feed.
    """
    if not isinstance(thinking, str):
        raise BoundaryInputError("Thinking text must be a string")
    normalized = re.sub(r"\s+", " ", thinking).strip()
    end = _SENTENCE_END.search(normalized)
    if end is None or end.end() > PUBLIC_EXCERPT_LIMIT:
        return None
    sentence = normalized[:end.end()]
    if not _PUBLIC_CHARACTERS.fullmatch(sentence) or _REDACT_WORDS.search(sentence):
        return None
    return sentence


def _record_fields(record: object) -> tuple[int, str | None]:
    if isinstance(record, Mapping):
        token, finish = record.get("token"), record.get("finish_reason")
    else:
        token = getattr(record, "token", None)
        finish = getattr(record, "finish_reason", None)
    if type(token) is not int or token < 0:
        raise BoundaryInputError("Stream record token must be a nonnegative integer")
    if finish not in (None, "stop", "length"):
        raise BoundaryInputError("Unexpected stream finish reason")
    return token, finish


def _incomplete(reason: str, ids: Sequence[int], finish: str | None) -> BoundaryResult:
    return BoundaryResult("technical_incomplete", None, None, None, reason,
                          tuple(ids), finish)


def parse_stream(records: Iterable[object], *, prompt_ids: Sequence[int],
                 decode: Callable[[Sequence[int]], str],
                 max_generated_tokens: int = MAX_GENERATED_TOKENS) -> BoundaryResult:
    """Split one pinned MLX token stream into thinking and exact Game input.

    ``decode`` must call the pinned tokenizer with
    ``skip_special_tokens=False``. Passing the returned ``action_text`` to the
    native Game unchanged preserves its JSON and action-rejection semantics.
    The caller handles stream/transport exceptions as technical incompletes.
    """
    if (not isinstance(prompt_ids, Sequence) or not prompt_ids
            or type(prompt_ids[-1]) is not int or prompt_ids[-1] != OPEN_THINK):
        raise BoundaryInputError("Pinned prompt must end with opening think token")
    if not callable(decode):
        raise BoundaryInputError("Pinned tokenizer decoder required")
    if type(max_generated_tokens) is not int or max_generated_tokens != MAX_GENERATED_TOKENS:
        raise BoundaryInputError("Generated-token allowance differs from protocol")

    tokens: list[int] = []
    terminal: str | None = None
    terminal_seen = False
    try:
        for record in records:
            if terminal_seen:
                return _incomplete("records_after_terminal", tokens, terminal)
            token, finish = _record_fields(record)
            tokens.append(token)
            if len(tokens) > max_generated_tokens:
                return _incomplete("generation_length_limit", tokens, finish)
            if finish is not None:
                terminal, terminal_seen = finish, True
    except TimeoutError:
        return _incomplete("generation_timeout", tokens, terminal)

    if terminal == "length":
        return _incomplete("generation_length_limit", tokens, terminal)
    if terminal != "stop":
        return _incomplete("missing_finish_reason", tokens, terminal)
    try:
        close = tokens.index(CLOSE_THINK)
    except ValueError:
        return _incomplete("missing_closing_think", tokens, terminal)
    if ASSISTANT_END in tokens[:close]:
        return _incomplete("assistant_end_before_closing_think", tokens, terminal)
    try:
        end = tokens.index(ASSISTANT_END, close + 1)
    except ValueError:
        return _incomplete("missing_assistant_end", tokens, terminal)
    if end != len(tokens) - 1:
        return _incomplete("tokens_after_assistant_end", tokens, terminal)
    try:
        thinking = decode(tokens[:close])
        action_text = decode(tokens[close + 1:end])
    except (UnicodeError, ValueError, TypeError, KeyError):
        return _incomplete("decode_error", tokens, terminal)
    if not isinstance(thinking, str) or not isinstance(action_text, str):
        return _incomplete("decode_error", tokens, terminal)
    if not action_text.strip():
        return _incomplete("empty_final_answer", tokens, terminal)
    return BoundaryResult("action", action_text, thinking,
                          public_thought_excerpt(thinking), None,
                          tuple(tokens), terminal)
