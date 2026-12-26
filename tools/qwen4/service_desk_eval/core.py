"""Shared evidence and tool contracts for frozen evaluations."""
from __future__ import annotations

from dataclasses import dataclass

from hashlib import sha256

import json

from pathlib import Path

import re

from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[3]

def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":"))

def digest(value: Any) -> str:
    return sha256(_json(value).encode("utf-8")).hexdigest()

def file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()

def _object(text: str, keys: set[str]) -> dict:
    if not isinstance(text, str) or len(text) > 8000:
        raise ValueError("Model reply is missing or too long")
    value = json.loads(text)
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError("Model reply differs from the JSON action contract")
    return value

def agent_action(text: str, game_tools: set[str]) -> dict:
    value = _object(text, {"action", "arguments"})
    if not isinstance(value["action"], str) or not isinstance(value["arguments"], dict):
        raise ValueError("Invalid agent evaluation action")
    if value["action"] == "send_service_desk_message":
        args = value["arguments"]
        if (set(args) != {"message"} or not isinstance(args["message"], str)
                or not 0 < len(args["message"].strip()) <= 500):
            raise ValueError("Invalid fictional desk message")
    elif value["action"] == "finish":
        if value["arguments"]:
            raise ValueError("Finish takes no arguments")
    elif value["action"] not in game_tools:
        raise ValueError("Unknown evaluation tool")
    return value

@dataclass
class ModelReply:
    text: str
    metadata: dict
