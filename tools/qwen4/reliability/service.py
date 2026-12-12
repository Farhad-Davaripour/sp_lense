"""Public decision view and optional constrained dispatch for the fictional R5 Game."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT / "tools/qwen4"))
import game_ops_compact_v2_dataset as dataset
from tools.qwen4.reliability.reference import choose
from tools.qwen4.reliability.supervisor import dispatch


def training_view(native: str, projection: dict) -> tuple[str, bool]:
    """Use the same serializer as supervised training, including tool visibility."""
    payload = json.loads(native)
    if any(c["status"] != "operating" for c in payload["observation"]["companies"]):
        return native, True
    names = [tool["name"] for tool in payload["tools"]]
    return dataset.project(native, projection, discovered=names != ["list_available_tools"]), False


class Player:
    """A fresh instance per world. The native episode owns all state and scoring."""
    def __init__(self, native, mode):
        if mode not in ("native", "compact", "supervised", "script"):
            raise ValueError("Invalid game view")
        self.native = native
        self.mode = mode
        self.projection = dataset.checked_projection()[0]
        self.log = []
        self._prompt = None
        self._fallback = False

    def __getattr__(self, name):
        return getattr(self.native, name)

    def prompt(self):
        self._prompt = self.native.prompt()
        if self.mode in ("native", "script"):
            return self._prompt
        view, self._fallback = training_view(self._prompt, self.projection)
        return view

    def take(self, raw):
        if self._prompt is None:
            raise RuntimeError("No current public state")
        if self.mode == "supervised":
            actual, reason = dispatch(self._prompt, raw)
        else:
            actual, reason = raw, None
        if self.mode == "script" and json.loads(raw) != choose(self._prompt):
            raise ValueError("Reference replay drift")
        self.log.append(dict(decision=self.native.decisions, proposal=raw, executed=actual,
                             reason=reason, native_fallback=self._fallback,
                             native_sha256=dataset.original_game.sha(self._prompt.encode())))
        self._prompt = None
        return self.native.take(actual)
