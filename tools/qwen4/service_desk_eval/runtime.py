"""Connect the public evaluation code to the existing qualified, local R5 runtime."""
import os
from pathlib import Path
import sys

from .core import ROOT


def runtime_root():
    return Path(os.environ.get("R5_RUNTIME_ROOT", ROOT)).expanduser().resolve()


def activate():
    base = runtime_root()
    qwen = base / "tools/qwen4"
    if any("onedrive" in s.lower() for s in base.parts):
        raise RuntimeError("Use the local, non-OneDrive R5 runtime")
    if not all((qwen / p).is_file() for p in (
        "large_v1/eval_game.py", "rollouts/common.py", "promotion/registry.py",
        "rollouts/neutral.py", "game_inference.py")):
        raise RuntimeError("Set R5_RUNTIME_ROOT to the existing qualified Research5 simulator checkout.")
    paths = [str(qwen / "rollouts"), str(qwen / "large_v1"), str(qwen), str(base)]
    for item in reversed(paths):
        if item not in sys.path:
            sys.path.insert(0, item)
    import common
    if common.ROOT.resolve() != base:
        raise RuntimeError("Unexpected Research5 runtime root")
    return base
