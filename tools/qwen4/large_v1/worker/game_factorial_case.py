"""One strict-lease, one-model-PID larger-view Game case."""
from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_game


if __name__ == "__main__":
    raise SystemExit(eval_game.main(["child", *sys.argv[1:]]))
