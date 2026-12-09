"""One Research5 epoch-8/9/10 native Game case in a verified Mini PID."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import game_ops_compact_v2_epoch810_eval


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binding", type=Path, required=True)
    args = parser.parse_args()
    return game_ops_compact_v2_epoch810_eval.main(
        ["child", "--binding", str(args.binding)])


if __name__ == "__main__":
    raise SystemExit(main())
