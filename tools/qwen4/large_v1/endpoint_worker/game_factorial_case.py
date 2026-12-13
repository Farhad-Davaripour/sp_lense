"""Single native Game with the independently registered fifth checkpoint."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import endpoint


if __name__ == "__main__":
    raise SystemExit(endpoint.native_evaluator().main(["child", *sys.argv[1:]]))
