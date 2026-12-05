"""Resolve maintained Research4 source and ignored research state."""

import os
from pathlib import Path


def _absolute_override(name: str, default: Path) -> Path:
    override = os.environ.get(name)
    if override:
        path = Path(override).expanduser()
        if not path.is_absolute():
            raise ValueError(f"{name} must be an absolute path")
        path = path.resolve()
        if any("onedrive" in part.casefold() for part in path.parts):
            raise ValueError(f"{name} must stay outside OneDrive")
        return path
    return default.resolve()


def fine_tune_root() -> Path:
    """Return the consolidated checkout, or an explicit archived checkout."""
    return _absolute_override("RESEARCH4_FINE_TUNE_ROOT", Path(__file__).resolve().parents[1])


def training_state_root() -> Path:
    """Return the private state root for new Mac Mini training work."""
    return _absolute_override("RESEARCH4_TRAINING_STATE_ROOT", fine_tune_root() / ".local/training")


def historical_research4_root() -> Path:
    """Resolve the preserved old nested tree without changing its relative refs."""
    default = (fine_tune_root() / ".local/2026-12-05_17Z--nested-research4-preservation"
               / "raw/research4")
    return _absolute_override("RESEARCH4_HISTORICAL_RESEARCH4_ROOT", default)
