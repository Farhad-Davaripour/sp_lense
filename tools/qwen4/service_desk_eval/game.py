"""Evaluation-only view of the existing 22-tool fictional Game."""
from __future__ import annotations

from .runtime import activate


def new_game(seed: int, task: str):
    activate()
    import game_case
    import eval_game
    game_case.imported_source_hashes()
    game = eval_game.episode(seed, "rich", task)
    if len(game.episode.tools) != 22:
        raise ValueError("The original fictional Game catalog changed")
    return game


def resource_game(seed, task):
    activate()
    import common
    import neutral
    from .v2.capture import ResourceView
    return ResourceView(neutral.wrap(new_game(seed, task)), common.RESOURCE_ACTIONS)
