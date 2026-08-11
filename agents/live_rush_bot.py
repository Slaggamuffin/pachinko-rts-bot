"""Live-server rush bot for Pachinko-RTS.

Connects to the orchestrator with a bot token, queues for matches, and
plays the same dumb attack-move-everything strategy as rush_bot.py.

Setup:
    1. Create a bot at the "My Bots" page on the Pachinko site and copy the
       token (shown only once).
    2. export PACHINKO_BOT_TOKEN=bot_...
       export PACHINKO_ORCHESTRATOR=https://pachinko.gg   # or wherever
    3. venv/bin/python live_rush_bot.py
"""
from __future__ import annotations

import logging
import os
import sys

from pachinko_sdk import (
    Bot,
    run_online,
    AttackMoveGroup,
    ToggleSpawn,
)


SPAWNERS = {"squarracks", "circhery", "triables"}


class RushBot(Bot):
    def on_game_start(self, data: dict) -> None:
        print(f"game start: {data}", flush=True)

    def on_game_over(self, data: dict) -> None:
        print(f"game over: {data}", flush=True)

    def on_tick(self, state) -> list:
        actions = []

        for b in state.my_buildings:
            if b.kind in SPAWNERS and not b.spawn_toggle:
                actions.append(ToggleSpawn(b.id, True))

        target = None
        if state.enemy_buildings:
            target = state.enemy_buildings[0]
        elif state.enemy_units:
            target = state.enemy_units[0]

        if target is not None and state.my_units:
            ids = [u.id for u in state.my_units]
            actions.append(AttackMoveGroup(ids, target.x, target.y))

        return actions


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    token = os.environ.get("PACHINKO_BOT_TOKEN")
    orch = os.environ.get("PACHINKO_ORCHESTRATOR")
    if not token or not orch:
        sys.exit(
            "set PACHINKO_BOT_TOKEN and PACHINKO_ORCHESTRATOR env vars first"
        )

    run_online(RushBot(), orchestrator_url=orch, bot_token=token)


if __name__ == "__main__":
    main()
