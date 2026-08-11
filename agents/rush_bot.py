"""Minimal example bot for pachinko-pybind.

Spawns units from every building and attack-moves them all toward the
nearest visible enemy. Plays one game against the built-in rush_opponent
and prints periodic status plus the final outcome.

Run:
    venv/bin/python rush_bot.py
"""
from __future__ import annotations

import numpy as np
from pachinko_gym import (
    PachinkoSeriesEnv,
    rush_opponent,
    MAX_UNITS,
    MAX_BUILDINGS,
)


# ---- action encoding ---------------------------------------------------------
# unit_actions[:, 0]  action type:  0 noop | 0.25 move | 0.5 attack-move | 0.75 halt
# unit_actions[:, 1]  target x      (normalized 0..1 of WORLD_WIDTH)
# unit_actions[:, 2]  target y      (normalized 0..1 of WORLD_HEIGHT)
# building_actions[:, 0]  toggle:  0.0 off | 0.5 unchanged | 1.0 on
# building_actions[:, 1]  upgrade: 0.0 none (other values pick an upgrade)
ACTION_ATTACK_MOVE = 0.5
TOGGLE_SPAWN_ON = 1.0


def pick_target(obs: dict) -> tuple[float, float]:
    """Return normalized (x, y) of the first visible enemy building, else a guess."""
    enemy_blds = obs["enemy_buildings"]
    visible = enemy_blds[enemy_blds[:, 6] > 0.5]
    if len(visible) > 0:
        return float(visible[0, 0]), float(visible[0, 1])
    enemy_units = obs["enemy_units"]
    visible_u = enemy_units[enemy_units[:, 6] > 0.5]
    if len(visible_u) > 0:
        return float(visible_u[0, 0]), float(visible_u[0, 1])
    return 0.9, 0.9


def decide(obs: dict) -> dict:
    tx, ty = pick_target(obs)

    unit_actions = np.zeros((MAX_UNITS, 4), dtype=np.float32)
    unit_actions[:, 0] = ACTION_ATTACK_MOVE
    unit_actions[:, 1] = tx
    unit_actions[:, 2] = ty

    building_actions = np.zeros((MAX_BUILDINGS, 2), dtype=np.float32)
    building_actions[:, 0] = TOGGLE_SPAWN_ON

    return {"unit_actions": unit_actions, "building_actions": building_actions}


def main() -> None:
    env = PachinkoSeriesEnv(num_games=1, opponent=rush_opponent, base_income=1)
    obs, _ = env.reset(seed=42)

    tick = 0
    total_reward = 0.0
    while True:
        action = decide(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)
        tick += 1

        if tick % 1000 == 0:
            own_u = int((obs["own_units"][:, 6] > 0.5).sum())
            own_b = int((obs["own_buildings"][:, 6] > 0.5).sum())
            enemy_u = int((obs["enemy_units"][:, 6] > 0.5).sum())
            enemy_b = int((obs["enemy_buildings"][:, 6] > 0.5).sum())
            res = float(obs["globals"][0]) * 2000
            print(f"tick {tick:4d}  own={own_u}u/{own_b}b  enemy={enemy_u}u/{enemy_b}b  res={res:.0f}")

        if terminated or truncated:
            break

    won = float(obs["globals"][4]) > 0.5
    lost = float(obs["globals"][5]) > 0.5
    outcome = "WIN" if won else "LOSS" if lost else "DRAW/UNKNOWN"
    print(f"\nfinished after {tick} ticks  outcome={outcome}  total_reward={total_reward:+.2f}")


if __name__ == "__main__":
    main()
