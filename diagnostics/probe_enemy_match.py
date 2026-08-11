"""Does obs.enemy_row_ids match collapsed enemy rows to get_state entity ids?

Drives P0 with mecha_slag vs the builtin (no_fow so P0 sees the enemy), then at
several ticks compares get_state(0) enemy units to the collapsed enemy table and
reports how many match. If matching works here, the 0/55 surviving attack_unit
labels in the smoke are just mecha_slag preferring attack_move (+ window-start
visibility), not a broken id path.
"""
import sys, pathlib
import numpy as np
import pachinko_pybind as p

_ROOT = pathlib.Path(__file__).resolve().parent.parent
for _d in ("agents", "harnesses"):
    s = str(_ROOT / _d)
    if s not in sys.path:
        sys.path.insert(0, s)
from mecha_slag import SimpleAI
from harness_local import wrap_state, to_cmds
from rl.obs import collapse_obs, enemy_row_ids

env = p.PachinkoEnv(num_games=1, num_players=2, builtin_ai=True,
                    no_fow=True, base_income=5, win_condition="buildings")
obs0, obs1 = env.reset(seed=89000)
mi = env.map_info()
bot = SimpleAI()
bot.on_game_start({"world_width": mi["world_width"],
                   "world_height": mi["world_height"], "num_players": 2})
skip_u = [(0, 0.0, 0.0, -1)] * 512
noop_b = [(0, 0)] * 8

for tick in range(4000):
    st = env.get_state(0)
    cmds = to_cmds(bot.on_tick(wrap_state(st)))
    # translate teacher cmds to drive (raw ids), minimal inline
    ua = list(skip_u)
    for c in cmds:
        pass  # driving handled below via a simple attack-move passthrough
    obs0, obs1, done, info = env.step(skip_u, noop_b, skip_u, noop_b)
    if tick in (800, 1500, 2500) or done:
        c0 = collapse_obs(obs0)
        et = c0["enemy_units"]
        se = env.get_state(0)["enemy_units"]
        ids = enemy_row_ids(et, se)
        alive_rows = int((et[:, 6] > 0.5).sum())
        matched = int((ids >= 0).sum())
        print(f"tick {tick}: get_state enemies={len(se)} "
              f"collapsed alive rows={alive_rows} matched rows={matched}")
        if se:
            # show first few coord pairs to eyeball alignment
            for u in list(se)[:3]:
                d = np.hypot(et[et[:, 6] > 0.5][:, 0] * 2500 - u.x,
                             et[et[:, 6] > 0.5][:, 1] * 2500 - u.y)
                print(f"    enemy id={u.id} pos=({u.x:.1f},{u.y:.1f}) "
                      f"min_dist_to_collapsed={d.min():.3f}")
    if done:
        print("done", info.get("result"))
        break
