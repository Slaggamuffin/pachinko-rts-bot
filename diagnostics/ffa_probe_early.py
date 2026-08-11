"""Early-game microscope: tick-level trace of production/economy for seat 0.
    ./venv/bin/python diagnostics/ffa_probe_early.py SEED [bot_module] [ticks]
"""
import sys
import pathlib

_ROOT = pathlib.Path(__file__).resolve().parent.parent
for _d in ("agents", "harnesses"):
    sys.path.insert(0, str(_ROOT / _d))

import importlib
import pachinko_pybind as p
from harness_local import wrap_state, to_cmds, KIND

seed = int(sys.argv[1])
mod = importlib.import_module(sys.argv[2] if len(sys.argv) > 2 else "mecha_slag")
ticks = int(sys.argv[3]) if len(sys.argv) > 3 else 1200

env = p.PachinkoEnv(num_games=1, num_players=8, builtin_ai=True)
env.reset(seed=seed, return_obs=False)
bot = mod.SimpleAI()
bot.on_game_start({"world_width": 2500.0, "world_height": 2500.0, "num_players": 8})

st0 = env.get_state(0)
blds = st0["my_buildings"]
bx = sum(b.x for b in blds) / len(blds)
by = sum(b.y for b in blds) / len(blds)
print(f"seed={seed} base=({bx:.0f},{by:.0f})")
print("buildings:", [(KIND.get(b.kind, b.kind), f"tog={b.spawn_toggle}") for b in blds])
nodes = sorted(st0["resource_nodes"], key=lambda n: (n.x - bx) ** 2 + (n.y - by) ** 2)
print("nodes by dist:", [(f"d={int(((n.x-bx)**2+(n.y-by)**2)**0.5)}",
                          f"rich={n.richness:.1f}", f"own={n.owner_player_id}")
                         for n in nodes[:6]])

seen_units = set()
died = 0
for t in range(ticks):
    st = env.get_state(0)
    ids = {u.id for u in st["my_units"]}
    new = ids - seen_units
    gone = seen_units - ids
    died += len(gone)
    seen_units |= ids
    if t % 100 == 0 or new or gone:
        togs = [f"{KIND.get(b.kind,b.kind)[:4]}{'+' if b.spawn_toggle else '-'}p{b.spawn_progress:.0f}"
                for b in st["my_buildings"] if b.kind in (0, 1, 2)]
        near = sum(1 for u in st["enemy_units"] if (u.x - bx) ** 2 + (u.y - by) ** 2 <= 500 ** 2)
        msg = f"t{st['tick']:5} res={st['resources']:4} units={len(ids):3} " \
              f"spawned_total={len(seen_units):3} died={died:3} near={near:2} {togs}"
        if new:
            msg += f" +{len(new)}"
        if gone:
            msg += f" -{len(gone)}"
        print(msg, flush=True)
    env.step_direct(to_cmds(bot.on_tick(wrap_state(st))), None)
