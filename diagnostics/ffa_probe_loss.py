"""
ffa_probe_loss.py — replay one 8p FFA seed with the bot on seat 0 and log the
trajectory every N ticks: army, resources, nodes, mining level, enemies near
base, per-opponent army sizes (via get_state(i)) — to diagnose HOW we die.

    ./venv/bin/python diagnostics/ffa_probe_loss.py SEED [bot_module] [log_every]
"""
import sys
import pathlib

_ROOT = pathlib.Path(__file__).resolve().parent.parent
for _d in ("agents", "harnesses"):
    sys.path.insert(0, str(_ROOT / _d))

import importlib
import pachinko_pybind as p
from harness_local import wrap_state, to_cmds

seed = int(sys.argv[1])
mod = importlib.import_module(sys.argv[2] if len(sys.argv) > 2 else "mecha_slag")
log_every = int(sys.argv[3]) if len(sys.argv) > 3 else 500

env = p.PachinkoEnv(num_games=1, num_players=8, builtin_ai=True)
env.reset(seed=seed, return_obs=False)
bot = mod.SimpleAI()
bot.on_game_start({"world_width": 2500.0, "world_height": 2500.0, "num_players": 8})

print(f"seed={seed}  tick | units res nodes mine_lv | nearbase | opp armies (units@dist_from_us)")
for t in range(30000):
    st = env.get_state(0)
    if st["game_over"] or st["my_placement"] > 0:
        break
    if t % log_every == 0:
        blds = st["my_buildings"]
        if blds:
            bx = sum(b.x for b in blds) / len(blds)
            by = sum(b.y for b in blds) / len(blds)
        near = sum(1 for u in st["enemy_units"]
                   if (u.x - bx) ** 2 + (u.y - by) ** 2 <= 400 ** 2)
        mine = sum(1 for n in st["resource_nodes"] if n.owner_player_id == 0)
        hema = next((b for b in blds if b.kind == 3), None)
        mlv = hema.upgrades[4] if hema else -1
        opps = []
        for i in range(1, 8):
            si = env.get_state(i)
            ob = si["my_buildings"]
            if not ob:
                opps.append("dead")
                continue
            ox = sum(b.x for b in ob) / len(ob)
            oy = sum(b.y for b in ob) / len(ob)
            d = int(((ox - bx) ** 2 + (oy - by) ** 2) ** 0.5)
            onodes = sum(1 for n in si["resource_nodes"] if n.owner_player_id == i)
            opps.append(f"{len(si['my_units'])}u/{onodes}n@{d}")
        print(f"  t{st['tick']:6} | {len(st['my_units']):4}u {st['resources']:6} "
              f"{mine}n m{mlv} | near={near:3} | " + " ".join(opps), flush=True)
    env.step_direct(to_cmds(bot.on_tick(wrap_state(st))), None)

st = env.get_state(0)
print(f"END tick={st['tick']} placement={st['my_placement']} "
      f"game_over={st['game_over']} winner={st['winner_slot']} units={len(st['my_units'])}")
