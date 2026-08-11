"""Does mecha_slag's pre-game fold rule predict our FFA placement?

For each seed: reset an 8p env, read seat-0 spawn + node layout, apply the
same position rules as SimpleAI._position_strength (central spawn / rich
nodes nearby), plus report nearest-node richness stats. Join with placements
parsed from the v2 eval logs and report mean rank-reward for fold vs play.

    ./venv/bin/python diagnostics/fold_predictiveness.py LOG1 LOG2 ...
"""
import re
import sys
import pathlib

_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "agents"))

import pachinko_pybind as p
from mecha_slag import (CENTRAL_RADIUS, NEARBY_NODE_RADIUS, MIN_QUALITY_NODES,
                        MIN_NODE_RICHNESS, WORLD_W, WORLD_H)

placements = {}
for log in sys.argv[1:]:
    raw = open(log, "rb").read()
    text = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") \
        else raw.decode("utf-8", errors="ignore")
    for m in re.finditer(r"seed=(\d+) place=(\d+)", text):
        placements[int(m.group(1))] = int(m.group(2))

print(f"{len(placements)} seed placements loaded")
rows = []
for seed, place in sorted(placements.items()):
    env = p.PachinkoEnv(num_games=1, num_players=8, builtin_ai=True)
    env.reset(seed=seed, return_obs=False)
    st = env.get_state(0)
    blds = st["my_buildings"]
    sx = sum(b.x for b in blds) / len(blds)
    sy = sum(b.y for b in blds) / len(blds)
    central = ((sx - WORLD_W / 2) ** 2 + (sy - WORLD_H / 2) ** 2) <= CENTRAL_RADIUS ** 2
    quality = sum(1 for n in st["resource_nodes"]
                  if n.richness >= MIN_NODE_RICHNESS
                  and (n.x - sx) ** 2 + (n.y - sy) ** 2 <= NEARBY_NODE_RADIUS ** 2)
    weak = central or quality < MIN_QUALITY_NODES
    reward = 100.0 - (place - 1) * 200.0 / 7
    rows.append((seed, place, reward, weak, central, quality))
    tag = "FOLD" if weak else "play"
    print(f"  {seed}: place={place} reward={reward:+4.0f} {tag} "
          f"(central={central} rich_nodes_700={quality})")

for flag, name in ((True, "FOLD (weak pos)"), (False, "PLAY (ok pos)")):
    grp = [r for r in rows if r[3] == flag]
    if not grp:
        print(f"{name}: none")
        continue
    mr = sum(r[2] for r in grp) / len(grp)
    wins = sum(1 for r in grp if r[1] == 1)
    bottom = sum(1 for r in grp if r[1] >= 6)
    print(f"{name}: n={len(grp)} mean_reward={mr:+.1f} wins={wins} bottom3={bottom}")
