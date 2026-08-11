"""
diag_nodes.py — does our bot hold nodes as well as the builtin AI?

1v1: our SimpleAI (slot 0) vs the engine builtin AI (slot 1). Tracks, over the
game, each side's total nodes owned AND the control of the node nearest each
base — so we can see directly whether our bot loses its home node while the
builtin keeps its own.
"""
import sys, json
from types import SimpleNamespace
import pachinko_pybind as p
# Make sibling package folders importable when run from the project root.
import sys as _sys, pathlib as _pathlib
_ROOT = _pathlib.Path(__file__).resolve().parent.parent
for _d in ("agents", "harnesses"):
    _p = str(_ROOT / _d)
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

from mecha_slag import SimpleAI
from harness_local import wrap_state, to_cmds


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    ticks = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
    env = p.PachinkoEnv(num_games=1, builtin_ai=True)
    env.reset(seed=seed, return_obs=False)
    mi = env.map_info()
    bot = SimpleAI()
    bot.on_game_start({"world_width": mi["world_width"],
                       "world_height": mi["world_height"], "num_players": 2})

    st = env.get_state(0)
    def base(slot):
        s = env.get_state(slot)
        bs = s["my_buildings"]
        return (sum(b.x for b in bs) / len(bs), sum(b.y for b in bs) / len(bs))
    base0, base1 = base(0), base(1)
    nodes0 = st["resource_nodes"]
    home0 = min(nodes0, key=lambda n: (n.x - base0[0]) ** 2 + (n.y - base0[1]) ** 2)
    home1 = min(nodes0, key=lambda n: (n.x - base1[0]) ** 2 + (n.y - base1[1]) ** 2)
    print(f"seed {seed}: our base {tuple(round(v) for v in base0)} home-node "
          f"{(round(home0.x), round(home0.y))} rich {home0.richness:.2f}")
    print(f"  tick | our_nodes home_ctrl home_units | AI_nodes home_ctrl home_units | ourU aiU")

    def near(slot_units, node, r=120):
        return sum(1 for u in slot_units if (u.x - node.x) ** 2 + (u.y - node.y) ** 2 <= r * r)

    for t in range(ticks):
        s0 = env.get_state(0)
        env.step_direct(to_cmds(bot.on_tick(wrap_state(s0))), None)
        if t % 250 == 0:
            s0 = env.get_state(0); s1 = env.get_state(1)
            nodes = s0["resource_nodes"]
            h0 = min(nodes, key=lambda n: (n.x - home0.x) ** 2 + (n.y - home0.y) ** 2)
            h1 = min(nodes, key=lambda n: (n.x - home1.x) ** 2 + (n.y - home1.y) ** 2)
            CTRL = {1: "MINE", 0: "neut", -1: "ENMY"}
            our_n = sum(1 for n in nodes if n.owner_player_id == 0)
            ai_n = sum(1 for n in nodes if n.owner_player_id == 1)
            print(f"  {s0['tick']:5} | {our_n:6}    {CTRL.get(h0.control,'?'):5}  "
                  f"{near(s0['my_units'], h0):3}      | {ai_n:5}    "
                  f"{('MINE' if h1.owner_player_id==1 else 'neut' if h1.owner_player_id<0 else 'OURS'):5}  "
                  f"{near(s1['my_units'], h1):3}      | {len(s0['my_units']):4} {len(s1['my_units']):3}")
        if env.get_state(0)["game_over"]:
            break


if __name__ == "__main__":
    main()
