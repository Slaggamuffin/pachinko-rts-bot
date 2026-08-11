"""
harness_ffa.py — N-player FFA self-play for the SimpleAI bot (pybind 0.7.0).

LocalGame is the n-player runner: submit(player, cmds) / step() / observe(player).
It has no built-in AI, so unsubmitted seats idle — the meaningful test is to run
one SimpleAI per seat and watch them compete. This is the first time we can
exercise the bot's FFA assumptions (multi-enemy pressure, node contention,
single-enemy targeting) that 1v1 PachinkoEnv couldn't.

    ./venv/bin/python harness_ffa.py [num_players] [seed] [ticks]
"""
import sys
import json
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
from harness_local import KIND, UTYPE, UPG_IDX, to_cmds

# LocalGame.observe() control is viewer-relative: 1=own, 0=neutral, else enemy.
def _control(c):
    return {1: "own", 0: "neutral"}.get(c, "enemy")


def wrap(o):
    def unit(u):
        return SimpleNamespace(id=u["id"], x=u["x"], y=u["y"],
                               unit_type=UTYPE.get(u["unit_type"], "square"),
                               has_target=u["has_target"], attack_moving=u["attack_moving"],
                               target_id=u["target_id"], hp=u.get("hp", 1), max_hp=u.get("max_hp", 1))
    def bld(b):
        return SimpleNamespace(id=b["id"], x=b["x"], y=b["y"], kind=KIND.get(b["kind"], "?"),
                               spawn_toggle=b["spawn_toggle"], spawn_progress=b["spawn_progress"],
                               upgrades={UPG_IDX[i]: lv for i, lv in enumerate(b["upgrades"])})
    slot = o.get("player_slot", 0)
    def node(n):
        # 0.7.4 canonical node schema: controlled_by (absolute player id | None).
        cb = n.get("controlled_by")
        control = "own" if cb == slot else "neutral" if cb is None else "enemy"
        return SimpleNamespace(x=n["x"], y=n["y"], richness=n["richness"],
                               control=control,
                               owner_player_id=(cb if cb is not None else -1),
                               contested=n.get("contested", False))
    return SimpleNamespace(
        tick=o["tick"], resources=o["resources"],
        my_units=[unit(u) for u in o["my_units"]],
        my_buildings=[bld(b) for b in o["my_buildings"]],
        enemy_units=[unit(u) for u in o["enemy_units"]],
        enemy_buildings=[bld(b) for b in o["enemy_buildings"]],
        resource_nodes=[node(n) for n in o["resource_nodes"]],
        stars=[],          # LocalGame observe() doesn't expose stars/items
        dropped_items=[],
    )


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 7
    ticks = int(sys.argv[3]) if len(sys.argv) > 3 else 6000

    # A/B test: even seats use FFA targeting, odd seats use legacy 1v1 targeting.
    # Set PACHINKO_AB=0 to make every seat identical (FFA targeting) instead.
    import os
    ab = os.environ.get("PACHINKO_AB", "1") == "1"

    g = p.LocalGame(num_players=n, seed=seed)
    mi = g.map_info()
    bots = [SimpleAI() for _ in range(n)]
    labels = []
    # A/B variable selected by PACHINKO_AB_VAR: "econ" (economy_first) or
    # "target" (ffa_targeting). The chosen-parity seats get the feature ON.
    var = os.environ.get("PACHINKO_AB_VAR", "econ")
    parity = int(os.environ.get("PACHINKO_AB_PARITY", "0"))
    for i, b in enumerate(bots):
        on = (i % 2 == parity) if ab else True
        if var == "target":
            b.ffa_targeting = on
        else:
            b.economy_first = on
        labels.append("ON  " if on else "off ")
        b.on_game_start({"world_width": mi["world_width"], "world_height": mi["world_height"],
                         "num_players": n})
    if ab:
        print("A/B: even seats = FFA targeting, odd seats = legacy 1v1 targeting")

    def nodes_owned(slot):
        o = json.loads(g.observe(slot))
        return sum(1 for nd in o["resource_nodes"] if nd.get("controlled_by") == slot)

    print(f"FFA self-play: {n} players, seed {seed}")
    for t in range(ticks):
        for i in range(n):
            if g.is_defeated(i):
                continue
            st = wrap(json.loads(g.observe(i)))
            g.submit(i, to_cmds(bots[i].on_tick(st)))
        g.step()
        if t % 500 == 0:
            obs = [json.loads(g.observe(i)) for i in range(n)]
            cells = []
            for i, o in enumerate(obs):
                tag = "DEF" if g.is_defeated(i) else f"{len(o['my_units'])}u"
                cells.append(f"p{i}({labels[i].strip()}):{tag} n{nodes_owned(i)} s{o['my_score']}")
            print(f"  t{g.current_tick():5}  " + "  ".join(cells))
        if g.is_over():
            break

    final = [json.loads(g.observe(i)) for i in range(n)]
    print(f"\nGAME OVER @ tick {g.current_tick()}  winner=slot {g.winner_slot()}  "
          f"alive={[i for i in range(n) if not g.is_defeated(i)]}")
    if ab:
        feat = (lambda b: b.ffa_targeting) if var == "target" else (lambda b: b.economy_first)
        def group(flag):
            idx = [i for i in range(n) if feat(bots[i]) == flag]
            score = sum(final[i]["my_score"] for i in idx)
            units = sum(len(final[i]["my_units"]) for i in idx)
            nodes = sum(nodes_owned(i) for i in idx)
            alive = sum(1 for i in idx if not g.is_defeated(i))
            return f"score={score} units={units} nodes={nodes} alive={alive}/{len(idx)}"
        print(f"  feature={var} ON  seats: {group(True)}")
        print(f"  feature={var} off seats: {group(False)}")


if __name__ == "__main__":
    main()
