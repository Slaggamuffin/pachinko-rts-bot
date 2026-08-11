"""
harness_local.py — run the online SimpleAI bot against the local pybind sim.

mecha_slag.py is written for pachinko_sdk (string kinds, action objects); this
adapter wraps pachinko_pybind's get_state/step_direct so the *exact same* on_tick
logic runs offline against the built-in AI. Lets us measure economy (income,
nodes controlled, army size) over a real game without the orchestrator.

    ./venv/bin/python harness_local.py [seed] [ticks]
"""
import sys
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

KIND = {0: "squarracks", 1: "circhery", 2: "triables", 3: "hematite", 4: "arrow_tower"}
UTYPE = {0: "square", 1: "circle", 2: "triangle"}
CONTROL = {1: "own", 0: "neutral", -1: "enemy"}
UPG_IDX = ["spawn_rate", "weapon_damage", "armor", "move_speed", "mining_rate", "healing_aura"]
UPG_CAMEL = {"spawn_rate": "SpawnRate", "weapon_damage": "WeaponDamage", "armor": "Armor",
             "move_speed": "MoveSpeed", "mining_rate": "MiningRate", "healing_aura": "HealingAura"}


def wrap_state(st):
    def unit(u):
        return SimpleNamespace(id=u.id, x=u.x, y=u.y, unit_type=UTYPE.get(u.unit_type, "square"),
                               has_target=u.has_target, attack_moving=u.attack_moving,
                               target_id=u.target_id, hp=u.hp, max_hp=u.max_hp)
    def bld(b):
        return SimpleNamespace(id=b.id, x=b.x, y=b.y, kind=KIND.get(b.kind, "?"),
                               spawn_toggle=b.spawn_toggle, spawn_progress=b.spawn_progress,
                               upgrades={UPG_IDX[i]: lv for i, lv in enumerate(b.upgrades)})
    def node(n):
        return SimpleNamespace(x=n.x, y=n.y, richness=n.richness,
                               control=CONTROL.get(n.control, "enemy"),
                               owner_player_id=n.owner_player_id, contested=n.contested)
    def star(s):
        return SimpleNamespace(id=s.id, x=s.x, y=s.y, hp=s.hp, max_hp=s.max_hp, tier=s.tier)
    def item(it):
        return SimpleNamespace(id=it.id, x=it.x, y=it.y)
    return SimpleNamespace(
        tick=st["tick"], resources=st["resources"],
        my_units=[unit(u) for u in st["my_units"]],
        my_buildings=[bld(b) for b in st["my_buildings"]],
        enemy_units=[unit(u) for u in st["enemy_units"]],
        enemy_buildings=[bld(b) for b in st["enemy_buildings"]],
        resource_nodes=[node(n) for n in st["resource_nodes"]],
        stars=[star(s) for s in st["visible_stars"]],
        dropped_items=[item(it) for it in st["visible_items"]],
    )


def to_cmds(actions):
    cmds = []
    for a in actions:
        t = type(a).__name__
        if t == "AttackMove":
            cmds.append({"type": "attack_move", "unit_ids": [a.unit_id], "x": a.x, "y": a.y})
        elif t == "AttackMoveGroup":
            cmds.append({"type": "attack_move", "unit_ids": list(a.unit_ids), "x": a.x, "y": a.y})
        elif t == "Move":
            cmds.append({"type": "move", "unit_id": a.unit_id, "x": a.x, "y": a.y})
        elif t == "MoveGroup":
            for uid in a.unit_ids:
                cmds.append({"type": "move", "unit_id": uid, "x": a.x, "y": a.y})
        elif t == "Attack":
            cmds.append({"type": "attack_unit", "unit_id": a.unit_id, "target_id": a.target_id})
        elif t == "AttackGroup":
            for uid in a.unit_ids:
                cmds.append({"type": "attack_unit", "unit_id": uid, "target_id": a.target_id})
        elif t == "ToggleSpawn":
            cmds.append({"type": "toggle_spawn", "building_id": a.building_id, "on": a.on})
        elif t == "Upgrade":
            cmds.append({"type": "upgrade", "building_id": a.building_id,
                         "upgrade": UPG_CAMEL.get(a.upgrade_type, a.upgrade_type)})
        elif t == "Halt":
            cmds.append({"type": "halt", "unit_id": a.unit_id})
    return cmds


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    ticks = int(sys.argv[2]) if len(sys.argv) > 2 else 3000

    env = p.PachinkoEnv(num_games=1, builtin_ai=True)
    env.reset(seed=seed, return_obs=False)
    mi = env.map_info()
    bot = SimpleAI()
    bot.on_game_start({"world_width": mi["world_width"], "world_height": mi["world_height"],
                       "num_players": 2})

    print(f"seed={seed}  tick   res  units  nodes(mine/contested)  enemyU  upgrades(prim)")
    for t in range(ticks):
        st = env.get_state(0)
        actions = bot.on_tick(wrap_state(st))
        env.step_direct(to_cmds(actions), None)
        if t % 200 == 0:
            s = env.get_state(0)
            mine = sum(1 for n in s["resource_nodes"] if n.owner_player_id == 0)
            cont = sum(1 for n in s["resource_nodes"] if n.contested)
            prim = next((b for b in s["my_buildings"] if b.kind == 2), None)  # triables
            upg = sum(prim.upgrades) if prim else 0
            hema = next((b for b in s["my_buildings"] if b.kind == 3), None)  # refinery
            mining = hema.upgrades[4] if hema else 0
            # role split: units within capture range of a node (eco) vs far from
            # base (>600 = out attacking)
            bx = sum(b.x for b in s["my_buildings"]) / len(s["my_buildings"])
            by = sum(b.y for b in s["my_buildings"]) / len(s["my_buildings"])
            eco = sum(1 for u in s["my_units"]
                      if any((u.x-n.x)**2+(u.y-n.y)**2 <= 120**2 for n in s["resource_nodes"]))
            far = sum(1 for u in s["my_units"] if (u.x-bx)**2+(u.y-by)**2 > 600**2)
            print(f"      {s['tick']:6} {s['resources']:5} {len(s['my_units']):6} "
                  f"      {mine}/{cont:<8} {len(s['enemy_units']):6}   mine_lv={mining} "
                  f"wpn={upg}  eco={eco} far={far}")
        if env.get_state(0)["game_over"]:
            print("game over:", env.get_state(0)["winner_slot"]); break


if __name__ == "__main__":
    main()
