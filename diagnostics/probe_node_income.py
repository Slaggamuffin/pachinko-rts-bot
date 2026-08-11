"""Probe: does node income require unit presence on the node?
1v1 no-fow, manually drive 3 units to nearest node, capture, then compare
res income while units sit on it vs after moving them away.
"""
import pachinko_pybind as p

env = p.PachinkoEnv(num_games=1, builtin_ai=False, no_fow=True)
env.reset(seed=3, return_obs=False)

def st():
    return env.get_state(0)

# wait for a few units to spawn (toggle triables on)
s = st()
tri = next(b for b in s["my_buildings"] if b.kind == 2)
env.step_direct([{"type": "toggle_spawn", "building_id": tri.id, "on": True}], None)
# 200 starting res only buys ~2 triangles with no income — wait for 2, capped.
for _ in range(3000):
    if len(st()["my_units"]) >= 2:
        break
    env.step_direct([], None)
assert len(st()["my_units"]) >= 2, "no units spawned"
# turn spawning OFF so spawn drain doesn't confound the income reading
env.step_direct([{"type": "toggle_spawn", "building_id": tri.id, "on": False}], None)

s = st()
bx = sum(b.x for b in s["my_buildings"]) / len(s["my_buildings"])
by = sum(b.y for b in s["my_buildings"]) / len(s["my_buildings"])
node = min(s["resource_nodes"], key=lambda n: (n.x - bx) ** 2 + (n.y - by) ** 2)
uids = [u.id for u in s["my_units"]]
env.step_direct([{"type": "move", "unit_id": u, "x": node.x, "y": node.y} for u in uids], None)

# march until captured
for _ in range(2000):
    s = st()
    n = min(s["resource_nodes"], key=lambda n: (n.x - node.x) ** 2 + (n.y - node.y) ** 2)
    if n.owner_player_id == 0:
        break
    env.step_direct([], None)
print(f"captured at tick {s['tick']}, richness={n.richness}, res={s['resources']}")

r0 = st()["resources"]
for _ in range(500):
    env.step_direct([], None)
r1 = st()["resources"]
print(f"WITH units on node: +{r1 - r0} res over 500 ticks")

# move units far away
env.step_direct([{"type": "move", "unit_id": u, "x": bx, "y": by} for u in uids], None)
for _ in range(400):  # travel time
    env.step_direct([], None)
n = min(st()["resource_nodes"], key=lambda m: (m.x - node.x) ** 2 + (m.y - node.y) ** 2)
print(f"after leaving: node owner={n.owner_player_id}")
r0 = st()["resources"]
for _ in range(500):
    env.step_direct([], None)
r1 = st()["resources"]
n = min(st()["resource_nodes"], key=lambda m: (m.x - node.x) ** 2 + (m.y - node.y) ** 2)
print(f"WITHOUT units on node: +{r1 - r0} res over 500 ticks (owner now {n.owner_player_id})")
