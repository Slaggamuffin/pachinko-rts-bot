"""Schema audit: pybind 0.8.0 observed obs vs what rl/obs.py assumes.

rl/obs.py normalizations (probed against 0.7.6):
  unit  row (7):  [x/2500, y/2500, unit_type/2, hp_frac, cooldown, ?, alive]
  bld   row (13): [x/2500, y/2500, kind/4, hp_frac, toggle, progress, alive,
                   upg0..upg5 / 5]
  globals (7):    [resources/2000, tick/7200, ?, ?, 0, 0, 0]
  nodes  (32,4):  [x, y, richness, control(-1/0/1)]

This drives a game with the built-in AI producing units/buildings/upgrades,
then reports each column's observed range + inferred divisor, and flags any
column whose encoding no longer matches obs.py's assumption.
"""
import numpy as np
import pachinko_pybind as p

np.set_printoptions(precision=3, suppress=True, linewidth=140)
SKIP = [(0, 0.0, 0.0, -1)] * 256
NOOP = [(0, 0)] * 8


def infer_int_divisor(vals, max_div=8):
    """Smallest d in 1..max_div s.t. all vals*d are near-integers."""
    u = np.unique(vals)
    u = u[u > 1e-6]
    if len(u) == 0:
        return None
    for d in range(1, max_div + 1):
        if np.all(np.abs(u * d - np.round(u * d)) < 1e-3):
            return d
    return None


def col_report(name, arr, assume_div=None, expect01=False, note=""):
    lo, hi = float(arr.min()), float(arr.max())
    uniq = np.unique(np.round(arr, 4))
    div = infer_int_divisor(arr)
    flag = ""
    if assume_div is not None and div is not None and div != assume_div:
        flag = f"  <== SUSPECT: looks like /{div}, obs.py assumes /{assume_div}"
    if expect01 and hi > 1.001:
        flag = f"  <== SUSPECT: exceeds 1.0 (max {hi:.3f})"
    ushow = uniq if len(uniq) <= 8 else f"[{len(uniq)} distinct {lo:.3f}..{hi:.3f}]"
    print(f"  {name:26s} min={lo:7.3f} max={hi:7.3f} div~{div}  {ushow}{flag}  {note}")


def run():
    env = p.PachinkoEnv(num_games=1, num_players=2, builtin_ai=True,
                        no_fow=True, base_income=5, win_condition="buildings")
    o0, o1 = env.reset(seed=7)
    # collect obs across the game so upgrades/cooldowns actually appear
    eu_all, eb_all, g_all, nd_all = [], [], [], []
    for t in range(4000):
        o0, o1, done, info = env.step(SKIP, NOOP, SKIP, NOOP)
        eu = o0["enemy_units"];   eu_all.append(eu[eu[:, 6] > 0.5])
        eb = o0["enemy_buildings"]; eb_all.append(eb[eb[:, 6] > 0.5])
        g_all.append(o0["globals"])
        nd = o0["resource_nodes"]; nd_all.append(nd[np.abs(nd).sum(1) > 1e-6])
        if done:
            break
    EU = np.concatenate([a for a in eu_all if len(a)]) if any(len(a) for a in eu_all) else np.zeros((0, 7))
    EB = np.concatenate([a for a in eb_all if len(a)]) if any(len(a) for a in eb_all) else np.zeros((0, 13))
    G = np.stack(g_all)
    ND = np.concatenate([a for a in nd_all if len(a)]) if any(len(a) for a in nd_all) else np.zeros((0, 4))
    print(f"ticks={t}  unit-rows={len(EU)}  bld-rows={len(EB)}  node-rows={len(ND)}\n")

    print("UNIT rows (obs.py: x/2500,y/2500,type/2,hp,cooldown,?,alive):")
    labels = ["col0 x", "col1 y", "col2 type", "col3 hp", "col4 cooldown", "col5 ?", "col6 alive"]
    assume = [None, None, 2, None, None, None, None]
    for c in range(7):
        col_report(labels[c], EU[:, c], assume_div=assume[c],
                   expect01=(c in (0, 1, 3)))

    print("\nBUILDING rows (obs.py: x,y,kind/4,hp,toggle,progress,alive,upg0..5/5):")
    blabels = (["col0 x", "col1 y", "col2 kind", "col3 hp", "col4 toggle",
                "col5 progress", "col6 alive"] + [f"col{7+i} upg{i}" for i in range(6)])
    bassume = [None, None, 4, None, None, None, None] + [5] * 6
    for c in range(13):
        col_report(blabels[c], EB[:, c], assume_div=bassume[c])

    print("\nGLOBALS (obs.py: resources/2000, tick/7200, ?,?,0,0,0):")
    for c in range(G.shape[1]):
        col_report(f"col{c}", G[:, c])
    print(f"    tick col1 max*7200 = {G[:,1].max()*7200:.0f} (game ended ~tick {t})")
    print(f"    res  col0 max*2000 = {G[:,0].max()*2000:.0f}")

    print("\nRESOURCE_NODES (obs.py: x,y,richness,control -1/0/1):")
    nlabels = ["col0 x", "col1 y", "col2 richness", "col3 control"]
    for c in range(4):
        col_report(nlabels[c], ND[:, c])


if __name__ == "__main__":
    run()
