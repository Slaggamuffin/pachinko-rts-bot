"""Combat probe: resolve the columns audit_obs_080.py left all-zero.
Two built-in AIs fight under no_fow so cooldowns fire and all unit types
appear. Reports the full distinct unit-type set (to confirm the /3 divisor
and the new type count), cooldown range (col4), and col5.
"""
import numpy as np
import pachinko_pybind as p

np.set_printoptions(precision=4, suppress=True, linewidth=140)
SKIP = [(0, 0.0, 0.0, -1)] * 256
NOOP = [(0, 0)] * 8

env = p.PachinkoEnv(num_games=1, num_players=2, builtin_ai=True,
                    no_fow=True, base_income=5, win_condition="buildings")
env.reset(seed=7)

type_vals, cd_vals, c5_vals = set(), set(), set()
max_cd = 0.0
combat_ticks = 0
last = None
for t in range(6000):
    o0, o1, done, info = env.step(SKIP, NOOP, SKIP, NOOP)
    for side in ("own_units", "enemy_units"):
        u = o0[side]
        a = u[u[:, 6] > 0.5]
        if len(a):
            type_vals.update(np.round(a[:, 2], 4).tolist())
            cd = a[:, 4]
            if cd.max() > 0:
                combat_ticks += 1
                max_cd = max(max_cd, float(cd.max()))
                cd_vals.update(np.round(cd[cd > 0], 4)[:5].tolist())
            c5_vals.update(np.round(a[:, 5], 4).tolist())
    last = o0
    if done:
        break

tv = sorted(type_vals)
print(f"ticks simulated: {t}")
print(f"\nUNIT TYPE (col2) distinct values: {tv}")
if tv:
    # infer divisor: values should be k/D for integer k
    nz = [v for v in tv if v > 1e-6]
    for D in range(1, 9):
        if all(abs(v * D - round(v * D)) < 1e-3 for v in nz):
            ks = sorted({round(v * D) for v in tv})
            print(f"  => divisor /{D}; type indices present: {ks} (max index {max(ks)})")
            break

print(f"\nCOOLDOWN (col4): ticks with cd>0={combat_ticks}, max={max_cd:.4f}, "
      f"sample distinct={sorted(cd_vals)[:8]}")
print(f"COL5 (unknown): distinct={sorted(c5_vals)}")
