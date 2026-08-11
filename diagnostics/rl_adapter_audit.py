"""
rl_adapter_audit.py — detect TRAIN/SERVE SKEW in the RL serving adapter.

Training feeds the policy the engine's own gym obs (`env.get_obs(0)`).
Serving feeds it `agents/rl_online._game_state_to_raw(GameState)`, rebuilt from
`get_state(0)`. Any difference means the deployed policy sees out-of-distribution
input and silently underperforms its training-path eval — which is exactly what
happened (found 2026-08-11): own_units cols 4/5 were hardcoded to 0.

Run this after ANY pachinko-pybind bump, alongside audit_obs_081.py/smoke_081.py.

    venv\\Scripts\\python -m diagnostics.rl_adapter_audit [seed] [--decode]

--decode additionally correlates each obs column against PyUnit fields, which is
how col4=has_target / col5=attack_moving were identified (100% agreement).
"""
import collections
import sys
import pathlib

import numpy as np

_ROOT = pathlib.Path(__file__).resolve().parent.parent
for _d in ("agents", "harnesses"):
    sys.path.insert(0, str(_ROOT / _d))
sys.path.insert(0, str(_ROOT))

import pachinko_pybind as p
from harness_local import to_cmds
from mecha_slag import SimpleAI
from rl_online import _game_state_to_raw
from rl.obs import fog_filter_stars
from diagnostics.rl_ffa_eval import wrap_state

KEYS = ["own_units", "enemy_units", "own_buildings", "enemy_buildings",
        "resource_nodes", "stars", "dropped_items", "globals"]
WATCH = (400, 1200, 2400, 4000)
# fields the engine is KNOWN to encode, so a regression here fails loudly
EXPECT = {("own_units", 4): "has_target", ("own_units", 5): "attack_moving"}


def _sorted_rows(a):
    """Rows in a canonical order, so a pure permutation compares equal."""
    flat = a.reshape(-1, a.shape[-1])
    return flat[np.lexsort(tuple(flat[:, c] for c in range(flat.shape[-1] - 1, -1, -1)))]


def permutation_only(a, b):
    """True if a and b hold the SAME rows in a different order.

    The adapter packs own_units densely while the engine keeps a gapped stable
    slot table, so a positional diff flags rows that carry identical values.
    That is harmless: rl/model.py gives each token only a GROUP embedding and no
    per-slot positional encoding, so the transformer is permutation-invariant
    within a group. Only a genuine VALUE difference is train/serve skew.
    """
    if a.ndim < 2:
        return False
    return np.abs(_sorted_rows(a) - _sorted_rows(b)).max() <= 1e-4


def audit(seed, decode=False):
    env = p.PachinkoEnv(num_games=1, num_players=8, builtin_ai=True)
    env.reset(seed=seed, return_obs=False)
    bot = SimpleAI()
    bot.on_game_start({"world_width": 2500.0, "world_height": 2500.0,
                       "num_players": 8})
    failures = []
    agree = collections.Counter()
    matched = 0

    for _ in range(max(WATCH) + 1):
        st = env.get_state(0)
        if st["game_over"]:
            break
        if st["tick"] in WATCH:
            eng = env.get_obs(0)
            # The training path fog-filters the engine's god's-eye gym stars
            # (rl.obs.fog_filter_stars, cfg.fog_stars — the engine fogs
            # enemy_units but hands out every star on the map). Apply the same
            # filter here so this audit compares the obs TRAINING ACTUALLY USES
            # against serving: `stars` becomes a genuine PASS, and any FUTURE
            # star divergence is caught instead of being written off as known.
            fog_filter_stars(eng, st["visible_stars"])
            adp, _ = _game_state_to_raw(wrap_state(st), 8, 1.0)
            print(f"\n== tick {st['tick']}  own={len(st['my_units'])} "
                  f"enemy_visible={len(st['enemy_units'])} ==")
            for k in KEYS:
                a = np.asarray(eng[k], np.float32)
                b = np.asarray(adp[k], np.float32)
                if a.shape != b.shape:
                    print(f"  {k:16s} SHAPE MISMATCH {a.shape} vs {b.shape}")
                    failures.append((st["tick"], k, "shape"))
                    continue
                d = np.abs(a - b)
                n_diff = int((d > 1e-4).sum())
                if n_diff and permutation_only(a, b):
                    print(f"  [OK~ ] {k:16s} row order differs, values identical "
                          f"(permutation — model is order-invariant)")
                    continue
                status = "OK  " if n_diff == 0 else "SKEW"
                print(f"  [{status}] {k:16s} maxdiff={d.max():.4f} n_diff={n_diff}")
                if n_diff:
                    cols = [c for c in range(a.shape[-1])
                            if (np.abs(a[..., c] - b[..., c]) > 1e-4).any()]
                    print(f"         differing cols: {cols}")
                    failures.append((st["tick"], k, tuple(cols)))
            if decode:
                obs = np.asarray(eng["own_units"], np.float32)
                alive = obs[obs[:, 6] > 0.5]
                for u in st["my_units"]:
                    d2 = ((alive[:, 0]*2500 - u.x)**2 +
                          (alive[:, 1]*2500 - u.y)**2)
                    j = int(np.argmin(d2))
                    if d2[j] > 4.0:
                        continue
                    matched += 1
                    for c in range(7):
                        for f in ("has_target", "attack_moving"):
                            if abs(alive[j, c] - float(bool(getattr(u, f)))) < 1e-3:
                                agree[(c, f)] += 1
        env.step_direct(to_cmds(bot.on_tick(wrap_state(st))), None)

    if decode and matched:
        print(f"\n== column decode ({matched} matched units) ==")
        for (c, f), n in sorted(agree.items()):
            if n / matched > 0.9:
                print(f"  own_units col{c} == {f:<15} {100*n/matched:.1f}%")

    print("\n" + "=" * 50)
    if failures:
        keys = sorted({f[1] for f in failures})
        print(f"TRAIN/SERVE SKEW DETECTED in: {', '.join(keys)}")
        if "stars" in keys:
            print("  NOTE stars SHOULD now match: the engine's raw gym stars are "
                  "god's-eye, but the\n       training path rebuilds them from "
                  "visible_stars (cfg.fog_stars) and this audit\n       compares "
                  "that filtered obs. A diff here means the two encodings have "
                  "drifted\n       apart again — a REAL regression, not the old "
                  "known asymmetry.")
        for k, exp in EXPECT.items():
            if any(f[1] == k[0] and isinstance(f[2], tuple) and k[1] in f[2]
                   for f in failures):
                print(f"  NOTE {k[0]} col{k[1]} should carry '{exp}' "
                      f"— adapter is likely zeroing it")
        return 1
    print("ADAPTER FIDELITY OK — serving obs matches training obs")
    return 0


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    sys.exit(audit(int(args[0]) if args else 200001,
                   decode="--decode" in sys.argv))
