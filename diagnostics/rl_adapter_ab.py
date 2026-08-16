"""
rl_adapter_ab.py — A/B the RL serving adapter with its train/serve skew PATCHED,
without modifying agents/rl_online.py.

Found 2026-08-11 via diagnostics/rl_adapter_audit.py. Two defects are fixable at
serving time; this module monkey-patches them so their cost can be measured
before deciding to change the deployed bot:

  A. own/enemy_units cols 4,5 are hardcoded 0.0 in _game_state_to_raw, but the
     engine encodes col4=has_target, col5=attack_moving (decoded at 100%
     agreement over 118 matched units). Serving therefore tells the policy that
     EVERY unit is idle and has no target -> it falls off-distribution and
     collapses toward emitting "skip" (median 459 cmds/game vs 2791 patched).
  B. resource_nodes padding rows: the engine writes owner=-1 in unused slots,
     the adapter leaves them all-zero, so encode_batch's presence mask
     (abs(row).sum() > 1e-6) counts 32 node tokens in training and 20 at serving.

NOT patchable here (and now FIXED on the training side instead, 2026-08-12): the
engine's gym `stars` are not fog-limited the way get_state's `visible_stars` are
(engine 6-7 stars vs adapter 0-3), so serving cannot reconstruct them. Training
now fog-filters them to match serving — rl.obs.fog_filter_stars, cfg.fog_stars —
and the cost to the pre-fix checkpoints is measured by the stars A/B in
diagnostics/rl_ffa_eval.py (PACHINKO_STARS_MODE) + diagnostics/paired_report.py.

    venv\\Scripts\\python diagnostics\\rl_adapter_ab.py N START_SEED [fixed|baseline]
"""
import os
import sys
import pathlib

_ROOT = pathlib.Path(__file__).resolve().parent.parent
for _d in ("agents", "harnesses"):
    sys.path.insert(0, str(_ROOT / _d))
sys.path.insert(0, str(_ROOT))

import rl_online
from rl_online import _game_state_to_raw as _orig, MAX_UNITS, MAX_PLAYERS, MAX_NODES


def patched(state, num_players, bankroll_norm):
    raw, row_ids = _orig(state, num_players, bankroll_norm)

    # A: restore has_target / attack_moving
    own = raw["own_units"]
    for i, u in enumerate(state.my_units[:MAX_UNITS]):
        own[i, 4] = 1.0 if getattr(u, "has_target", False) else 0.0
        own[i, 5] = 1.0 if getattr(u, "attack_moving", False) else 0.0
    en = raw["enemy_units"]
    ec = [0] * MAX_PLAYERS
    for u in state.enemy_units:
        k = int(getattr(u, "owner", -1))
        if not (0 <= k < MAX_PLAYERS) or ec[k] >= MAX_UNITS:
            continue
        en[k, ec[k], 4] = 1.0 if getattr(u, "has_target", False) else 0.0
        en[k, ec[k], 5] = 1.0 if getattr(u, "attack_moving", False) else 0.0
        ec[k] += 1

    # B: node padding rows carry owner = -1, as the engine does
    n_real = min(len(state.resource_nodes), MAX_NODES)
    raw["resource_nodes"][n_real:, 4] = -1.0
    return raw, row_ids


def main():
    mode = sys.argv[3] if len(sys.argv) > 3 else "fixed"
    if mode == "fixed":
        rl_online._game_state_to_raw = patched
        print("### ADAPTER PATCHED (cols4/5 + node padding) ###", flush=True)
    else:
        print("### BASELINE adapter (as deployed) ###", flush=True)
    # The recorded +19.7 rank-reward A/B was measured on runs/bc/bc_big4_081_e4.pt;
    # runs/ is gitignored, so the default here is the shipped checkpoint. Either
    # works — the A/B only needs BOTH arms on the SAME weights. Override with
    # PACHINKO_RL_CKPT to reproduce the original numbers.
    ckpt = os.environ.get("PACHINKO_RL_CKPT", "checkpoints/champion.pt")
    sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2],
                ckpt, "8", "30000", "0.5"]
    from diagnostics.rl_ffa_eval import main as run
    run()


if __name__ == "__main__":
    main()
