"""
bet_ab.py — A/B betting variants in ONE process so run_local_batch results are
comparable (cross-process runs drift; only same-process, same-seed comparisons
are valid). Runs the live bot, the dev bot, and a runtime never-fold variant
over identical seeds and reports chip P/L.

    ./venv/bin/python diagnostics/bet_ab.py [n_games] [base_seed] [workers]
"""
import sys
import pathlib

_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "agents"))

import pachinko_sdk as psdk
from pachinko_sdk import BetDecision
import mecha_slag
import mecha_slag_dev


class NeverFoldAI(mecha_slag.SimpleAI):
    def on_bet_action(self, obs):
        d = super().on_bet_action(obs)
        name = getattr(getattr(d, "kind", None), "name", str(getattr(d, "kind", ""))).lower()
        return BetDecision.call() if "fold" in name else d


def f_base(i):
    return {0: mecha_slag.SimpleAI(), **{s: "builtin" for s in range(1, 8)}}


def f_dev(i):
    return {0: mecha_slag_dev.SimpleAI(), **{s: "builtin" for s in range(1, 8)}}


def f_nofold(i):
    return {0: NeverFoldAI(), **{s: "builtin" for s in range(1, 8)}}


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 128
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 200000
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    print(f"bet_ab: {n} games/variant, seeds {seed}..{seed+n-1}, workers={workers}\n", flush=True)
    for label, fac in (("baseline (v9, folds)", f_base),
                       ("dev (never-fold source)", f_dev),
                       ("never-fold (runtime)", f_nofold)):
        r = psdk.run_local_batch(fac, num_players=8, n_games=n, base_seed=seed,
                                 focus_seat=0, workers=workers)
        print(f"  {label:26}: mean_net={r.mean_net():+.1f}  first={r.first_place_rate()*100:.1f}%  "
              f"counts={r.placement_counts()}", flush=True)


if __name__ == "__main__":
    main()
