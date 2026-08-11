"""
raise_sweep.py — sweep MAX_RAISE_FRACTION (pot-building aggression) on the v10
never-fold bot, via the SDK full sim, in one process. Since we win ~90% vs the
builtin field, bigger pots should net more — bounded by the downside in the
~10% we lose. Finds the money-maximising cap.

Factories set the module constant inside each worker before building the bot
(run_local_batch forks fresh imports; a parent monkeypatch wouldn't propagate).

    ./venv/bin/python diagnostics/raise_sweep.py [n_games] [base_seed] [workers]
"""
import sys
import pathlib

_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "agents"))

import pachinko_sdk as psdk
import mecha_slag


def _make(frac):
    def factory(i):
        mecha_slag.MAX_RAISE_FRACTION = frac
        return {0: mecha_slag.SimpleAI(), **{s: "builtin" for s in range(1, 8)}}
    return factory


# Module-level named factories so the process pool can pickle them.
def f040(i): return _make(0.40)(i)
def f060(i): return _make(0.60)(i)
def f080(i): return _make(0.80)(i)
def f100(i): return _make(1.00)(i)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 128
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 200000
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    print(f"raise_sweep: {n} games/variant, seeds {seed}..{seed+n-1}, workers={workers}\n", flush=True)
    for frac, fac in ((0.40, f040), (0.60, f060), (0.80, f080), (1.00, f100)):
        r = psdk.run_local_batch(fac, num_players=8, n_games=n, base_seed=seed,
                                 focus_seat=0, workers=workers)
        print(f"  MAX_RAISE_FRACTION={frac:.2f}: mean_net={r.mean_net():+.1f}  "
              f"first={r.first_place_rate()*100:.1f}%  counts={r.placement_counts()}", flush=True)


if __name__ == "__main__":
    main()
