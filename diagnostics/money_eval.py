"""
money_eval.py — evaluate a bot's REAL credit outcome offline via the SDK's
built-in full-lifecycle simulator (pachinko_sdk.run_local_batch): mulligan ->
pre-game betting -> RTS -> mid-game betting -> settlement. Built-in-AI seats
bet with the SAME ranked logic used online, so chip economics match live play.

Unlike diagnostics/ffa_eval.py (RTS placement only, money-blind), this reports
mean net chips per game — the quantity the /loop is actually optimizing.

    ./venv/bin/python diagnostics/money_eval.py [n_games] [base_seed] [bot_module] [num_players] [workers]

bot_module defaults to mecha_slag. Seat 0 = our bot, seats 1..N-1 = built-in AI.
"""
import importlib
import sys
import time
import pathlib

_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "agents"))

import pachinko_sdk as psdk

# Module-level so run_local_batch's process pool can pickle it (workers > 1).
_BOT_MODULE = "mecha_slag"
_NUM_PLAYERS = 8


def _factory(game_index):
    mod = importlib.import_module(_BOT_MODULE)
    seats = {0: mod.SimpleAI()}
    for i in range(1, _NUM_PLAYERS):
        seats[i] = "builtin"
    return seats


def main():
    global _BOT_MODULE, _NUM_PLAYERS
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    base_seed = int(sys.argv[2]) if len(sys.argv) > 2 else 200000
    _BOT_MODULE = sys.argv[3] if len(sys.argv) > 3 else "mecha_slag"
    _NUM_PLAYERS = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    workers = int(sys.argv[5]) if len(sys.argv) > 5 else 4

    print(f"money_eval: {n} games x {_NUM_PLAYERS}p, bot={_BOT_MODULE}, "
          f"seeds {base_seed}..{base_seed + n - 1}, workers={workers}", flush=True)
    t0 = time.time()
    res = psdk.run_local_batch(
        _factory, num_players=_NUM_PLAYERS, n_games=n, base_seed=base_seed,
        focus_seat=0, workers=workers,
    )
    dt = time.time() - t0

    mean_net = res.mean_net()
    total_net = res.total_net()
    first_rate = res.first_place_rate()
    podium = res.podium_rate()
    avg_place = res.avg_placement()
    counts = res.placement_counts()
    print(f"\n===== {_BOT_MODULE} over {n} x {_NUM_PLAYERS}p FFA (SDK full sim) =====")
    print(f"  MEAN NET CHIPS/game: {mean_net:+.1f}   TOTAL NET: {total_net:+.0f}")
    print(f"  first-place rate: {100*first_rate:.1f}%   "
          f"podium(top3): {100*podium:.1f}%   avg place: {avg_place:.2f}")
    print(f"  placement counts: {counts}")
    print(f"  wall time: {dt:.0f}s ({dt/n:.1f}s/game)")
    print(f"JSON:{{'bot':'{_BOT_MODULE}','n':{n},'base_seed':{base_seed},"
          f"'mean_net':{mean_net},'total_net':{total_net},"
          f"'first_rate':{first_rate},'avg_place':{avg_place}}}")


if __name__ == "__main__":
    main()
