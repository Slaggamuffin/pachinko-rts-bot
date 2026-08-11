"""
ffa_eval.py — run N games of a bot in 8-player FFA vs 7 builtin Rust AIs and
report win rate, placement distribution, and the rank-graded reward proxy
(+100 for 1st .. -100 for 8th, linear — same scale the engine pays at terminal).

This mirrors the ONLINE field: the orchestrator lobby is currently all builtin
rust AI, so offline num_players=8 vs builtins ≈ online conditions (minus the
betting metagame, which is scripted separately in the bot).

    ./venv/bin/python diagnostics/ffa_eval.py [num_games] [start_seed] [bot_module] [num_players] [max_ticks]

bot_module defaults to mecha_slag; pass e.g. mecha_slag_dev to eval a variant.
Games stop early once seat 0's placement is decided (elimination or victory).
Writes one json line per game to stdout-friendly summary at the end.
"""
import importlib
import json
import sys
import time
import pathlib

_ROOT = pathlib.Path(__file__).resolve().parent.parent
for _d in ("agents", "harnesses"):
    sys.path.insert(0, str(_ROOT / _d))

import pachinko_pybind as p
from harness_local import wrap_state, to_cmds


def rank_reward(placement: int, n: int) -> float:
    """Engine's linear rank payout: 1st=+100, last=-100."""
    return 100.0 - (placement - 1) * 200.0 / (n - 1)


def play_one(bot_cls, seed: int, num_players: int = 8, max_ticks: int = 30000):
    env = p.PachinkoEnv(num_games=1, num_players=num_players, builtin_ai=True)
    env.reset(seed=seed, return_obs=False)
    bot = bot_cls()
    bot.on_game_start({"world_width": 2500.0, "world_height": 2500.0,
                       "num_players": num_players})
    ticks = 0
    placement = 0
    eliminated_tick = None
    for _ in range(max_ticks):
        st = env.get_state(0)
        if st["game_over"]:
            break
        # my_placement is set the moment our fate is sealed (elim or win) —
        # no need to sim the rest of the builtin-vs-builtin game.
        if st["my_placement"] > 0:
            placement = st["my_placement"]
            eliminated_tick = st["tick"]
            break
        env.step_direct(to_cmds(bot.on_tick(wrap_state(st))), None)
        ticks += 1
    st = env.get_state(0)
    if placement == 0:
        mp = st["my_placement"]
        if mp > 0:
            placement = mp
        elif st["game_over"]:
            placement = 1 if st["winner_slot"] == 0 else num_players
        else:
            # hit max_ticks with game unresolved: estimate by units alive rank
            alive = sorted(range(num_players),
                           key=lambda i: -len(env.get_state(i)["my_units"]))
            placement = alive.index(0) + 1
    return {
        "seed": seed,
        "placement": placement,
        "won": placement == 1,
        "reward": rank_reward(placement, num_players),
        "ticks": st["tick"],
        "decided_tick": eliminated_tick or st["tick"],
        "our_units": len(st["my_units"]),
        "capped": (not st["game_over"]) and st["my_placement"] <= 0,
    }


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    start = int(sys.argv[2]) if len(sys.argv) > 2 else 200000
    mod_name = sys.argv[3] if len(sys.argv) > 3 else "mecha_slag"
    num_players = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    max_ticks = int(sys.argv[5]) if len(sys.argv) > 5 else 30000

    mod = importlib.import_module(mod_name)
    bot_cls = mod.SimpleAI
    print(f"FFA eval: {n} games x {num_players}p, bot={mod_name}, "
          f"seeds {start}..{start + n - 1}", flush=True)

    t0 = time.time()
    results = []
    for i in range(n):
        r = play_one(bot_cls, start + i, num_players, max_ticks)
        results.append(r)
        print(f"  game {i+1:3}/{n} seed={r['seed']} place={r['placement']} "
              f"reward={r['reward']:+.0f} ticks={r['ticks']} "
              f"units={r['our_units']}{' CAPPED' if r['capped'] else ''} "
              f"| {time.time()-t0:.0f}s", flush=True)

    wins = sum(r["won"] for r in results)
    mean_place = sum(r["placement"] for r in results) / n
    mean_reward = sum(r["reward"] for r in results) / n
    top3 = sum(1 for r in results if r["placement"] <= 3)
    dist = {k: sum(1 for r in results if r["placement"] == k)
            for k in range(1, num_players + 1)}
    print(f"\n===== {mod_name} over {n} x {num_players}p FFA vs builtin =====")
    print(f"  WIN RATE: {wins}/{n} = {100*wins/n:.1f}%   top3: {top3}/{n}")
    print(f"  mean placement: {mean_place:.2f}   mean rank-reward: {mean_reward:+.1f}")
    print(f"  placement dist: {dist}")
    print(f"  wall time: {time.time()-t0:.0f}s")
    print("JSON:" + json.dumps({"bot": mod_name, "n": n, "start": start,
                                "wins": wins, "mean_place": mean_place,
                                "mean_reward": mean_reward, "dist": dist}))


if __name__ == "__main__":
    main()
