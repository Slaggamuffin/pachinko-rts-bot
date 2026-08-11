"""
batch_eval.py — run N 1v1 games of our bot vs the engine's built-in Rust AI and
report the win-rate + summary stats. Each game uses a different seed (map).

    ./venv/bin/python diagnostics/batch_eval.py [num_games] [start_seed]

Note: the built-in AI runs in-engine on FULL state while our bot is FOW-limited,
so this is the harder-than-fair matchup; it also doesn't exercise the (online-only)
betting/fold logic. It's a pure RTS-strength check vs the real Rust AI.
"""
import sys
import time
import pathlib
_ROOT = pathlib.Path(__file__).resolve().parent.parent
for _d in ("agents", "harnesses"):
    sys.path.insert(0, str(_ROOT / _d))

import pachinko_pybind as p
from mecha_slag import SimpleAI
from harness_local import wrap_state, to_cmds


def play_one(seed: int, max_ticks: int = 9000):
    env = p.PachinkoEnv(num_games=1, builtin_ai=True)
    env.reset(seed=seed, return_obs=False)
    bot = SimpleAI()
    bot.on_game_start({"world_width": 2500.0, "world_height": 2500.0, "num_players": 2})
    ticks = 0
    for _ in range(max_ticks):
        env.step_direct(to_cmds(bot.on_tick(wrap_state(env.get_state(0)))), None)
        ticks += 1
        if env.get_state(0)["game_over"]:
            break
    s0, s1 = env.get_state(0), env.get_state(1)
    won = s0["winner_slot"] == 0
    return {
        "seed": seed, "won": won, "ticks": ticks,
        "over": s0["game_over"],
        "our_units": len(s0["my_units"]), "ai_units": len(s1["my_units"]),
    }


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    start = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    print(f"Running {n} games: our bot vs built-in Rust AI (seeds {start}..{start+n-1})\n", flush=True)

    t0 = time.time()
    results = []
    for i in range(n):
        r = play_one(start + i)
        results.append(r)
        if (i + 1) % 10 == 0:
            wins = sum(x["won"] for x in results)
            print(f"  {i+1:3}/{n} done | wins so far: {wins} ({100*wins/(i+1):.0f}%) "
                  f"| {time.time()-t0:.0f}s elapsed", flush=True)

    wins = sum(r["won"] for r in results)
    unfinished = sum(1 for r in results if not r["over"])
    avg_ticks = sum(r["ticks"] for r in results) / n
    avg_our = sum(r["our_units"] for r in results) / n
    avg_ai = sum(r["ai_units"] for r in results) / n
    print(f"\n===== RESULTS over {n} games vs built-in Rust AI =====")
    print(f"  WIN RATE: {wins}/{n} = {100*wins/n:.1f}%")
    print(f"  avg game length: {avg_ticks:.0f} ticks   unfinished (hit cap): {unfinished}")
    print(f"  avg final army — ours: {avg_our:.1f}   builtin: {avg_ai:.1f}")
    print(f"  total wall time: {time.time()-t0:.0f}s")
    won_seeds = [r["seed"] for r in results if r["won"]]
    print(f"  won seeds: {won_seeds}")


if __name__ == "__main__":
    main()
