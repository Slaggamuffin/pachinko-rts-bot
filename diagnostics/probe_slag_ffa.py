"""Measure mecha_slag's OWN 8-player FFA first-place rate (the DAgger ceiling).

Drives mecha_slag as P0 vs 7 builtin AIs at num_players=8, reads info['ranks'][0]
at terminal. If teacher_ffa > champion_ffa, DAgger-at-8p can lift the clone; if the
clone already >= teacher, use self-play instead.

    venv\\Scripts\\python -m diagnostics.probe_slag_ffa [num_games] [base_income]
"""
import sys
import pathlib
import numpy as np
import pachinko_pybind as p

_ROOT = pathlib.Path(__file__).resolve().parent.parent
for _d in ("agents", "harnesses"):
    s = str(_ROOT / _d)
    if s not in sys.path:
        sys.path.insert(0, s)
from mecha_slag import SimpleAI                     # noqa: E402
from harness_local import wrap_state, to_cmds       # noqa: E402
from rl.imitate import translate, WindowTargets     # noqa: E402
from rl.env_vec import SKIP_UA, NOOP_BA             # noqa: E402


def run_game(seed, num_players=8, base_income=0, max_ticks=30000):
    env = p.PachinkoEnv(num_games=1, num_players=num_players, builtin_ai=True,
                        no_fow=False, base_income=base_income,
                        win_condition="buildings")
    obs0, obs1 = env.reset(seed=seed)
    mi = env.map_info()
    bot = SimpleAI()
    bot.on_game_start({"world_width": mi["world_width"],
                       "world_height": mi["world_height"],
                       "num_players": num_players})
    dropped = {"stale_target": 0, "healing_aura": 0}
    done, info = False, {}
    for tick in range(max_ticks):
        st = env.get_state(0)
        cmds = to_cmds(bot.on_tick(wrap_state(st)))
        # weslot={} is fine: driving uses the raw target_id; the map only affects
        # the (discarded) pointer label. Throwaway window.
        ua, ba = translate(cmds, st, obs0, {}, 64, WindowTargets(), dropped)
        obs0, obs1, done, info = env.step(ua, ba, SKIP_UA, NOOP_BA)
        if done:
            break
    ranks = info.get("ranks")
    return (int(ranks[0]) if ranks else -1), tick, done


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    base_income = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    ranks = []
    for i in range(n):
        rank, tick, done = run_game(89000 + i, base_income=base_income)
        ranks.append(rank)
        firsts = sum(1 for r in ranks if r == 1)
        print(f"game {i+1:2d}: rank={rank} ticks={tick} done={done}  | "
              f"1st so far {firsts}/{len(ranks)}", flush=True)
    ranks = np.array(ranks)
    print(f"\nmecha_slag @ 8p FFA bi{base_income}, {n} games:")
    print(f"  1st-place rate: {int((ranks==1).sum())}/{n} = "
          f"{100*(ranks==1).mean():.1f}%  (random 12.5%)")
    print(f"  avg rank: {ranks[ranks>0].mean():.2f} / 8")
    print(f"  rank hist: {np.bincount(ranks[ranks>0], minlength=9)[1:].tolist()}")


if __name__ == "__main__":
    main()
