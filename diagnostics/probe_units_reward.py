"""Minimal repro: in win_condition='units' mode, terminal info pays
reward_p0=+100 / rank_p0=1 regardless of which player actually won.

Both players scripted (builtin_ai=False): p0 attacks, p1 does nothing,
so p0 wins deterministically. Then we inspect the terminal info dict.
"""
import sys
import pachinko_pybind as p

MAX_UNITS = 32
SKIP = [(0, 0.0, 0.0, -1)] * MAX_UNITS
NOOP_B = [(0, 0)] * MAX_UNITS

def alive_ids(env, player):
    st = env.get_state(player)
    return [(u.id, u.x, u.y) for u in st["enemy_units"]]

def run(attacker):
    """attacker: 0 -> p0 wins, 1 -> p1 wins. Returns terminal info."""
    env = p.PachinkoEnv(num_games=1, builtin_ai=False, no_fow=True,
                        flat_terrain=True, starting_units=12,
                        win_condition='units')
    env.reset(seed=1234)
    for tick in range(30000):
        ua0, ua1 = list(SKIP), list(SKIP)
        if tick % 40 == 0:
            enemies = alive_ids(env, attacker)
            if enemies:
                tid = enemies[0][0]
                atk = [(4, 0.0, 0.0, tid)] * MAX_UNITS
                if attacker == 0:
                    ua0 = atk
                else:
                    ua1 = atk
        obs0, obs1, done, info = env.step(ua0, NOOP_B, ua1, NOOP_B)
        if done:
            print(f"--- attacker=p{attacker}, game ended at tick {tick} ---")
            print("result:", info.get("result"))
            for k in sorted(info):
                if k != "result":
                    print(f"  {k}: {info[k]}")
            return info
    print(f"--- attacker=p{attacker}: NO terminal in 30000 ticks ---")
    return None

if __name__ == "__main__":
    i0 = run(0)   # p0 wins
    i1 = run(1)   # p1 wins
    if i0 and i1:
        same = (i0.get("reward_p0") == i1.get("reward_p0")
                and i0.get("rank_p0") == i1.get("rank_p0"))
        print()
        print("BUG CONFIRMED" if same else "payouts differ (bug not reproduced)")
        print(f"p0 won : reward_p0={i0.get('reward_p0')} rank_p0={i0.get('rank_p0')}")
        print(f"p0 LOST: reward_p0={i1.get('reward_p0')} rank_p0={i1.get('rank_p0')}")
