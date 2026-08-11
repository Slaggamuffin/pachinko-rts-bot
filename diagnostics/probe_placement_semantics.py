"""Probe: is my_placement elimination-order or score-based? Idle seat 0, full
builtin-vs-builtin game; record each seat's building-death tick vs final rank.
    ./venv/bin/python diagnostics/probe_placement_semantics.py [seed]
"""
import sys
import pachinko_pybind as p

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 200014
env = p.PachinkoEnv(num_games=1, num_players=8, builtin_ai=True)
env.reset(seed=seed, return_obs=False)
elim = {}
t = 0
while True:
    st = env.get_state(0)
    if st["game_over"]:
        break
    for i in range(8):
        if i not in elim:
            si = env.get_state(i)
            if not si["my_buildings"]:
                elim[i] = si["tick"]
    env.step_direct([], None)
    t += 1
    if t > 40000:
        break

print("final tick", env.get_state(0)["tick"], "winner", env.get_state(0)["winner_slot"])
print("finishing_ranks (seat0 view):", env.get_state(0)["finishing_ranks"])
for i in range(8):
    si = env.get_state(i)
    print(f"seat {i}: place={si['my_placement']} elim_tick={elim.get(i)}")
