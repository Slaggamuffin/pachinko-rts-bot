"""Live probe / regression suite for the pachinko_pybind 0.8.1 FFA-native gym obs.

Replaces audit_obs_080.py (which assumed a 2D enemy_units table and CRASHES on
0.8.1). Confirms the schema the whole RL stack is rebuilt against:

  - shapes/dtypes of every obs key at reset and mid-game
  - enemy_units axis0 == ABSOLUTE player slot (own slot's plane is all-zero)
  - resource_nodes col3=control(-1/0/1), col4=absolute owner slot (-1 unowned)
  - globals is length 11; dumps cols 7-10 over time so they can be decoded
  - info carries FFA-native rewards / ranks / bankrolls as 8-lists at terminal

    venv\\Scripts\\python -m diagnostics.audit_obs_081 [num_players] [max_ticks]

Prints a PASS/FAIL line per invariant so it doubles as a regression check to
re-run after any future pyd bump.
"""
import sys
import numpy as np
import pachinko_pybind as p

EXPECT = {
    "own_units": (512, 7),
    "enemy_units": (8, 512, 7),
    "own_buildings": (8, 13),
    "enemy_buildings": (8, 8, 13),
    "resource_nodes": (32, 5),
    "stars": (16, 5),
    "dropped_items": (32, 5),
    "globals": (11,),
}


def _fmt(a):
    return f"{a.shape} {a.dtype}"


def alive_units(plane):
    """rows with alive col (idx 6) > 0.5 in a (N,7) unit plane."""
    return int((plane[:, 6] > 0.5).sum())


def main():
    num_players = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    max_ticks = int(sys.argv[2]) if len(sys.argv) > 2 else 8000
    # no_fow=True so the (idle) probe seat P0 can SEE the builtin opponents and
    # we can confirm enemy_units populates at the right absolute slot. Under fog
    # an idle blind seat legitimately sees nothing (that is expected, not a bug).
    no_fow = (sys.argv[3] != "fog") if len(sys.argv) > 3 else True
    seed = 89000

    env = p.PachinkoEnv(num_games=1, num_players=num_players, builtin_ai=True,
                        no_fow=no_fow, base_income=5, win_condition="buildings")
    obs0, obs1 = env.reset(seed=seed)
    print(f"pachinko_pybind {getattr(p, '__version__', '?')}  "
          f"num_players={num_players}  seed={seed}\n")

    passes, fails = [], []

    def check(name, ok, detail=""):
        (passes if ok else fails).append(name)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}{'  ' + detail if detail else ''}")

    print("== obs keys / shapes (reset) ==")
    for k, exp in EXPECT.items():
        a = np.asarray(obs0[k])
        check(f"shape {k}", a.shape == exp, f"{_fmt(a)} exp {exp}")
    extra = set(obs0.keys()) - set(EXPECT)
    if extra:
        print(f"  (extra keys present: {sorted(extra)})")

    print("\n== reset invariants ==")
    check("reset own_units has 0 alive (spawn after reset)",
          alive_units(np.asarray(obs0["own_units"])) == 0,
          f"alive={alive_units(np.asarray(obs0['own_units']))}")

    # step to mid-game to populate units
    tick = 0
    skip_u = [(0, 0.0, 0.0, -1)] * 512
    noop_b = [(0, 0)] * 8
    globals_log = []
    saw_units = False
    while tick < max_ticks:
        obs0, obs1, done, info = env.step(skip_u, noop_b, skip_u, noop_b)
        tick += 1
        if tick % 500 == 0:
            globals_log.append((tick, np.asarray(obs0["globals"]).copy()))
        if tick == 1500:
            mid0, mid1 = obs0, obs1
            saw_units = True
        if done:
            break

    if saw_units:
        eu0 = np.asarray(mid0["enemy_units"])   # (8,512,7) from P0's view
        print("\n== enemy_units axis0 = absolute player slot (P0 view, tick 1500) ==")
        per_slot = [alive_units(eu0[k]) for k in range(8)]
        print(f"  alive per slot: {per_slot}")
        check("own slot (0) plane is empty in enemy_units", per_slot[0] == 0)
        check("opponent slots (1..num_players-1) populated",
              all(per_slot[k] > 0 for k in range(1, num_players)),
              f"slots 1..{num_players-1}={per_slot[1:num_players]}")
        check("slots >= num_players empty",
              all(per_slot[k] == 0 for k in range(num_players, 8)))

        # NOTE: own_units stays empty because probe seat P0 never spawns; that
        # is correct. What matters is the enemy planes populate by abs slot.

        nodes = np.asarray(mid0["resource_nodes"])
        print("\n== resource_nodes (32,5) col3=control col4=owner-slot ==")
        present = np.abs(nodes).sum(1) > 1e-6
        ctl = nodes[present][:, 3]
        owner = nodes[present][:, 4]
        print(f"  present nodes: {int(present.sum())}")
        print(f"  col3 (control) unique: {sorted(set(np.round(ctl, 3).tolist()))}")
        print(f"  col4 (owner) unique:   {sorted(set(np.round(owner, 3).tolist()))}")
        check("nodes col3 in {-1,0,1}", set(np.round(ctl).astype(int)) <= {-1, 0, 1})
        check("nodes col4 owner >= -1", owner.min() >= -1.0)

    print("\n== globals[11] over time (decode cols 7-10) ==")
    print("  tick |    0     1     2     3     4     5     6  |    7     8     9    10")
    for tk, g in globals_log[:16]:
        head = "  ".join(f"{g[i]:5.2f}" for i in range(7))
        tail = "  ".join(f"{g[i]:5.2f}" for i in range(7, 11))
        print(f"  {tk:5d} | {head}  | {tail}")

    print("\n== terminal info (FFA-native) ==")
    if done:
        # CORRECTION vs memory: these lists are length num_players, NOT always 8.
        for key in ("rewards", "ranks", "bankrolls"):
            v = info.get(key)
            print(f"  info[{key!r}] = {v}")
            check(f"info[{key!r}] is num_players-list",
                  isinstance(v, (list, tuple)) and len(v) == num_players)
        print(f"  result={info.get('result')}  "
              f"legacy reward_p0={info.get('reward_p0')} rank_p0={info.get('rank_p0')}")
    else:
        print(f"  game did not terminate within {max_ticks} ticks (tick={tick})")

    print(f"\n{'='*50}\n{len(passes)} PASS / {len(fails)} FAIL"
          + (f"  ->  FAILURES: {fails}" if fails else "  ->  ALL PASS"))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
