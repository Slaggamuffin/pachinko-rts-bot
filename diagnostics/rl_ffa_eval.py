"""
rl_ffa_eval.py — the RL counterpart to ffa_eval.py.

Runs the RL policy in 8-player FFA vs 7 builtin Rust AIs through the SAME
serving adapter used online (agents/rl_online.RLBot: GameState -> collapse_obs/
encode_batch -> policy -> grouped SDK actions), so a pyd bump that breaks the
DEPLOYED path fails here, not in a live game. Reports the same metrics as
ffa_eval (win rate, placement distribution, rank-graded reward).

ffa_eval's harness_local.wrap_state is NOT sufficient for the RL path: the
adapter needs `owner` on enemy entities (to place them in the right per-player
obs plane) and `max_hp` on buildings. This module carries its own richer wrap.

    venv\\Scripts\\python diagnostics\\rl_ffa_eval.py [n_games] [start_seed] \\
        [ckpt] [num_players] [max_ticks] [temp]

Note 8p FFA games run ~17-21k ticks, so max_ticks must be >= ~24000.

PACHINKO_STARS_MODE (visible|gods|none) swaps which stars the policy is shown —
see STARS_MODES below. Shard it across processes and pair the results by seed
with diagnostics/paired_report.py; the per-game rows are in the `JSON:` line.
"""
import json
import os
import sys
import time
import pathlib
from types import SimpleNamespace

_ROOT = pathlib.Path(__file__).resolve().parent.parent
for _d in ("agents", "harnesses"):
    sys.path.insert(0, str(_ROOT / _d))
sys.path.insert(0, str(_ROOT))

import numpy as np
import torch

import pachinko_pybind as p
from harness_local import to_cmds
from rl_online import RLBot

# ── stars train/serve skew A/B (PACHINKO_STARS_MODE) ──────────────────────────
# The engine's gym `stars` array is NOT fog-filtered (probed 2026-08-12: at tick
# 0 it lists all 7 map stars with exact x/y/hp/tier while `visible_stars` is
# empty), whereas gym `enemy_units` matches the fog exactly. So TRAINING fed the
# policy god's-eye star intel — including star hp decay, which reveals unseen
# opponents farming across the map — that SERVING can never supply: the SDK's
# `Star` is FOW-filtered by the server, by design.
#
# These modes make that gap measurable on one harness, same policy, same seeds:
#   visible — what the deployed adapter sees today (get_state visible_stars)
#   gods    — what training saw (the engine's unfiltered gym stars)
#   none    — no stars at all (the "mask the group symmetrically" cheap fix)
STARS_MODES = ("visible", "gods", "none")
_TIER_FROM_COL = {0.0: 0, 0.5: 1, 1.0: 2}


def stars_from_gym(env):
    """Engine gym `stars` rows -> Star-alikes the adapter re-encodes IDENTICALLY.

    The adapter writes (x/2500, y/2500, hp/max_hp, tier/2, 1.0), so feeding back
    hp=col2 with max_hp=1.0 and the decoded tier reproduces the engine row
    bit-for-bit — the god's-eye arm therefore differs from the deployed arm ONLY
    in WHICH stars are present, never in how they are encoded."""
    rows = np.asarray(env.get_obs(0)["stars"], np.float32)
    out = []
    for r in rows[np.abs(rows).sum(1) > 1e-6]:
        out.append(SimpleNamespace(
            id=-1, x=float(r[0]) * 2500.0, y=float(r[1]) * 2500.0,
            hp=float(r[2]), max_hp=1.0,
            tier=_TIER_FROM_COL.get(round(float(r[3]), 1), 0)))
    return out

UTYPE = {0: "square", 1: "circle", 2: "triangle", 3: "catapult"}
KIND = {0: "squarracks", 1: "circhery", 2: "triables", 3: "hematite",
        4: "arrow_tower"}
CONTROL = {1: "own", 0: "neutral", -1: "enemy"}
UPG_IDX = ["spawn_rate", "weapon_damage", "armor", "move_speed", "mining_rate",
           "healing_aura"]


def wrap_state(st):
    """PachinkoEnv get_state dict -> SDK-GameState-alike the RL adapter accepts.
    Keeps `owner` (enemy plane assignment) and `max_hp` (hp normalization)."""
    def unit(u):
        return SimpleNamespace(
            id=u.id, x=u.x, y=u.y, unit_type=UTYPE.get(u.unit_type, "square"),
            has_target=u.has_target, attack_moving=u.attack_moving,
            target_id=u.target_id, hp=u.hp, max_hp=u.max_hp, owner=u.owner)

    def bld(b):
        return SimpleNamespace(
            id=b.id, x=b.x, y=b.y, kind=KIND.get(b.kind, "?"),
            spawn_toggle=b.spawn_toggle, spawn_progress=b.spawn_progress,
            hp=b.hp, max_hp=b.max_hp, owner=b.owner,
            upgrades={UPG_IDX[i]: lv for i, lv in enumerate(b.upgrades)})

    def node(n):
        return SimpleNamespace(x=n.x, y=n.y, richness=n.richness,
                               control=CONTROL.get(n.control, "enemy"),
                               owner_player_id=n.owner_player_id,
                               contested=n.contested)

    def star(s):
        return SimpleNamespace(id=s.id, x=s.x, y=s.y, hp=s.hp, max_hp=s.max_hp,
                               tier=s.tier)

    return SimpleNamespace(
        tick=st["tick"], resources=st["resources"],
        player_slot=st["player_slot"],
        items_collected=st.get("items_collected", 0),
        my_units=[unit(u) for u in st["my_units"]],
        my_buildings=[bld(b) for b in st["my_buildings"]],
        enemy_units=[unit(u) for u in st["enemy_units"]],
        enemy_buildings=[bld(b) for b in st["enemy_buildings"]],
        resource_nodes=[node(n) for n in st["resource_nodes"]],
        stars=[star(s) for s in st["visible_stars"]],
        dropped_items=[],
    )


def rank_reward(placement: int, n: int) -> float:
    return 100.0 - (placement - 1) * 200.0 / (n - 1)


def play_one(bot, seed, num_players=8, max_ticks=30000, stars_mode="visible"):
    env = p.PachinkoEnv(num_games=1, num_players=num_players, builtin_ai=True)
    env.reset(seed=seed, return_obs=False)
    # Same torch stream per seed, so a PAIRED A/B differs only by the treatment
    # (the policy samples at T>0; unseeded, sampling noise would swamp the delta).
    torch.manual_seed(seed)
    mi = env.map_info()
    bot.on_game_start({"world_width": mi["world_width"],
                       "world_height": mi["world_height"],
                       "num_players": num_players, "map_info": mi})
    placement, decided = 0, None
    n_cmds = 0
    for _ in range(max_ticks):
        st = env.get_state(0)
        if st["game_over"]:
            break
        if st["my_placement"] > 0:
            placement, decided = st["my_placement"], st["tick"]
            break
        gs = wrap_state(st)
        if stars_mode == "gods":
            gs.stars = stars_from_gym(env)
        elif stars_mode == "none":
            gs.stars = []
        cmds = to_cmds(bot.on_tick(gs))
        n_cmds += len(cmds)
        env.step_direct(cmds, None)
    st = env.get_state(0)
    if placement == 0:
        mp = st["my_placement"]
        if mp > 0:
            placement = mp
        elif st["game_over"]:
            placement = 1 if st["winner_slot"] == 0 else num_players
        else:
            alive = sorted(range(num_players),
                           key=lambda i: -len(env.get_state(i)["my_units"]))
            placement = alive.index(0) + 1
    return {"seed": seed, "placement": placement, "won": placement == 1,
            "reward": rank_reward(placement, num_players), "ticks": st["tick"],
            "decided_tick": decided or st["tick"],
            "our_units": len(st["my_units"]), "cmds": n_cmds,
            "capped": (not st["game_over"]) and st["my_placement"] <= 0}


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    start = int(sys.argv[2]) if len(sys.argv) > 2 else 200000
    # runs/ is gitignored — default to the checkpoint that ships with the repo
    ckpt = sys.argv[3] if len(sys.argv) > 3 else "checkpoints/champion.pt"
    num_players = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    max_ticks = int(sys.argv[5]) if len(sys.argv) > 5 else 30000
    temp = float(sys.argv[6]) if len(sys.argv) > 6 else 0.5
    stars_mode = os.environ.get("PACHINKO_STARS_MODE", "visible")
    if stars_mode not in STARS_MODES:
        sys.exit(f"PACHINKO_STARS_MODE must be one of {STARS_MODES}")

    bot = RLBot(str(_ROOT / ckpt) if not pathlib.Path(ckpt).is_absolute() else ckpt,
                temp=temp, device="cpu")
    # offline eval matches un-throttled training (see rl-online-deploy memory)
    bot.driver.rate_limit = False
    print(f"RL FFA eval: {n} games x {num_players}p, ckpt={ckpt}, T={temp}, "
          f"stars={stars_mode}, seeds {start}..{start + n - 1}", flush=True)

    t0 = time.time()
    results = []
    for i in range(n):
        r = play_one(bot, start + i, num_players, max_ticks, stars_mode)
        results.append(r)
        print(f"  game {i+1:3}/{n} seed={r['seed']} place={r['placement']} "
              f"reward={r['reward']:+.0f} ticks={r['ticks']} "
              f"units={r['our_units']} cmds={r['cmds']}"
              f"{' CAPPED' if r['capped'] else ''} | {time.time()-t0:.0f}s",
              flush=True)

    wins = sum(r["won"] for r in results)
    mean_place = sum(r["placement"] for r in results) / n
    mean_reward = sum(r["reward"] for r in results) / n
    top3 = sum(1 for r in results if r["placement"] <= 3)
    dist = {k: sum(1 for r in results if r["placement"] == k)
            for k in range(1, num_players + 1)}
    print(f"\n===== {ckpt} over {n} x {num_players}p FFA vs builtin "
          f"(stars={stars_mode}) =====")
    print(f"  WIN RATE: {wins}/{n} = {100*wins/n:.1f}%   top3: {top3}/{n}")
    print(f"  mean placement: {mean_place:.2f}   mean rank-reward: {mean_reward:+.1f}")
    print(f"  placement dist: {dist}")
    print(f"  wall time: {time.time()-t0:.0f}s")
    # per-game rows are kept so arms can be PAIRED by seed after the fact
    print("JSON:" + json.dumps({"ckpt": ckpt, "n": n, "start": start,
                                "stars_mode": stars_mode,
                                "wins": wins, "mean_place": mean_place,
                                "mean_reward": mean_reward, "dist": dist,
                                "games": results}))


if __name__ == "__main__":
    main()
