"""Generate behavior-cloning demonstrations: mecha_slag vs the built-in AI.

Drives the teacher through PachinkoEnv while translating every command it
issues into the RL policy's action-head targets (per-unit type/cell/pointer,
per-building toggle/upgrade). The env executes the teacher's EXACT float
coordinates (the ua tuples take floats), so teacher play is unimpaired; the
grid-quantized cell is recorded only as the imitation label.

Teacher commands are accumulated over each frame_skip window (last command per
unit/building wins) and attributed to the observation at the window start —
matching the cadence the RL agent acts at.

    venv\\Scripts\\python -m rl.imitate [num_games] [start_seed] [out_dir] [fow|nofow] [max_ticks]

Each episode is saved as one .npz in out_dir with raw gym obs arrays, head
targets, shaped rewards, and the terminal outcome.
"""
import os
import sys
import time

import numpy as np
import pachinko_pybind as p

# make agents/ + harnesses/ importable, same trick as the harnesses
import pathlib
_ROOT = pathlib.Path(__file__).resolve().parent.parent
for _d in ("agents", "harnesses"):
    _p = str(_ROOT / _d)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mecha_slag import SimpleAI               # noqa: E402
from harness_local import wrap_state, to_cmds  # noqa: E402

from .config import Config                    # noqa: E402
from .env_vec import potential, SKIP_UA, NOOP_BA  # noqa: E402
from .obs import (collapse_obs, enemy_row_ids, fog_filter_stars,  # noqa: E402
                  OBS_KEYS, MAX_UNITS, MAX_BLD)

UPG_TO_GYM = {"SpawnRate": 1, "WeaponDamage": 2, "Armor": 3,
              "MoveSpeed": 4, "MiningRate": 5}


def quant(x, y, G):
    """World coords -> (cell_index, cell-center normalized coords)."""
    gx = min(int(x / 2500.0 * G), G - 1)
    gy = min(int(y / 2500.0 * G), G - 1)
    return gy * G + gx, (gx + 0.5) / G, (gy + 0.5) / G


class WindowTargets:
    """Per-window accumulation of teacher commands, as head targets."""

    def __init__(self):
        self.unit = {}   # slot -> (type, cell, ptr)
        self.bld = {}    # slot -> [toggle, upgrade]

    def as_arrays(self):
        ut = np.zeros(MAX_UNITS, np.int8)
        uc = np.zeros(MAX_UNITS, np.int16)
        up = np.zeros(MAX_UNITS, np.int16)
        for s, (t, c, pt) in self.unit.items():
            ut[s], uc[s], up[s] = t, c, pt
        bt = np.zeros(MAX_BLD, np.int8)
        bu = np.zeros(MAX_BLD, np.int8)
        for s, (t, u) in self.bld.items():
            bt[s], bu[s] = t, u
        return dict(unit_type=ut, unit_cell=uc, unit_ptr=up,
                    bld_toggle=bt, bld_upgrade=bu)


def _slot_map(entities, obs_rows, alive_col=6):
    """Entity id -> OBS ROW index, matched BY POSITION. Obs rows are a stable
    slot table with gaps and slot reuse (probed: after deaths the compacted
    get_state list order stops matching alive-row order — list-order mapping
    rotated commands onto the wrong units). Both sources carry the same-tick
    exact coordinates, so nearest-position matching is unambiguous."""
    alive = np.nonzero(obs_rows[:, alive_col] > 0.5)[0]
    if len(alive) == 0:
        return {}
    pos = obs_rows[alive][:, :2] * 2500.0
    out = {}
    for e in entities:
        d2 = (pos[:, 0] - e.x) ** 2 + (pos[:, 1] - e.y) ** 2
        j = int(np.argmin(d2))
        if d2[j] < 4.0:
            out[e.id] = int(alive[j])
    return out


def translate(cmds, st, obs, window_eslot, G, window, dropped):
    """Teacher command dicts -> env step tuples + head targets into `window`.
    st: get_state(0) snapshot the commands were computed from; obs: the RAW gym
    obs at the same tick (own_units/own_buildings slot tables are stable, so own
    ids map to rows via current obs). window_eslot: {enemy entity id -> row in
    the WINDOW-START collapsed enemy table} — the collapse reorders enemies by
    distance every tick, so a pointer label must reference the window-start
    table (the obs actually stored for this training step), not the live one."""
    uslot = _slot_map(st["my_units"], obs["own_units"])
    bslot = _slot_map(st["my_buildings"], obs["own_buildings"])
    epos = {u.id: (u.x, u.y) for u in st["enemy_units"]}
    ua = list(SKIP_UA)
    ba = list(NOOP_BA)

    def set_unit(uid, atype, cell, tx, ty, ptr):
        s = uslot.get(uid)
        if s is None or s >= MAX_UNITS:
            return
        ua[s] = (atype, tx, ty, ptr)
        window.unit[s] = (atype, cell, max(ptr, 0))

    for c in cmds:
        t = c["type"]
        if t == "move":
            cell, _, _ = quant(c["x"], c["y"], G)
            set_unit(c["unit_id"], 1, cell, c["x"] / 2500.0, c["y"] / 2500.0, -1)
        elif t == "attack_move":
            cell, _, _ = quant(c["x"], c["y"], G)
            for uid in c["unit_ids"]:
                set_unit(uid, 2, cell, c["x"] / 2500.0, c["y"] / 2500.0, -1)
        elif t == "halt":
            set_unit(c["unit_id"], 3, 0, 0.0, 0.0, -1)
        elif t == "attack_unit":
            s = uslot.get(c["unit_id"])
            if s is None or s >= MAX_UNITS:
                continue
            # pointer label = target's row in the window-start collapsed enemy
            # table; if the target wasn't present at window start (spawned
            # mid-window, or beyond the 256-nearest cap) there is no valid row
            # to point at, so drop the command (both label and drive) — matches
            # the old stale-target handling.
            # env tuple always wants the RAW entity id (teacher plays fully).
            ua[s] = (4, 0.0, 0.0, c["target_id"])
            row = window_eslot.get(c["target_id"])
            if row is not None:
                window.unit[s] = (4, 0, row)      # pointer head label
            else:
                # target not in the window-start enemy table (freshly spotted
                # under fog, or beyond the 256-nearest cap) — no valid row to
                # point at. Don't lose the aggression signal: label it as an
                # attack_move toward the target's current cell instead.
                pos = epos.get(c["target_id"])
                if pos is None:
                    dropped["stale_target"] += 1
                    continue
                cell, _, _ = quant(pos[0], pos[1], G)
                window.unit[s] = (2, cell, 0)
        elif t == "toggle_spawn":
            s = bslot.get(c["building_id"])
            if s is None:
                continue
            ba[s] = ((1 if c["on"] else -1), ba[s][1])
            cur = window.bld.get(s, [0, 0])
            cur[0] = 1 if c["on"] else 2
            window.bld[s] = cur
        elif t == "upgrade":
            u = UPG_TO_GYM.get(c["upgrade"])
            s = bslot.get(c["building_id"])
            if s is None:
                continue
            if u is None:                      # HealingAura: not in gym enum
                dropped["healing_aura"] += 1
                continue
            ba[s] = (ba[s][0], u)
            cur = window.bld.get(s, [0, 0])
            cur[1] = u
            window.bld[s] = cur
    return ua, ba


def play_episode(seed, cfg, dropped):
    env = p.PachinkoEnv(num_games=1, num_players=cfg.num_players,
                        builtin_ai=True, no_fow=cfg.no_fow,
                        flat_terrain=cfg.flat_terrain,
                        starting_units=cfg.starting_units,
                        base_income=cfg.base_income,
                        win_condition=cfg.win_condition,
                        **({"starting_resources": cfg.starting_resources}
                           if cfg.starting_resources is not None else {}))
    obs0, obs1 = env.reset(seed=seed)
    # DEMOS ARE STORED, so the star filter must run BEFORE anything is collapsed:
    # the engine's gym stars are god's-eye and serving's are fog-filtered, and a
    # corpus written from the raw array trains god's-eye habits into every model
    # refit on it (obs.fog_filter_stars / cfg.fog_stars).
    if cfg.fog_stars:
        fog_filter_stars(obs0, env.get_state(0)["visible_stars"])
    mi = env.map_info()
    bot = SimpleAI()
    bot.rate_limit = cfg.teacher_rate_limit   # throttle-respecting demos (curriculum)
    bot.on_game_start({"world_width": mi["world_width"],
                       "world_height": mi["world_height"],
                       "num_players": cfg.num_players})

    steps = {k: [] for k in OBS_KEYS}
    targets = []
    rewards = []
    window = WindowTargets()
    window_c = collapse_obs(obs0)          # collapsed window-start obs (stored)
    window_eslot = {}                      # enemy id -> row in window_c enemy tbl
    phi = potential(obs0, obs1, cfg)
    done, info = False, {}

    def enemy_map(collapsed, st):
        row_ids = enemy_row_ids(collapsed["enemy_units"], st["enemy_units"])
        return {int(i): r for r, i in enumerate(row_ids) if i >= 0}

    for tick in range(cfg.max_ticks):
        st = env.get_state(0)
        # st and obs0 describe the SAME tick, so this is the fog-filtered star
        # set for the obs about to be collapsed/stored at a window boundary.
        if cfg.fog_stars:
            fog_filter_stars(obs0, st["visible_stars"])
        if tick == 0:
            window_eslot = enemy_map(window_c, st)
        elif tick % cfg.frame_skip == 0:
            # close the window: collapsed obs at window start + teacher targets
            for k in OBS_KEYS:
                steps[k].append(window_c[k].astype(np.float16))
            targets.append(window.as_arrays())
            new_phi = potential(obs0, obs1, cfg)
            rewards.append(cfg.gamma * new_phi - phi)
            phi = new_phi
            window = WindowTargets()
            window_c = collapse_obs(obs0)
            window_eslot = enemy_map(window_c, st)

        cmds_raw = bot.on_tick(wrap_state(st))
        ua, ba = translate(to_cmds(cmds_raw), st, obs0, window_eslot,
                           cfg.target_grid, window, dropped)
        obs0, obs1, done, info = env.step(ua, ba, SKIP_UA, NOOP_BA)
        if done:
            break

    # final (partial) window
    for k in OBS_KEYS:
        steps[k].append(window_c[k].astype(np.float16))
    targets.append(window.as_arrays())
    # terminal from the result string, not reward_p0 (units mode pays +100
    # to BOTH players — see env_vec.step)
    res = info.get("result") if done else None
    terminal = 1.0 if res == "p0_wins" else (-1.0 if res == "p1_wins" else 0.0)
    rewards.append(terminal + (0.0 - phi))

    T = len(targets)
    ep = {k: np.stack(v) for k, v in steps.items()}
    for key in targets[0]:
        ep[key] = np.stack([t[key] for t in targets])
    ep["reward"] = np.asarray(rewards, np.float32)
    # discounted return-to-go as the value target
    ret = np.zeros(T, np.float32)
    acc = 0.0
    for t in reversed(range(T)):
        acc = rewards[t] + cfg.gamma * acc
        ret[t] = acc
    ep["value_target"] = ret
    ep["terrain"] = np.asarray(mi["terrain"], np.uint8)
    ep["grid_wh"] = np.asarray([mi["grid_width"], mi["grid_height"]], np.int32)
    won = done and info.get("result") == "p0_wins"
    ep["won"] = np.asarray([won], bool)
    return ep, won, done


def main():
    n_games = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    start_seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    out_dir = sys.argv[3] if len(sys.argv) > 3 else "data/bc"
    os.makedirs(out_dir, exist_ok=True)

    cfg = Config()
    if len(sys.argv) > 4:
        cfg.no_fow = sys.argv[4] == "nofow"
    if len(sys.argv) > 5 and "=" not in sys.argv[5]:
        cfg.max_ticks = int(sys.argv[5])
    for kv in sys.argv[5:]:                    # trailing key=value overrides
        if "=" not in kv:
            continue
        key, val = kv.split("=", 1)
        cur = getattr(cfg, key)
        cast = type(cur) if cur is not None else str
        setattr(cfg, key, cast(val) if cast is not bool
                else val in ("1", "true", "True"))
    dropped = {"stale_target": 0, "healing_aura": 0}
    wins = 0
    t0 = time.time()
    for i in range(n_games):
        seed = start_seed + i
        ep, won, finished = play_episode(seed, cfg, dropped)
        wins += won
        np.savez_compressed(os.path.join(out_dir, f"ep_{seed:05d}.npz"), **ep)
        if (i + 1) % 10 == 0:
            print(f"{i+1:4}/{n_games} games | teacher wins {wins} "
                  f"({100*wins/(i+1):.0f}%) | {time.time()-t0:.0f}s | "
                  f"dropped {dropped}", flush=True)
    print(f"\ndone: {n_games} games, teacher win rate "
          f"{100*wins/n_games:.1f}%, dropped commands: {dropped}")


if __name__ == "__main__":
    main()
