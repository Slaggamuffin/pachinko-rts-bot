"""DAgger: roll out the CURRENT policy (sampled), label every visited state
with the teacher (mecha_slag), and save imitate-format episodes so rl.bc can
retrain the prior on the mixed dataset. Fixes the covariate shift that leaves
the BC clone far below teacher strength (v12: clone ~3% vs teacher 83%).

    venv\\Scripts\\python -m rl.dagger CKPT NUM_GAMES START_SEED OUT_DIR [key=value ...]

The teacher bot runs on_tick every tick (its internal wave/timer state stays
coherent) but its commands are only recorded as labels; the policy's actions
(issued once per frame_skip window, like training) drive the sim.
"""
import os
import sys
import time

import numpy as np
import torch
import pachinko_pybind as p

import pathlib
_ROOT = pathlib.Path(__file__).resolve().parent.parent
for _d in ("agents", "harnesses"):
    _p = str(_ROOT / _d)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mecha_slag import SimpleAI               # noqa: E402
from harness_local import wrap_state, to_cmds  # noqa: E402

from .config import Config                    # noqa: E402
from .env_vec import potential, SKIP_UA, NOOP_BA, TOGGLE_CODE  # noqa: E402
from .imitate import WindowTargets, translate  # noqa: E402
from .model import Policy, masked_categorical  # noqa: E402
from .obs import (collapse_obs, enemy_row_ids, encode_batch,   # noqa: E402
                  fog_filter_stars, terrain_plane, OBS_KEYS)
from .ppo import to_device                    # noqa: E402

TEMP = 1.0    # rollout sampling temperature (set via temp=X CLI override)


def _enemy_map(collapsed, st):
    """enemy entity id -> row in the collapsed enemy table (window-start)."""
    row_ids = enemy_row_ids(collapsed["enemy_units"], st["enemy_units"])
    return {int(i): r for r, i in enumerate(row_ids) if i >= 0}


def _policy_cmds(actions, enc, enemy_ids, G):
    ua = list(SKIP_UA)
    for i in np.nonzero(enc["own_units_mask"][0])[0]:
        at = int(actions["unit_type"][0, i])
        if at == 0:
            continue
        if at == 4:
            tid = int(enemy_ids[int(actions["unit_ptr"][0, i])])
            if tid < 0:
                continue
            ua[i] = (4, 0.0, 0.0, tid)
            continue
        cell = int(actions["unit_cell"][0, i])
        ua[i] = (at, (cell % G + 0.5) / G, (cell // G + 0.5) / G, -1)
    ba = list(NOOP_BA)
    for j in np.nonzero(enc["own_buildings_mask"][0])[0]:
        ba[j] = (TOGGLE_CODE[int(actions["bld_toggle"][0, j])],
                 int(actions["bld_upgrade"][0, j]))
    return ua, ba


def play_episode(seed, cfg, policy, device, dropped):
    env = p.PachinkoEnv(num_games=1, num_players=cfg.num_players,
                        builtin_ai=True, no_fow=cfg.no_fow,
                        flat_terrain=cfg.flat_terrain,
                        starting_units=cfg.starting_units,
                        base_income=cfg.base_income,
                        win_condition=cfg.win_condition,
                        **({"starting_resources": cfg.starting_resources}
                           if cfg.starting_resources is not None else {}))
    obs0, obs1 = env.reset(seed=seed)
    # Fog-filter the god's-eye gym stars BEFORE the first collapse: DAgger both
    # STORES these obs and FEEDS them to the rollout policy, so an unfiltered
    # array would put the policy off-distribution AND bake the leak into the
    # corrective corpus (obs.fog_filter_stars / cfg.fog_stars).
    if cfg.fog_stars:
        fog_filter_stars(obs0, env.get_state(0)["visible_stars"])
    mi = env.map_info()
    terrain = terrain_plane(mi, cfg.plane_size)[None]
    bot = SimpleAI()
    bot.rate_limit = cfg.teacher_rate_limit   # throttle-respecting teacher labels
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
    ua_pol, ba_pol = list(SKIP_UA), list(NOOP_BA)

    for tick in range(cfg.max_ticks):
        fresh = tick % cfg.frame_skip == 0
        st = env.get_state(0)
        # st and obs0 are the same tick — filter before the obs is collapsed for
        # storage or encoded for the rollout policy.
        if cfg.fog_stars:
            fog_filter_stars(obs0, st["visible_stars"])
        if fresh:
            if tick > 0:
                for k in OBS_KEYS:
                    steps[k].append(window_c[k].astype(np.float16))
                targets.append(window.as_arrays())
                new_phi = potential(obs0, obs1, cfg)
                rewards.append(cfg.gamma * new_phi - phi)
                phi = new_phi
                window = WindowTargets()
                window_c = collapse_obs(obs0)
            window_eslot = _enemy_map(window_c, st)
            enc = encode_batch([window_c], terrain, cfg.plane_size)
            with torch.no_grad():
                if TEMP == 1.0:
                    actions, _, _ = policy.act(to_device(enc, device))
                else:
                    heads = policy._heads(to_device(enc, device))
                    G = cfg.target_grid

                    def pick(key):
                        lg, mask = heads[key]
                        return masked_categorical(lg / TEMP, mask).sample()

                    actions = {"unit_type": pick("type"),
                               "unit_cell": pick("cy") * G + pick("cx"),
                               "unit_ptr": pick("ptr"),
                               "bld_toggle": pick("toggle"),
                               "bld_upgrade": pick("upg")}
            actions = {k: v.cpu().numpy() for k, v in actions.items()}
            enemy_ids = enemy_row_ids(window_c["enemy_units"], st["enemy_units"])
            ua_pol, ba_pol = _policy_cmds(actions, enc, enemy_ids,
                                          cfg.target_grid)

        cmds_raw = bot.on_tick(wrap_state(st))
        # labels only — the returned exec tuples are discarded
        translate(to_cmds(cmds_raw), st, obs0, window_eslot, cfg.target_grid,
                  window, dropped)
        obs0, obs1, done, info = env.step(ua_pol if fresh else SKIP_UA,
                                          ba_pol if fresh else NOOP_BA,
                                          SKIP_UA, NOOP_BA)
        if done:
            break

    for k in OBS_KEYS:
        steps[k].append(window_c[k].astype(np.float16))
    targets.append(window.as_arrays())
    res = info.get("result") if done else None
    terminal = 1.0 if res == "p0_wins" else (-1.0 if res == "p1_wins" else 0.0)
    rewards.append(terminal + (0.0 - phi))

    T = len(targets)
    ep = {k: np.stack(v) for k, v in steps.items()}
    for key in targets[0]:
        ep[key] = np.stack([t[key] for t in targets])
    ep["reward"] = np.asarray(rewards, np.float32)
    ret = np.zeros(T, np.float32)
    acc = 0.0
    for t in reversed(range(T)):
        acc = rewards[t] + cfg.gamma * acc
        ret[t] = acc
    ep["value_target"] = ret
    ep["terrain"] = np.asarray(mi["terrain"], np.uint8)
    ep["grid_wh"] = np.asarray([mi["grid_width"], mi["grid_height"]], np.int32)
    won = done and res == "p0_wins"
    ep["won"] = np.asarray([won], bool)
    return ep, won, done


def main():
    ckpt_path = sys.argv[1]
    n_games = int(sys.argv[2])
    start_seed = int(sys.argv[3])
    out_dir = sys.argv[4]
    os.makedirs(out_dir, exist_ok=True)

    cfg = Config()
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    for k, v in ck.get("cfg", {}).items():
        if hasattr(cfg, k) and k not in ("num_envs", "seed", "run_dir"):
            setattr(cfg, k, v)
    global TEMP
    for kv in sys.argv[5:]:
        if "=" not in kv:
            continue
        key, val = kv.split("=", 1)
        if key == "temp":                      # rollout sampling temperature
            TEMP = float(val)
            continue
        cur = getattr(cfg, key)
        cast = type(cur) if cur is not None else str
        setattr(cfg, key, cast(val) if cast is not bool
                else val in ("1", "true", "True"))

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    policy = Policy(cfg).to(device)
    policy.load_state_dict(ck["policy"])
    policy.eval()

    dropped = {"stale_target": 0, "healing_aura": 0}
    wins = 0
    t0 = time.time()
    for i in range(n_games):
        seed = start_seed + i
        ep, won, _ = play_episode(seed, cfg, policy, device, dropped)
        wins += won
        np.savez_compressed(os.path.join(out_dir, f"ep_{seed:05d}.npz"), **ep)
        if (i + 1) % 10 == 0:
            print(f"{i+1:4}/{n_games} | policy wins {wins} "
                  f"({100*wins/(i+1):.0f}%) | {time.time()-t0:.0f}s | "
                  f"dropped {dropped}", flush=True)
    print(f"\ndone: {n_games} DAgger games, policy win rate "
          f"{100*wins/n_games:.1f}%")


if __name__ == "__main__":
    main()
