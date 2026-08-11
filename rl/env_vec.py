"""Vectorized wrapper around M independent PachinkoEnv instances.

Each policy step = `frame_skip` sim ticks (commands are issued on the first
tick; units keep executing orders during the skipped ticks). Episodes are
single RTS games (num_games=1) vs the built-in AI; finished envs auto-reset.

Reward = terminal win/loss (info reward_p0 / 100 -> +-1) plus potential-based
shaping gamma*phi(s') - phi(s) with phi(terminal)=0, where phi measures army
HP, military-building HP, and node control differentials.
"""
import numpy as np
import pachinko_pybind as p

from .obs import (encode_batch, collapse_obs, enemy_row_ids, fog_filter_stars,
                  terrain_plane, MAX_UNITS, MAX_ENEMY, MAX_BLD)

SKIP_UA = [(0, 0.0, 0.0, -1)] * MAX_UNITS
NOOP_BA = [(0, 0)] * MAX_BLD
TOGGLE_CODE = {0: 0, 1: 1, 2: -1}


def army(units):
    return float((units[:, 3] * (units[:, 6] > 0.5)).sum())


def potential(obs0, obs1, cfg):
    """phi(s) mirroring the engine's display `score`: relative shares of army
    HP, military-building HP, and node control, each in [-1, 1]. Computed from
    GROUND TRUTH — each player's OWN entities from their own obs — never from
    the fog-filtered enemy view (an unseen enemy counted as zero rewards
    blindness and punishes scouting). The trainer computes reward, so
    privileged state is fine; the policy still only sees obs0."""
    def mil_hp(blds):
        kinds = np.rint(blds[:, 2] * 4)
        mil = (kinds <= 2) & (blds[:, 6] > 0.5)
        return float((blds[:, 3] * mil).sum())

    def share(mine, theirs):
        return (mine - theirs) / max(mine + theirs, 1e-6)

    def approach(units0, units1):
        # coords are /2500-normalized, so the map diagonal is sqrt(2)
        a0 = units0[units0[:, 6] > 0.5][:, :2]
        a1 = units1[units1[:, 6] > 0.5][:, :2]
        if not len(a0) or not len(a1):
            return 0.0
        d = np.sqrt(((a0[:, None, :] - a1[None, :, :]) ** 2).sum(-1))
        return 1.0 - float(d.min(axis=1).mean()) / 1.4142

    nodes = obs0["resource_nodes"]           # nodes are always visible
    present = np.abs(nodes).sum(axis=1) > 1e-6
    n_nodes = max(int(present.sum()), 1)
    node_ctl = float((nodes[:, 3] * present).sum()) / n_nodes  # already a share
    return (cfg.shape_army * share(army(obs0["own_units"]),
                                   army(obs1["own_units"]))
            + cfg.shape_buildings * share(mil_hp(obs0["own_buildings"]),
                                          mil_hp(obs1["own_buildings"]))
            + cfg.shape_nodes * node_ctl
            + cfg.shape_approach * approach(obs0["own_units"],
                                            obs1["own_units"]))


class VecPachinko:
    def __init__(self, cfg):
        self.cfg = cfg
        self.envs = [
            p.PachinkoEnv(num_games=1, num_players=cfg.num_players,
                          builtin_ai=True, no_fow=cfg.no_fow,
                          flat_terrain=cfg.flat_terrain,
                          starting_units=cfg.starting_units,
                          base_income=cfg.base_income,
                          win_condition=cfg.win_condition,
                          **({"starting_resources": cfg.starting_resources}
                             if cfg.starting_resources is not None else {}))
            for _ in range(cfg.num_envs)
        ]
        self.M = cfg.num_envs
        self._seed_counter = cfg.seed
        self.terrain = np.zeros((self.M, cfg.plane_size, cfg.plane_size), np.float32)
        self.phi = np.zeros(self.M, np.float32)
        self.enemy_hp = np.zeros(self.M, np.float32)   # for shape_damage
        self.enemy_hp0 = np.ones(self.M, np.float32)
        self.ticks = np.zeros(self.M, np.int64)
        self.ep_return = np.zeros(self.M, np.float32)
        # canonical per-env obs is the FFA-COLLAPSED dict (obs.collapse_obs):
        # encode_batch and the enemy-id table both index the same collapsed
        # enemy table, so the pointer head's row lines up with the engine id.
        self._last_obs = [None] * self.M
        # attack_unit's target_slot is a RAW ENTITY ID (probed), so the pointer
        # head's collapsed enemy row is converted to an id before the engine.
        self._enemy_ids = [np.full(MAX_ENEMY, -1, np.int64) for _ in range(self.M)]
        # per-env command-rate token bucket (see _throttle); starts full
        self.tokens = np.full(self.M, cfg.cmd_bucket_cap, np.float32)

    def _reset_one(self, m):
        env = self.envs[m]
        obs0, obs1 = env.reset(seed=self._seed_counter)
        self._seed_counter += 1
        self.terrain[m] = terrain_plane(env.map_info(), self.cfg.plane_size)
        self.phi[m] = potential(obs0, obs1, self.cfg)
        # starting_units spawn AFTER reset — the reset obs has ZERO alive
        # units, so this baseline must be a running max (floored at 1.0), not
        # the reset snapshot: normalizing by the snapshot paid ~300k reward
        # per kill and destroyed run v5.
        self.enemy_hp[m] = army(obs1["own_units"])
        self.enemy_hp0[m] = max(self.enemy_hp[m], 1.0)
        self.ticks[m] = 0
        self.ep_return[m] = 0.0
        self.tokens[m] = self.cfg.cmd_bucket_cap
        self._absorb(m, obs0)

    def _absorb(self, m, obs0):
        """Take a fresh raw obs0 as the env's canonical (collapsed) observation.

        One get_state(0) call serves both jobs that need it, since it is the
        expensive part of the loop:
          * fog-filtering `stars` (cfg.fog_stars) — the engine's gym stars are
            god's-eye and serving's are not, so training on the raw array bakes
            in privileged info (see obs.fog_filter_stars);
          * the collapsed-enemy-row -> raw entity id table, matched BY POSITION
            (obs.enemy_row_ids). The collapse reorders enemies by distance every
            step, so this must be rebuilt from the SAME collapsed table
            encode_batch embeds — the one set just below.
        """
        st = self.envs[m].get_state(0)
        if self.cfg.fog_stars:
            fog_filter_stars(obs0, st["visible_stars"])
        self._last_obs[m] = collapse_obs(obs0)
        self._enemy_ids[m] = enemy_row_ids(self._last_obs[m]["enemy_units"],
                                           st["enemy_units"])

    def reset(self):
        for m in range(self.M):
            self._reset_one(m)
        return self._encode()

    def _encode(self):
        return encode_batch(self._last_obs, self.terrain, self.cfg.plane_size)

    def _throttle(self, m, ua, ba):
        """Token-bucket command-rate limit matching the online server + the
        rl_online.py dispatcher (10 cmd/s, burst cap, 24 ticks/s). CRUCIAL: the
        server counts GROUPED commands — units sharing an (action, target) are ONE
        command (one MoveGroup/AttackMoveGroup/AttackGroup), so N units to one cell
        cost 1 token, not N. We group ua the same way, and if over budget drop whole
        groups (buildings first, then groups by size desc, per rl_online prio);
        dropped groups' units revert to skip (engine orders persist, so safe).
        cap<=0 disables it. Makes training match deployment."""
        cap = self.cfg.cmd_bucket_cap
        if cap <= 0:
            return ua, ba
        self.tokens[m] = min(cap, self.tokens[m]
                             + self.cfg.frame_skip * self.cfg.cmd_refill_per_tick)
        budget = int(self.tokens[m])
        groups = {}                          # (action,target) -> [unit slots]
        for i, c in enumerate(ua):
            at = c[0]
            if at == 0:
                continue
            if at in (1, 2):                 # move / attack_move grouped by cell
                key = (at, c[1], c[2])
            elif at == 4:                    # attack_unit grouped by target id
                key = (4, c[3])
            else:                            # halt (3): one command per unit
                key = (3, i)
            groups.setdefault(key, []).append(i)
        bld_idx = [j for j, c in enumerate(ba) if c[0] != 0 or c[1] != 0]
        n = len(groups) + len(bld_idx)
        if n <= budget:
            self.tokens[m] -= n
            return ua, ba
        keep_bld = bld_idx[:budget]
        rem = max(0, budget - len(keep_bld))
        keep_groups = sorted(groups.values(), key=lambda u: -len(u))[:rem]
        self.tokens[m] -= (len(keep_bld) + len(keep_groups))
        ua2, ba2 = list(SKIP_UA), list(NOOP_BA)
        for grp in keep_groups:
            for i in grp:
                ua2[i] = ua[i]
        for j in keep_bld:
            ba2[j] = ba[j]
        return ua2, ba2

    def _build_cmds(self, m, actions, alive_units, alive_blds):
        G = self.cfg.target_grid
        enemy_ids = self._enemy_ids[m]
        ua = list(SKIP_UA)
        for i in np.nonzero(alive_units)[0]:
            at = int(actions["unit_type"][m, i])
            if at == 0:
                continue
            if at == 4:
                tid = int(enemy_ids[int(actions["unit_ptr"][m, i])])
                if tid < 0:
                    continue                     # dead/padded slot -> skip
                ua[i] = (4, 0.0, 0.0, tid)
                continue
            cell = int(actions["unit_cell"][m, i])
            tx = (cell % G + 0.5) / G
            ty = (cell // G + 0.5) / G
            ua[i] = (at, tx, ty, -1)
        ba = list(NOOP_BA)
        for j in np.nonzero(alive_blds)[0]:
            ba[j] = (TOGGLE_CODE[int(actions["bld_toggle"][m, j])],
                     int(actions["bld_upgrade"][m, j]))
        return ua, ba

    def step(self, actions, enc):
        """actions: dict of (M, ...) int arrays from Policy.act (on CPU).
        enc: the encoded batch these actions were sampled from (for masks).
        Returns (next_enc, rewards, dones, infos)."""
        cfg = self.cfg
        rewards = np.zeros(self.M, np.float32)
        dones = np.zeros(self.M, bool)
        infos = []
        for m in range(self.M):
            env = self.envs[m]
            ua, ba = self._build_cmds(m, actions,
                                      enc["own_units_mask"][m],
                                      enc["own_buildings_mask"][m])
            ua, ba = self._throttle(m, ua, ba)
            done, info = False, {}
            obs0 = obs1 = None
            for k in range(cfg.frame_skip):
                obs0, obs1, done, info = env.step(ua if k == 0 else SKIP_UA,
                                                  ba if k == 0 else NOOP_BA,
                                                  SKIP_UA, NOOP_BA)
                self.ticks[m] += 1
                if done:
                    break
            # on `done` the game is over: keep the terminal obs but skip the id
            # table (nothing will be commanded from it) — and skip the star
            # filter too, since get_state on a finished game is meaningless.
            if done:
                self._last_obs[m] = collapse_obs(obs0)
            else:
                self._absorb(m, obs0)
            timeout = self.ticks[m] >= cfg.max_ticks

            # damage-dealt bonus (see Config.shape_damage; 0.0 = off)
            cur_enemy = army(obs1["own_units"])
            self.enemy_hp0[m] = max(self.enemy_hp0[m], cur_enemy)
            dmg = max(0.0, float(self.enemy_hp[m]) - cur_enemy)
            self.enemy_hp[m] = cur_enemy
            dmg_r = cfg.shape_damage * dmg / self.enemy_hp0[m]

            if done:
                # FFA (num_players>2): terminal from the agent's finishing RANK
                # (info['ranks'][0], 1-based; the 0.8.1 payout is rank-graded and
                # correct, unlike 1v1 units mode). 1v1: from the result string,
                # NOT reward_p0 (units mode pays reward_p0=+100 to BOTH players).
                ranks = info.get("ranks")
                if cfg.num_players > 2 and ranks:
                    rank = ranks[0]
                    won = rank == 1                          # placed 1st in FFA
                    terminal = 1.0 - 2.0 * (rank - 1) / (cfg.num_players - 1)
                else:
                    res = info.get("result")
                    won = res == "p0_wins"
                    terminal = 1.0 if won else (-1.0 if res == "p1_wins" else 0.0)
                r = terminal + (0.0 - self.phi[m])          # phi(terminal)=0
            elif timeout:
                r = cfg.timeout_loss - self.phi[m]
                won = False
            else:
                new_phi = potential(obs0, obs1, cfg)
                r = cfg.gamma * new_phi - self.phi[m]
                self.phi[m] = new_phi

            rewards[m] = r + dmg_r
            self.ep_return[m] += r + dmg_r
            if done or timeout:
                dones[m] = True
                infos.append({"env": m, "won": bool(won), "timeout": bool(timeout),
                              "ticks": int(self.ticks[m]),
                              "return": float(self.ep_return[m])})
                self._reset_one(m)
        return self._encode(), rewards, dones, infos
