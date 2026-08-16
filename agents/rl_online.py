"""
rl_online.py — deploy the RL RTS policy online (or in LocalGame), with
mecha_slag's scripted betting bolted on unchanged.

The RL policy consumes the training obs tensors (rl/obs.py), while the server
(and LocalGame.observe) hand us a pachinko_sdk GameState. This module is the
serving ADAPTER:

    GameState --_game_state_to_raw--> raw 0.8.1 gym obs dict
             --rl.obs.collapse_obs--> owner-tagged collapsed obs
             --rl.obs.encode_batch--> tensors
             --Policy (sampled @T)---> per-unit / per-building action heads
             --_decode-------------->  GROUPED SDK actions (rate-limited)

Betting/mulligan are inherited from SimpleAI (mecha_slag) verbatim — the design
has always been "RL for the RTS, scripted betting". on_tick refreshes the few
leaderboard/army fields SimpleAI's mid-game betting reads.

    PACHINKO_BOT_TOKEN=... PACHINKO_ORCHESTRATOR=... \
    PACHINKO_RL_CKPT=checkpoints/champion.pt \
    venv/Scripts/python agents/rl_online.py
"""
from __future__ import annotations
import os
import sys
import logging
import pathlib
from collections import defaultdict

import numpy as np
import torch

_ROOT = pathlib.Path(__file__).resolve().parent.parent
for _d in (str(_ROOT), str(_ROOT / "agents")):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from pachinko_sdk import (run_online, ToggleSpawn, Upgrade, Halt,
                          AttackMoveGroup, MoveGroup, AttackGroup)
from mecha_slag import SimpleAI
from rl.config import Config
from rl.model import Policy, masked_categorical
from rl.ppo import to_device
from rl.obs import (collapse_obs, encode_batch, enemy_row_ids, terrain_plane,
                    MAX_UNITS, MAX_PLAYERS, MAX_BLD, MAX_NODES, MAX_STARS,
                    MAX_ITEMS)

log = logging.getLogger("rl_online")

WORLD = 2500.0
_UT = {"square": 0, "circle": 1, "triangle": 2, "catapult": 3}
_BK = {"squarracks": 0, "circhery": 1, "triables": 2, "hematite": 3, "arrow_tower": 4}
_UPG6 = ["spawn_rate", "weapon_damage", "armor", "move_speed", "mining_rate", "healing_aura"]
# upgrade head index 1..5 -> name (0 = none; healing_aura not reachable via gym head)
_UPG_HEAD = ["", "spawn_rate", "weapon_damage", "armor", "move_speed", "mining_rate"]
_CONTROL = {"own": 1.0, "neutral": 0.0, "enemy": -1.0}

# server command-rate budget (token bucket), mirrored so we self-limit
CMD_CAP = 18.0
CMD_REFILL_PER_TICK = 10.0 / 24.0    # 10/s at 24 ticks/s


def _game_state_to_raw(state, num_players: int, bankroll_norm: float) -> tuple[dict, list]:
    """SDK GameState -> raw 0.8.1 PachinkoEnv-style obs dict + own-unit row->id map.
    Mirrors pachinko_pybind.make_obs so rl.obs.collapse_obs/encode_batch see the
    exact schema the model trained on."""
    own_u = np.zeros((MAX_UNITS, 7), np.float32)
    row_ids: list[int] = []
    for u in state.my_units:
        if len(row_ids) >= MAX_UNITS:
            break
        i = len(row_ids)
        own_u[i] = (u.x / WORLD, u.y / WORLD, _UT.get(u.unit_type, 0) / 3.0,
                    u.hp / max(u.max_hp, 1),
                    1.0 if getattr(u, "has_target", False) else 0.0,
                    1.0 if getattr(u, "attack_moving", False) else 0.0, 1.0)
        row_ids.append(u.id)

    enemy_u = np.zeros((MAX_PLAYERS, MAX_UNITS, 7), np.float32)
    ec = [0] * MAX_PLAYERS
    for u in state.enemy_units:
        k = int(getattr(u, "owner", -1))
        if not (0 <= k < MAX_PLAYERS) or ec[k] >= MAX_UNITS:
            continue
        enemy_u[k, ec[k]] = (u.x / WORLD, u.y / WORLD, _UT.get(u.unit_type, 0) / 3.0,
                             u.hp / max(u.max_hp, 1),
                             1.0 if getattr(u, "has_target", False) else 0.0,
                             1.0 if getattr(u, "attack_moving", False) else 0.0, 1.0)
        ec[k] += 1

    own_b = np.zeros((MAX_BLD, 13), np.float32)
    for j, b in enumerate(state.my_buildings[:MAX_BLD]):
        own_b[j, :7] = (b.x / WORLD, b.y / WORLD, _BK.get(b.kind, 0) / 4.0,
                        b.hp / max(b.max_hp, 1), 1.0 if b.spawn_toggle else 0.0,
                        min(b.spawn_progress / 120.0, 1.0), 1.0)
        for c, key in enumerate(_UPG6):
            own_b[j, 7 + c] = b.upgrades.get(key, 0) / 5.0

    enemy_b = np.zeros((MAX_PLAYERS, MAX_BLD, 13), np.float32)
    eb = [0] * MAX_PLAYERS
    for b in state.enemy_buildings:
        k = int(getattr(b, "owner", -1))
        if not (0 <= k < MAX_PLAYERS) or eb[k] >= MAX_BLD:
            continue
        enemy_b[k, eb[k], :7] = (b.x / WORLD, b.y / WORLD, _BK.get(b.kind, 0) / 4.0,
                                 b.hp / max(b.max_hp, 1), 0.0, 0.0, 1.0)
        eb[k] += 1

    nodes = np.zeros((MAX_NODES, 5), np.float32)
    for j, n in enumerate(state.resource_nodes[:MAX_NODES]):
        nodes[j] = (n.x / WORLD, n.y / WORLD, n.richness / 2.0,
                    _CONTROL.get(n.control, 0.0),
                    float(getattr(n, "owner_player_id", -1)))
    # engine writes owner=-1 in the unused node slots; all-zero padding here would
    # read as 12 extra "present" tokens under encode_batch's abs().sum() mask
    nodes[min(len(state.resource_nodes), MAX_NODES):, 4] = -1.0

    stars = np.zeros((MAX_STARS, 5), np.float32)
    for j, s in enumerate(getattr(state, "stars", [])[:MAX_STARS]):
        tier = getattr(s, "tier", 0)
        stars[j] = (s.x / WORLD, s.y / WORLD, s.hp / max(s.max_hp, 1),
                    (0.0 if tier == 0 else 0.5 if tier == 1 else 1.0), 1.0)

    # dropped_items 5-col encoding isn't reverse-engineered; leave zero (== "no
    # items visible", an in-distribution early-game state) rather than mis-encode.
    items = np.zeros((MAX_ITEMS, 5), np.float32)

    tick = getattr(state, "tick", 0)
    globs = np.array([
        getattr(state, "resources", 0) / 2000.0,
        tick / 7200.0,
        bankroll_norm,
        1.0,                                              # games_remaining
        0.0, 0.0,                                         # won_last, lost_last
        float(getattr(state, "items_collected", 0)),
        0.0,
        num_players / 8.0,                                # decoded col8
        0.0, 0.0,
    ], np.float32)

    raw = {"own_units": own_u, "enemy_units": enemy_u, "own_buildings": own_b,
           "enemy_buildings": enemy_b, "resource_nodes": nodes, "stars": stars,
           "dropped_items": items, "globals": globs}
    return raw, row_ids


class RLDriver:
    """Holds the policy + per-game state; turns a GameState into SDK actions."""

    def __init__(self, ckpt_path: str, temp: float = 0.5, device: str = "cpu"):
        cfg = Config()
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        for k, v in ck.get("cfg", {}).items():
            if hasattr(cfg, k) and k not in ("num_envs", "seed", "run_dir", "device"):
                setattr(cfg, k, v)
        cfg.num_envs = 1
        self.cfg = cfg
        self.temp = temp
        self.device = torch.device(device)
        self.policy = Policy(cfg).to(self.device)
        self.policy.load_state_dict(ck["policy"])
        self.policy.eval()
        self.terrain = np.zeros((cfg.plane_size, cfg.plane_size), np.float32)
        # Online must self-limit (the server silently drops >10/s); offline
        # eval/validation sets this False to match un-throttled training.
        self.rate_limit = True
        self._tokens = CMD_CAP
        self._last_tick = 0
        self._warmup()
        log.info("loaded %s (d_model=%d n_layers=%d) on %s, T=%.2f",
                 ckpt_path, cfg.d_model, cfg.n_layers, device, temp)

    @torch.no_grad()
    def _warmup(self):
        """Run one forward on a zero obs so cudnn/kernel init (the ~700ms first
        call on GPU) happens at startup, never on a live 250ms game frame."""
        try:
            zero = {"own_units": np.zeros((MAX_UNITS, 7), np.float32),
                    "enemy_units": np.zeros((MAX_PLAYERS, MAX_UNITS, 7), np.float32),
                    "own_buildings": np.zeros((MAX_BLD, 13), np.float32),
                    "enemy_buildings": np.zeros((MAX_PLAYERS, MAX_BLD, 13), np.float32),
                    "resource_nodes": np.zeros((MAX_NODES, 5), np.float32),
                    "stars": np.zeros((MAX_STARS, 5), np.float32),
                    "dropped_items": np.zeros((MAX_ITEMS, 5), np.float32),
                    "globals": np.zeros(11, np.float32)}
            enc = encode_batch([collapse_obs(zero)], self.terrain[None], self.cfg.plane_size)
            self.policy._heads(to_device(enc, self.device))
        except Exception:
            log.exception("warmup forward failed (non-fatal)")

    def reset(self, map_info: dict | None):
        if map_info:
            try:
                self.terrain = terrain_plane(map_info, self.cfg.plane_size)
            except Exception:
                log.exception("terrain_plane failed; using zeros")
                self.terrain = np.zeros((self.cfg.plane_size, self.cfg.plane_size), np.float32)
        self._tokens = CMD_CAP
        self._last_tick = 0

    @torch.no_grad()
    def act(self, state, num_players: int, bankroll_norm: float = 1.0) -> list:
        raw, row_ids = _game_state_to_raw(state, num_players, bankroll_norm)
        # NOT `if not row_ids: return []` — at game start there are only
        # buildings, and the building head must toggle spawn ON to bootstrap
        # unit production. Only bail when there is genuinely nothing to command.
        if not row_ids and not state.my_buildings:
            return []
        collapsed = collapse_obs(raw)
        enc = encode_batch([collapsed], self.terrain[None], self.cfg.plane_size)
        enc_t = to_device(enc, self.device)
        heads = self.policy._heads(enc_t)
        G = self.cfg.target_grid

        def pick(key):
            lg, mask = heads[key]
            return masked_categorical(lg / self.temp, mask).sample()[0].cpu().numpy()

        a_type = pick("type")
        a_cell = pick("cy") * G + pick("cx")
        a_ptr = pick("ptr")
        b_tog = pick("toggle")
        b_upg = pick("upg")

        enemy_ids = enemy_row_ids(collapsed["enemy_units"], state.enemy_units)

        move_g: dict = defaultdict(list)
        amove_g: dict = defaultdict(list)
        attack_g: dict = defaultdict(list)
        halts: list = []
        for i, uid in enumerate(row_ids):
            at = int(a_type[i])
            if at == 1:
                move_g[int(a_cell[i])].append(uid)
            elif at == 2:
                amove_g[int(a_cell[i])].append(uid)
            elif at == 3:
                halts.append(uid)
            elif at == 4:
                tid = int(enemy_ids[int(a_ptr[i])])
                if tid >= 0:
                    attack_g[tid].append(uid)

        def cell_xy(cell):
            return ((cell % G + 0.5) / G * WORLD, (cell // G + 0.5) / G * WORLD)

        cmds = []
        for cell, uids in amove_g.items():
            x, y = cell_xy(cell)
            cmds.append(AttackMoveGroup(uids, x, y))
        for cell, uids in move_g.items():
            x, y = cell_xy(cell)
            cmds.append(MoveGroup(uids, x, y))
        for tid, uids in attack_g.items():
            cmds.append(AttackGroup(uids, tid))
        for uid in halts:
            cmds.append(Halt(uid))

        for j, b in enumerate(state.my_buildings[:MAX_BLD]):
            tog = int(b_tog[j])
            want = True if tog == 1 else False if tog == 2 else None
            if want is not None and bool(b.spawn_toggle) != want:
                cmds.append(ToggleSpawn(b.id, want))
            up = int(b_upg[j])
            if 1 <= up <= 5:
                cmds.append(Upgrade(b.id, _UPG_HEAD[up]))

        if not self.rate_limit:
            return cmds
        return self._rate_limit(cmds, getattr(state, "tick", 0))

    def _rate_limit(self, cmds: list, tick: int) -> list:
        dt = max(0, tick - self._last_tick)
        self._last_tick = tick
        self._tokens = min(CMD_CAP, self._tokens + dt * CMD_REFILL_PER_TICK)
        budget = int(self._tokens)
        if len(cmds) <= budget:
            self._tokens -= len(cmds)
            return cmds

        def prio(a):
            t = type(a).__name__
            cls = 0 if t in ("ToggleSpawn", "Upgrade") else 1
            size = len(getattr(a, "unit_ids", ())) or 1
            return (cls, -size)

        kept = sorted(cmds, key=prio)[:budget]
        self._tokens -= len(kept)
        return kept


class RLBot(SimpleAI):
    """RL RTS policy + mecha_slag scripted betting."""

    def __init__(self, ckpt_path: str, temp: float = 0.5, device: str = "cpu"):
        super().__init__()
        self.driver = RLDriver(ckpt_path, temp=temp, device=device)
        # Act once per frame_skip WINDOW, not every tick. The policy was trained
        # to emit a window's worth of commands per fs-tick window (mostly "skip",
        # ~8 cmd/s of order CHANGES). Calling act() every game tick re-issues the
        # whole set ~24x/s, and the server's 10/s token bucket then drops all but
        # the top command each tick -> command-STARVED the whole game. Between
        # windows we issue nothing; engine orders persist. (Set PACHINKO_RL_ACT_EVERY
        # =24 for a full 1s command budget per window / coarser 1Hz reaction.)
        self._act_every = max(1, int(os.environ.get(
            "PACHINKO_RL_ACT_EVERY", self.driver.cfg.frame_skip)))
        self._last_act_tick = -10 ** 9
        log.info("RL act cadence: every %d ticks", self._act_every)

    def on_game_start(self, data: dict) -> None:
        super().on_game_start(data)
        self.driver.reset(data.get("map_info"))
        self._last_act_tick = -10 ** 9

    def on_tick(self, state) -> list:
        # keep SimpleAI's mid-game betting inputs fresh (normally set in _think)
        try:
            self._in_game = True
            self._rts_units = len(state.my_units)
            self._rts_nodes = sum(1 for n in state.resource_nodes
                                  if getattr(n, "control", None) == "own")
            scores = list(getattr(state, "scores", []) or [])
            slot = getattr(state, "player_slot", None)
            if scores and slot is not None and 0 <= slot < len(scores):
                self._my_score = scores[slot]
                self._best_other_score = max(
                    [s for i, s in enumerate(scores) if i != slot] or [0])
        except Exception:
            log.exception("betting-state refresh failed")
        # act once per frame_skip window (matching training); between windows
        # issue nothing so standing orders persist and we stay within the 10/s
        # command budget instead of re-issuing every tick.
        tick = int(getattr(state, "tick", 0))
        if tick - self._last_act_tick < self._act_every:
            return []
        self._last_act_tick = tick
        try:
            return self.driver.act(state, self._num_players,
                                   bankroll_norm=self._big_blind / 1000.0)
        except Exception:
            log.exception("driver.act failed; issuing no commands this tick")
            return []


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    token = os.environ.get("PACHINKO_BOT_TOKEN")
    orch = os.environ.get("PACHINKO_ORCHESTRATOR")
    # default to the checkpoint that SHIPS with the repo: runs/ is gitignored,
    # so any other default is a file-not-found for anyone who just cloned this.
    ckpt = os.environ.get("PACHINKO_RL_CKPT", "checkpoints/champion.pt")
    temp = float(os.environ.get("PACHINKO_RL_TEMP", "0.5"))
    if not token or not orch:
        sys.exit("set PACHINKO_BOT_TOKEN and PACHINKO_ORCHESTRATOR env vars first")
    bot = RLBot(ckpt, temp=temp, device=os.environ.get("PACHINKO_RL_DEVICE", "cpu"))
    bot.rate_limit = True
    log.info("deploying RL bot (ckpt=%s) online", ckpt)
    run_online(bot, orchestrator_url=orch, bot_token=token)


if __name__ == "__main__":
    main()
