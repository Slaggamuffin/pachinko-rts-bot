"""Controller: per-unit (verb, target) decisions -> grouped, de-duplicated, rate-limited
SDK actions. Used identically by the teacher-replay, training rollouts and the
online bot, so execution semantics never differ between them.

  * KEEP           -> nothing
  * attack_move/move to a target token -> AttackMoveGroup / MoveGroup on the token's
    position (circles attack-moving onto an enemy building stop CIRCLE_BACKLINE short
    of it, toward home -- mirrors mecha_slag's backline)
  * attack         -> AttackGroup on the entity id (enemy unit / star / visible enemy bld)
  * kite           -> Move CIRCLE away from the nearest melee enemy within KITE_RANGE
  * building toggles are desired states (issued only on change); one upgrade per step
  * a token bucket mirrors the server (10 cmd/s, burst 20): over budget, toggles and
    upgrades go first, then the largest groups; dropped orders simply don't happen
    (the unit keeps its previous order and the policy can re-issue next step)
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from pachinko_sdk import (AttackMoveGroup, MoveGroup, AttackGroup, Move, ToggleSpawn,
                          Upgrade)

from .common import (V_KEEP, V_AM, V_MV, V_AT, V_KT, TG_ENEMY_UNIT, TG_STAR, TG_ENEMY_BLD,
                     TG_ITEM, TG_NODE, TG_OWN_BLD, TG_PATCH, TG_HOME, KITE_RANGE,
                     KITE_FLEE_DIST, CIRCLE_BACKLINE, REISSUE_EPS, CMD_BURST,
                     CMD_REFILL_PER_TICK, UPGRADES, WORLD, MILITARY_KINDS)
from .features import Obs, Order, SeatView


def kite_point(ux, uy, eu: np.ndarray, eu_type: np.ndarray):
    """mecha_slag._kite_pos: flee KITE_FLEE_DIST from the nearest melee enemy within
    KITE_RANGE, or None."""
    if eu.shape[0] == 0:
        return None
    melee = eu_type != 1
    if not melee.any():
        return None
    e = eu[melee]
    d2 = (e[:, 0] - ux) ** 2 + (e[:, 1] - uy) ** 2
    j = int(np.argmin(d2))
    if d2[j] > KITE_RANGE * KITE_RANGE:
        return None
    dx, dy = ux - e[j, 0], uy - e[j, 1]
    ln = math.hypot(dx, dy) or 1.0
    return (min(max(ux + dx / ln * KITE_FLEE_DIST, 0.0), WORLD),
            min(max(uy + dy / ln * KITE_FLEE_DIST, 0.0), WORLD))


class Controller:
    def __init__(self, view: SeatView, rate_limit: bool = True, burst: float = CMD_BURST):
        self.view = view
        self.rate_limit = rate_limit
        self.burst = burst            # online: below the server's 20 to absorb network jitter
        self.tokens = burst
        self.server_tokens = None     # online: the server's own bucket level (state.command_tokens)
        self.last_tick = None
        self.n_sent = 0
        self.n_dropped = 0

    def _entity_ref(self, obs: Obs, g: int, j: int) -> int:
        if g == TG_ENEMY_UNIT:
            return int(obs.eu_ids[j])
        if g == TG_STAR:
            return int(obs.st_ids[j])
        if g == TG_ENEMY_BLD:
            return int(obs.eb_ids[j])
        if g == TG_ITEM:
            return int(obs.it_ids[j])
        return j          # node index / own bld slot / patch index / 0 for home

    def plan(self, obs: Obs, verbs, tgts):
        """-> list of (priority_class, key, unit_rows, action, order) unit commands
        before rate limiting. verbs/tgts: per own-unit-row ints."""
        view = self.view
        hx, hy = obs.home
        groups: dict = {}
        singles = []
        for i in np.nonzero(np.asarray(verbs) != V_KEEP)[0]:
            v = int(verbs[i])
            uid = int(obs.ou_ids[i])
            ux, uy = float(obs.ou[i, 0]), float(obs.ou[i, 1])
            cur = view.orders.get(uid)
            if v == V_KT:
                kp = kite_point(ux, uy, obs.eu, obs.eu_type)
                if kp is None:
                    continue
                if cur is not None and cur.verb == V_KT and \
                        math.hypot(cur.ix - kp[0], cur.iy - kp[1]) < REISSUE_EPS:
                    continue
                singles.append((uid, kp))
                continue
            t = int(tgts[i])
            if t < 0 or t >= obs.n_targets:
                continue
            g, j = obs.unflat(t)
            x, y = float(obs.tgt_pos[t, 0]), float(obs.tgt_pos[t, 1])
            ref = self._entity_ref(obs, g, j)
            if v == V_AT:
                if g in (TG_ENEMY_UNIT, TG_STAR) or (g == TG_ENEMY_BLD and obs.eb[j, 6] > 0):
                    if cur is not None and cur.verb == V_AT and cur.group == g and cur.ref == ref:
                        continue
                    key = ("AT", ref)
                    groups.setdefault(key, [g, ref, x, y, []])[4].append((i, uid))
                    continue
                v = V_AM                     # not attackable by id -> attack-move onto it
            if v == V_AM and g == TG_ENEMY_BLD and obs.ou_type[i] == 1:
                dx, dy = hx - x, hy - y
                ln = math.hypot(dx, dy) or 1.0
                x, y = x + dx / ln * CIRCLE_BACKLINE, y + dy / ln * CIRCLE_BACKLINE
            if cur is not None and cur.verb == v and \
                    math.hypot(cur.ix - x, cur.iy - y) < REISSUE_EPS:
                continue
            key = (v, round(x, 1), round(y, 1))
            groups.setdefault(key, [g, ref, x, y, []])[4].append((i, uid))
        return groups, singles

    def act(self, obs: Obs, verbs, tgts, toggles=None, upgrade: int = 0):
        """Returns (actions, executed_unit_rows:set, n_dropped). Updates the order memory
        for every unit whose command actually went out."""
        view = self.view
        tick = obs.tick
        groups, singles = self.plan(obs, verbs, tgts)

        cmds = []   # (prio, size, action, [(row, uid)], order_template)
        # buildings
        if toggles is not None:
            for s in range(len(obs.ob_ids)):
                if obs.ob[s, 0] <= 0 or int(obs.ob[s, 1]) not in MILITARY_KINDS:
                    continue
                want = bool(toggles[s])
                if want != bool(obs.ob[s, 6] > 0):
                    cmds.append((0, 1, ToggleSpawn(int(obs.ob_ids[s]), want), [], None))
        if upgrade and upgrade > 0 and obs.upg_mask[upgrade]:
            s, k = divmod(upgrade - 1, 6)
            if obs.ob_ids[s] >= 0:
                cmds.append((1, 1, Upgrade(int(obs.ob_ids[s]), UPGRADES[k]), [], None))
        for key, (g, ref, x, y, members) in groups.items():
            uids = [u for _, u in members]
            if key[0] == "AT":
                a = AttackGroup(uids, ref)
                order = (V_AT, g, ref, x, y)
            elif key[0] == V_AM:
                a = AttackMoveGroup(uids, x, y)
                order = (V_AM, g, ref, x, y)
            else:
                a = MoveGroup(uids, x, y)
                order = (V_MV, g, ref, x, y)
            cmds.append((2, len(uids), a, members, order))
        for uid, (x, y) in singles:
            row = int(np.searchsorted(obs.ou_ids, uid))
            cmds.append((3, 1, Move(uid, x, y), [(row, uid)], (V_KT, -1, 0, x, y)))

        if self.rate_limit:
            if self.last_tick is not None:
                self.tokens = min(self.burst,
                                  self.tokens + (tick - self.last_tick) * CMD_REFILL_PER_TICK)
            else:
                self.tokens = self.burst
            self.last_tick = tick
            budget = int(self.tokens)
            if self.server_tokens is not None:  # never spend more than the server says is left
                budget = min(budget, max(0, int(self.server_tokens) - 4))
            if len(cmds) > budget:
                order_idx = sorted(range(len(cmds)), key=lambda k: (cmds[k][0], -cmds[k][1], k))
                keep = set(order_idx[:budget])
                dropped = len(cmds) - budget
                dropped_cmds = [c for k, c in enumerate(cmds) if k not in keep]
                cmds = [c for k, c in enumerate(cmds) if k in keep]
            else:
                dropped, dropped_cmds = 0, []
            self.tokens -= len(cmds)
        else:
            dropped, dropped_cmds = 0, []

        actions = []
        executed = set()
        for prio, size, a, members, order in cmds:
            actions.append(a)
            if order is None:
                continue
            v, g, ref, x, y = order
            for row, uid in members:
                view.orders[uid] = Order(v, g, ref, x, y, tick, x, y)
                executed.add(row)
        self.n_sent += len(actions)
        self.n_dropped += dropped
        self.last_dropped_cmds = dropped_cmds
        return actions, executed, dropped
