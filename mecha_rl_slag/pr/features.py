"""Stage-1 featurization (CPU): SDK GameState + per-seat memory -> compact numpy arrays.

Everything here consumes ONLY fields that are identical offline (LocalGame JSON ->
pachinko_sdk.state.parse_state) and online (websocket deltas ->
pachinko_sdk.online._MatchSession.apply) as of SDK 0.8.3: ids, positions, unit type,
hp/max_hp, facing, owner, attacking, own-unit has_target, building kind/toggle/upgrades,
node control (fogged), stars, items, scores, item hand.
Normalisation / one-hots / pairwise features happen on the GPU (pr.model) so the
stored demo arrays stay small and train/serve can't drift.

Per-seat memory (SeatView):
  * enemy buildings seen before (fog memory), dropped once their spot is back in
    vision without them;
  * the controller's record of the orders it issued (the verb/target it chose; the
    server's has_target only says whether the unit still has an order);
  * last-seen controller of every resource node (control is fogged since 0.8.3).

Pointer-target layout (flat, canonical order -- see common.TARGET_GROUPS):
  [home(1), own_bld(8), enemy_bld(n_eb), node(n_nd), star(n_st), item(n_it),
   enemy_unit(n_eu), patch(N_PATCHES)]
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import numpy as np

from .common import (
    WORLD, MAX_OWN_UNITS, MAX_ENEMY_UNITS, MAX_OWN_BLD, MAX_ENEMY_BLD, MAX_NODES,
    MAX_STARS, MAX_ITEMS, PATCH_GRID, N_PATCHES, UNIT_TYPE_ID, BLD_KIND_ID, UPGRADES,
    TG_HOME, TG_OWN_BLD, TG_ENEMY_BLD, TG_NODE, TG_STAR, TG_ITEM, TG_ENEMY_UNIT, TG_PATCH,
    N_TARGET_GROUPS, MAX_PLAYERS, V_KEEP, V_AT,
)

ARRIVED = 60.0           # a move order counts as done within this distance of where it was sent
RECONCILE_AFTER = 12     # ticks before an order is checked against the server's view
RECONCILE = os.environ.get("PR_NO_RECONCILE") != "1"   # A/B switch for the reconciliation

# vision radii (load_specs): units by type, buildings by kind
UNIT_VISION = np.array([160.0, 130.0, 200.0], np.float32)
BLD_VISION = np.array([140.0, 140.0, 140.0, 140.0, 200.0], np.float32)

PATCH_CENTERS = np.array(
    [((i % PATCH_GRID + 0.5) * WORLD / PATCH_GRID, (i // PATCH_GRID + 0.5) * WORLD / PATCH_GRID)
     for i in range(N_PATCHES)], np.float32)

OU_F = 14   # own unit: x y type hp max_hp facing | order: verb tx ty age tgt_group tgt_alive
            #   | has_order (server) attacking
EU_F = 8    # enemy unit: x y type hp max_hp facing owner attacking
OB_F = 13   # own bld: present kind x y hp max_hp toggle upg*6
EB_F = 9    # enemy bld: kind x y hp max_hp owner visible age present
ND_F = 7    # node: x y richness last_seen_controller contested visible age
ST_F = 5    # star: x y hp max_hp tier
IT_F = 4    # item: x y rarity kind_id
N_ITEM_KINDS = 15
GL_F = 10 + MAX_PLAYERS + N_ITEM_KINDS  # tick res slot nplayers items home_x home_y spawn_x
                                        # spawn_y | scores*8 | cap | hand count per item kind


def snap_to_patch(x: float, y: float) -> tuple[float, float]:
    """Nearest patch-centre to a world point (used to make the teacher's free-point
    targets -- scout waypoints, mirrored enemy guess -- expressible as patch tokens)."""
    w = WORLD / PATCH_GRID
    gx = min(max(int(x // w), 0), PATCH_GRID - 1)
    gy = min(max(int(y // w), 0), PATCH_GRID - 1)
    return (gx + 0.5) * w, (gy + 0.5) * w


def patch_index(x: float, y: float) -> int:
    w = WORLD / PATCH_GRID
    gx = min(max(int(x // w), 0), PATCH_GRID - 1)
    gy = min(max(int(y // w), 0), PATCH_GRID - 1)
    return gy * PATCH_GRID + gx


@dataclass
class Order:
    verb: int            # V_AM / V_MV / V_AT / V_KT
    group: int           # target group (TG_*), -1 for kite
    ref: int             # entity id (or node index / patch index / bld slot / 0 for home)
    tx: float            # world target (refreshed each observe for moving targets)
    ty: float
    tick: int
    ix: float = 0.0      # world target at issue time (for re-issue de-duplication)
    iy: float = 0.0


@dataclass
class Obs:
    """One seat's stage-1 observation. Arrays are model inputs; the rest is side info
    the controller needs to turn pointer indices back into game commands."""
    tick: int
    ou: np.ndarray            # (n_ou, OU_F)
    eu: np.ndarray            # (n_eu, EU_F)
    ob: np.ndarray            # (8, OB_F)
    eb: np.ndarray            # (n_eb, EB_F)
    nd: np.ndarray            # (n_nd, ND_F)
    st: np.ndarray            # (n_st, ST_F)
    it: np.ndarray            # (n_it, IT_F)
    gl: np.ndarray            # (GL_F,)
    upg_mask: np.ndarray      # (N_UPGRADE_ACTIONS,) bool: valid & affordable now
    # side info
    ou_ids: np.ndarray
    eu_ids: np.ndarray
    ob_ids: np.ndarray        # -1 for empty slots
    eb_ids: np.ndarray
    st_ids: np.ndarray
    it_ids: np.ndarray
    home: tuple
    tgt_pos: np.ndarray       # (n_targets, 2) world positions in flat target order
    group_offsets: np.ndarray  # (N_TARGET_GROUPS + 1,) start of each group in flat list
    ou_type: np.ndarray       # (n_ou,) int unit type
    eu_type: np.ndarray
    terrain: np.ndarray = None  # (125,125) uint8, shared reference to the SeatView's grid

    @property
    def n_targets(self) -> int:
        return int(self.group_offsets[-1])

    def flat(self, group: int, idx: int) -> int:
        return int(self.group_offsets[group] + idx)

    def unflat(self, flat_idx: int) -> tuple[int, int]:
        g = int(np.searchsorted(self.group_offsets, flat_idx, side="right") - 1)
        return g, int(flat_idx - self.group_offsets[g])


class SeatView:
    """Per-seat, per-game memory + featurizer. Create one per seat at game start."""

    def __init__(self, map_info, player_slot: int, num_players: int, cap_ticks: int = 21600):
        self.cap_ticks = int(cap_ticks)   # match time cap (15 min bot lobbies, 60 with humans)
        # map_info: pachinko_sdk MapInfo (online + offline both build one)
        gw, gh = map_info.grid_width, map_info.grid_height
        self.terrain = np.asarray(map_info.terrain, np.uint8).reshape(gh, gw)
        self.cell = float(map_info.cell_size)
        self.slot = int(player_slot)
        self.num_players = int(num_players)
        sp = getattr(map_info, "my_spawn", None)
        if sp is None and map_info.spawn_positions and player_slot < len(map_info.spawn_positions):
            sp = map_info.spawn_positions[player_slot]
        self.spawn = (float(sp[0]), float(sp[1])) if sp is not None else (WORLD / 2, WORLD / 2)
        self.home = self.spawn
        self.enemy_bld_mem: dict[int, list] = {}   # id -> [kind,x,y,hp,max_hp,owner,last_seen]
        self.node_mem: dict[int, list] = {}        # node index -> [controller, last_seen tick]
        self.orders: dict[int, Order] = {}         # own unit id -> last order issued
        self.n_reconciled = 0                      # stale orders dropped after server check
        self.bld_slots: dict[int, int] = {}        # own building id -> slot (fixed at first sight)
        self.upgrade_base_cost = {"spawn_rate": 150, "weapon_damage": 200, "armor": 200,
                                  "move_speed": 250, "mining_rate": 100, "healing_aura": 500}

    # ------------------------------------------------------------------
    def _update_memory(self, state, own_xy, own_vis):
        tick = state.tick
        seen = set()
        for b in state.enemy_buildings:
            self.enemy_bld_mem[b.id] = [BLD_KIND_ID.get(b.kind, 0), b.x, b.y, b.hp, b.max_hp,
                                        b.owner, tick]
            seen.add(b.id)
        if not self.enemy_bld_mem or own_xy.shape[0] == 0:
            return
        # forget remembered buildings whose position is in vision now but not seen
        gone = []
        for bid, m in self.enemy_bld_mem.items():
            if bid in seen:
                continue
            d2 = (own_xy[:, 0] - m[1]) ** 2 + (own_xy[:, 1] - m[2]) ** 2
            if np.any(d2 < (own_vis - 15.0) ** 2):
                gone.append(bid)
        for bid in gone:
            del self.enemy_bld_mem[bid]

    def observe(self, state) -> Obs:
        tick = int(state.tick)

        # ---- own buildings (fixed slots) ----
        ob = np.zeros((MAX_OWN_BLD, 13), np.float32)
        ob_ids = np.full(MAX_OWN_BLD, -1, np.int64)
        blds = sorted(state.my_buildings, key=lambda b: (BLD_KIND_ID.get(b.kind, 9), b.id))
        for b in blds:
            if b.id not in self.bld_slots:
                used = set(self.bld_slots.values())
                free = [s for s in range(MAX_OWN_BLD) if s not in used]
                if not free:
                    continue
                self.bld_slots[b.id] = free[0]
        for b in blds:
            s = self.bld_slots.get(b.id)
            if s is None:
                continue
            up = b.upgrades
            ob[s] = (1.0, BLD_KIND_ID.get(b.kind, 0), b.x, b.y, b.hp, b.max_hp,
                     1.0 if b.spawn_toggle else 0.0,
                     *(float(up.get(k, 0)) for k in UPGRADES))
            ob_ids[s] = b.id
        if state.my_buildings:
            self.home = (sum(b.x for b in state.my_buildings) / len(state.my_buildings),
                         sum(b.y for b in state.my_buildings) / len(state.my_buildings))
        hx, hy = self.home

        # ---- own units (stable id order) ----
        units = sorted(state.my_units, key=lambda u: u.id)[:MAX_OWN_UNITS]
        n_ou = len(units)
        ou = np.zeros((n_ou, OU_F), np.float32)
        ou_ids = np.fromiter((u.id for u in units), np.int64, n_ou)
        ou_type = np.fromiter((UNIT_TYPE_ID.get(u.unit_type, 0) for u in units), np.int64, n_ou)
        for i, u in enumerate(units):
            ou[i, :6] = (u.x, u.y, ou_type[i], u.hp, u.max_hp, u.facing)
            ou[i, 12] = 1.0 if u.has_target else 0.0
            ou[i, 13] = 1.0 if getattr(u, "attacking", False) else 0.0
        own_xy = np.concatenate([ou[:, :2], ob[ob[:, 0] > 0][:, 2:4]], 0)
        own_vis = np.concatenate([UNIT_VISION[ou_type],
                                  BLD_VISION[ob[ob[:, 0] > 0][:, 1].astype(np.int64)]], 0)

        # ---- enemy units (nearest to home if over cap) ----
        eus = state.enemy_units
        if len(eus) > MAX_ENEMY_UNITS:
            eus = sorted(eus, key=lambda u: (u.x - hx) ** 2 + (u.y - hy) ** 2)[:MAX_ENEMY_UNITS]
        n_eu = len(eus)
        eu = np.zeros((n_eu, EU_F), np.float32)
        eu_ids = np.fromiter((u.id for u in eus), np.int64, n_eu)
        eu_type = np.fromiter((UNIT_TYPE_ID.get(u.unit_type, 0) for u in eus), np.int64, n_eu)
        for i, u in enumerate(eus):
            eu[i] = (u.x, u.y, eu_type[i], u.hp, u.max_hp, u.facing, u.owner,
                     1.0 if getattr(u, "attacking", False) else 0.0)

        # ---- enemy buildings: visible + remembered ----
        self._update_memory(state, own_xy, own_vis)
        mem = sorted(self.enemy_bld_mem.items(),
                     key=lambda kv: (kv[1][1] - hx) ** 2 + (kv[1][2] - hy) ** 2)[:MAX_ENEMY_BLD]
        n_eb = len(mem)
        eb = np.zeros((n_eb, 9), np.float32)
        eb_ids = np.zeros(n_eb, np.int64)
        for i, (bid, m) in enumerate(mem):
            eb[i] = (m[0], m[1], m[2], m[3], m[4], m[5], 1.0 if m[6] == tick else 0.0,
                     min(tick - m[6], 60000), 1.0)
            eb_ids[i] = bid

        # ---- nodes (map order; position/richness public, control fogged) ----
        # The wire reports an out-of-vision node as neutral, so visibility is re-derived
        # from own vision radii and the last controller seen is remembered.
        nodes = state.resource_nodes[:MAX_NODES]
        nd = np.zeros((len(nodes), ND_F), np.float32)
        for i, n in enumerate(nodes):
            if own_xy.shape[0]:
                d2 = (own_xy[:, 0] - n.x) ** 2 + (own_xy[:, 1] - n.y) ** 2
                vis = bool(np.any(d2 < (own_vis - 10.0) ** 2))
            else:
                vis = False
            if vis or n.owner_player_id >= 0:
                self.node_mem[i] = [int(n.owner_player_id), tick]
            m = self.node_mem.get(i)
            ctrl, seen = (m[0], m[1]) if m is not None else (-1, -1)
            nd[i] = (n.x, n.y, n.richness, ctrl, 1.0 if (vis and n.contested) else 0.0,
                     1.0 if vis else 0.0, min(tick - seen, 60000) if seen >= 0 else 60000)

        # ---- stars / items (fog-filtered) ----
        stars = list(state.stars)[:MAX_STARS]
        st = np.zeros((len(stars), 5), np.float32)
        st_ids = np.zeros(len(stars), np.int64)
        for i, s in enumerate(stars):
            st[i] = (s.x, s.y, s.hp, s.max_hp, s.tier)
            st_ids[i] = s.id
        items = sorted(state.dropped_items,
                       key=lambda z: (z.x - hx) ** 2 + (z.y - hy) ** 2)[:MAX_ITEMS]
        it = np.zeros((len(items), 4), np.float32)
        it_ids = np.zeros(len(items), np.int64)
        for i, z in enumerate(items):
            it[i] = (z.x, z.y, getattr(z, "rarity", 0), getattr(z, "kind_id", 0))
            it_ids[i] = z.id

        # ---- flat target list ----
        groups = [
            np.array([[hx, hy]], np.float32),
            ob[:, 2:4],
            eb[:, 1:3],
            nd[:, 0:2],
            st[:, 0:2],
            it[:, 0:2],
            eu[:, 0:2],
            PATCH_CENTERS,
        ]
        sizes = [len(g) for g in groups]
        offsets = np.zeros(N_TARGET_GROUPS + 1, np.int64)
        offsets[1:] = np.cumsum(sizes)
        tgt_pos = np.concatenate(groups, 0).astype(np.float32)

        # ---- own-unit order features (from the controller's own record) ----
        eu_pos = {int(i): (eu[k, 0], eu[k, 1]) for k, i in enumerate(eu_ids)}
        st_pos = {int(i): (st[k, 0], st[k, 1]) for k, i in enumerate(st_ids)}
        eb_pos = {int(i): (eb[k, 1], eb[k, 2]) for k, i in enumerate(eb_ids)}
        it_set = {int(i) for i in it_ids}
        alive_ids = set(int(i) for i in ou_ids)
        for uid in [k for k in self.orders if k not in alive_ids]:
            del self.orders[uid]
        # Reconcile with the server: an order the server no longer has (attack target gone, move
        # cut short, a command dropped by the rate limit) is forgotten, so the unit shows as idle
        # and can be re-tasked; a move that arrived (within ARRIVED of where it was sent) is kept.
        # Orders younger than RECONCILE_AFTER ticks are left alone (still in flight online).
        for u in (units if RECONCILE else ()):
            o = self.orders.get(int(u.id))
            if o is None or u.has_target or tick - o.tick < RECONCILE_AFTER:
                continue
            if o.verb == V_AT or math.hypot(u.x - o.ix, u.y - o.iy) > ARRIVED:
                del self.orders[int(u.id)]
                self.n_reconciled += 1
        for i, uid in enumerate(ou_ids):
            o = self.orders.get(int(uid))
            if o is None:
                continue
            alive = 1.0
            if o.group == TG_ENEMY_UNIT:
                p = eu_pos.get(o.ref)
                if p is not None:
                    o.tx, o.ty = p
                else:
                    alive = 0.0
            elif o.group == TG_STAR:
                p = st_pos.get(o.ref)
                if p is not None:
                    o.tx, o.ty = p
                else:
                    alive = 0.0
            elif o.group == TG_ENEMY_BLD:
                alive = 1.0 if o.ref in eb_pos else 0.0
            elif o.group == TG_ITEM:
                alive = 1.0 if o.ref in it_set else 0.0
            ou[i, 6:12] = (o.verb, o.tx, o.ty, min(tick - o.tick, 60000), o.group, alive)

        # ---- globals ----
        scores = list(getattr(state, "scores", []) or [])
        sc = np.full(MAX_PLAYERS, -1.0, np.float32)
        for k, v in enumerate(scores[:MAX_PLAYERS]):
            sc[k] = v
        hand = np.zeros(N_ITEM_KINDS, np.float32)
        for itm in getattr(state, "my_items", None) or []:
            k = int(itm.raw.get("kind_id", -1)) if getattr(itm, "raw", None) else -1
            if 0 <= k < N_ITEM_KINDS:
                hand[k] += 1.0
        gl = np.array([tick, state.resources, self.slot, self.num_players,
                       getattr(state, "items_collected", 0), hx, hy,
                       self.spawn[0], self.spawn[1], *sc, self.cap_ticks, *hand], np.float32)

        # ---- upgrade validity / affordability mask ----
        upg_mask = np.zeros(1 + MAX_OWN_BLD * 6, bool)
        upg_mask[0] = True
        res = state.resources
        for s in range(MAX_OWN_BLD):
            if ob[s, 0] <= 0:
                continue
            kind = int(ob[s, 1])
            for k in _VALID[kind]:
                lvl = ob[s, 7 + k]
                if k == 5 and lvl >= 1:
                    continue
                cost = self.upgrade_base_cost[UPGRADES[k]] * (lvl + 1)
                if res >= cost:
                    upg_mask[1 + s * 6 + k] = True

        return Obs(tick=tick, ou=ou, eu=eu, ob=ob, eb=eb, nd=nd, st=st, it=it, gl=gl,
                   upg_mask=upg_mask, ou_ids=ou_ids, eu_ids=eu_ids, ob_ids=ob_ids,
                   eb_ids=eb_ids, st_ids=st_ids, it_ids=it_ids, home=(hx, hy),
                   tgt_pos=tgt_pos, group_offsets=offsets, ou_type=ou_type, eu_type=eu_type,
                   terrain=self.terrain)


from .common import VALID_UPGRADES as _VALID  # noqa: E402  (after class for readability)
