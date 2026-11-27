"""
teacher_bot.py -- the BC teacher: a local copy of mecha_slag.py from
github.com/Slaggamuffin/pachinko-rts-bot (agents/mecha_slag.py), with three
small changes so every command it issues is expressible in pr's action space:

  1. AI_TICK_INTERVAL = 6: think once per policy decision (online state frames
     arrive every ~6 ticks anyway).
  2. Scout waypoints are snapped to patch-token centres.
  3. The mirrored "enemy is probably over there" fallback target is snapped to a
     patch-token centre.
  4. Log prints are silenced.

Original docstring follows.

mecha_slag.py -- live-server wrapper around the baseline SimpleAI strategy.

This is a verbatim copy of the engine's baseline AI
(`engine/packaging/client/bots/simple_ai.py`, itself a faithful port of
`simple_ai.rs`), with the entrypoint swapped from stdin/stdout play
(`pachinko_sdk.run`) to orchestrator play (`pachinko_sdk.run_online`).

Strategy overview:
  - Early game: spawn Triangles (cavalry) to rush resource nodes.
  - Production:  counter the most common visible enemy unit type.
  - Garrison:    keep a defensive force near base; intercept threats.
  - Node guard:  send 2 units per own/neutral node, 4 to contest enemy nodes.
  - Main wave:   launch 15-unit attack squads at enemy military buildings.
  - Harass:      send a 6-triangle squad at a secondary enemy target.
  - Scout:       one unit orbits the map on 4-waypoint patrol.
  - Items:       up to 3 hunters chase dropped items.
  - Circles:     kite away from nearby melee attackers.
  - Upgrades:    spawn_rate then weapon_damage on primary building;
                 mining_rate on hematite refinery when rich; healing_aura once.
  - Betting:     bankroll-aware fold/call/raise in the poker meta-game, sized by
                 pot odds vs a starting-item draft-strength equity proxy.
  - Mulligan:    reroll weak (common) draft items while keeping a chip buffer.

SDK 0.5.0 notes:
  - Unit/building/upgrade tables come from load_specs() (no more hand-mirrored
    Rust constants); falls back to baked-in literals offline.
  - Implements the new Bot hooks on_bet_action / on_mulligan / on_match_settled
    (previously left to the passive base-class defaults).
  - Uses the new ResourceNode.contested flag to reinforce contested nodes.

Setup:
    export PACHINKO_BOT_TOKEN=bot_...
    export PACHINKO_ORCHESTRATOR=https://pachinko-rts.com/orchestrator
    venv/bin/python mecha_slag.py
"""

from __future__ import annotations
import logging
import math
import os
import sys

from pr.features import snap_to_patch

from pachinko_sdk import (
    Bot,
    run_online,
    AttackMove,
    AttackMoveGroup,
    Move,
    ToggleSpawn,
    Upgrade,
    AttackGroup,
    BetDecision,
    MulliganDecision,
)

try:
    from pachinko_sdk import load_specs as _load_specs
except Exception:  # pragma: no cover - very old SDKs
    _load_specs = None

# ---------------------------------------------------------------------------
# Tuning constants (mirrors simple_ai.rs)
# ---------------------------------------------------------------------------

WORLD_W = 2500.0
WORLD_H = 2500.0

ARMY_CAP           = 300
RICH_ARMY_CAP      = 400
RICH_THRESHOLD     = 2500
EXPAND_THRESHOLD   = 400
EXPAND_MIN_TICK    = 120
EARLY_CAV_TICKS    = 144

AI_TICK_INTERVAL   = 6  # pr: one think per policy decision (was 4).
TARGET_EPSILON     = 25.0  # suppress re-issuing AttackMove/Move within this distance

MAIN_SQUAD_SIZE    = 15
HARASS_SQUAD_SIZE  = 6
HARASS_MIN_ARMY    = 30
HARASS_MIN_TICK    = 360
WAVE_STALL_TICKS   = 2400
HARASS_STALL_TICKS = 960
WAVE_DEPLETED      = 5

# Defensive econ-first posture (FFA): don't attack enemy bases until we've massed
# a big army â€” let the other players grind each other down while we economy up,
# expand nodes, and clear stars/items. Below the threshold the bot only holds
# nodes, defends the base, and farms neutrals.
ATTACK_MIN_ARMY    = 100
# Squad size scales with star tier (0=green/weak, 1=orange/medium, 2=red/strong).
# Bigger groups for tougher stars so we don't feed them piecemeal.
STAR_SQUAD_BY_TIER = {0: 5, 1: 15, 2: 20}
MAX_STAR_HUNTS     = 2    # concurrent stars to farm
STAR_HUNT_RADIUS   = 600.0  # only farm stars this close to base...
STAR_SAFE_RADIUS   = 260.0  # ...and only if no enemy is within this of the star
                            # (stars sit in contested space; suiciding squads at
                            #  them costs more army than they're worth)

# Pre-game position evaluation (for the betting fold decision). Uses map_info in
# the BetObservation: our own spawn + all node positions/richness (opponent
# spawns are fog-hidden, so this is a fair, own-position-only assessment).
CENTRAL_RADIUS     = 550.0  # spawn within this of map centre = attackable from all sides â†’ fold
NEARBY_NODE_RADIUS = 700.0  # a node this close to spawn counts as "nearby"
# v3 (2026-07-05): was 2 â€” but over the 64-seed FFA eval, seats flagged ONLY by
# the node-quality rule (quality=1, non-central) averaged +57 rank-reward
# (1st/1st/2nd/6th): the rule was folding winning seats. Central spawn remains
# the deadly signal (mean -33 over 15 seats). Fold only on 0 rich nodes nearby.
MIN_QUALITY_NODES  = 1      # need at least this many nearby nodes...
MIN_NODE_RICHNESS  = 1.0    # ...each with at least this richness, or fold
PREMIUM_HAND_EQUITY = 0.68  # a draft this strong overrides a weak-position fold
# Mulligan: humans may reroll at most 2 cards, but the server does NOT enforce
# that on bots (it rerolls whatever we ask while we can afford it), so we cap
# ourselves. Only reroll while a healthy bankroll buffer remains for betting.
MULLIGAN_MAX_REROLLS = 0   # v9: reroll = guaranteed -100/card with unvalidated benefit
                           # (settlement 'net' does NOT include this cost - it was a
                           # silent -200/game leak online). Re-enable only with data.
MULLIGAN_MIN_BANKROLL = 600
# Mid-game standing is read from the live leaderboard (state.scores): if we're
# the TOP scorer (score >= this ratio of the best opponent's) we RAISE and never
# fold. Below that we call/fold by pot odds vs. placement equity (see
# on_bet_action) â€” tight races stay in cheaply; we only fold to bets expensive
# for our standing. 1.0 = "raise whenever we're in the lead".
SCORE_LEAD_RATIO   = 1.25  # v9: was 1.0 - only the winner gets paid; raising while
                           # merely tied-for-lead cost 300-480 in each rank-2/3 finish
MIDGAME_STRONG_UNITS = 40   # fallback "dominant army" when scores unavailable
# Extra slack added to our equity when deciding to call â€” opponents bet small
# and staying in has option value, so we lean toward calling cheap bets.
POT_ODDS_MARGIN = 0.10
# Never commit more than this fraction of the stack in one raise â€” no accidental
# all-in from a mis-read position (the 75-vs-400 all-in bug).
MAX_RAISE_FRACTION = 0.40

GARRISON_BASE       = 8
GARRISON_MAX        = 25
GARRISON_DEFEND_R   = 220.0
GARRISON_SCAN_R     = 400.0
GARRISON_PER_THREAT = 0.6
BASE_RECALL_THRESH  = 6

GARRISON_PER_NODE = 2
CONTEST_PER_NODE  = 3    # enemy-held node: a group of 2-3 to overpower its defender
# Never trickle a lone unit into an enemy-held node â€” send at least this many
# together, or wait until we can, so they actually take it instead of dying.
MIN_ENEMY_CAPTURE = 2
# A node sitting inside/next to a visible enemy building is a meat grinder: don't
# garrison OR scout it â€” feeding units just streams them to their death. Only a
# full army assault (attack phase) should ever go there.
ENEMY_BASE_DANGER_RADIUS = 400.0
GARRISON_RADIUS   = 100.0
# Max units 4b will glue to a single node. One holds it; surplus stays free to
# capture other nodes. Keep == GARRISON_PER_NODE so a node's lock matches its
# steady-state target.
NODE_LOCK_CAP     = 2
# Raised from 0.20 â†’ 0.40: with a small early army, 20% rounded down to 0-1 node
# slots, so the bot could never claim a 2nd node and the economy never started.
NODE_ARMY_FRAC    = 0.40
MAX_NODE_GARRISON = 18
MAX_NODE_SCOUTS   = 6
# FFA early-game node discipline (v2, promoted 2026-07-05): with a small army,
# only contest nodes near base â€” distant nodes mean marching 1-2 units through
# 7 opponents' territory, which feeds kills and starves our economy (probed:
# lost seats capture 0 nodes and never produce; won seats hold 3 by t1000).
# Once the army is real, the radius opens up.
NODE_EARLY_RADIUS   = 900.0   # only dispatch to nodes within this of base...
NODE_EARLY_MAX_ARMY = 25      # ...while our army is below this
NODE_DIST_PENALTY   = 1.0 / 60.0  # priority penalty per world-unit of distance
# Opening protocol: until the FIRST node is owned, the whole (tiny) army moves
# as one ball to the single best nearby node. The 200 starting resources buy
# ~3 triangles; if they split across nodes or trade with a scout before a
# capture completes, income never starts and the game is lost by tick ~900.
OPENING_MAX_UNITS   = 8       # opening mode applies while army <= this...
OPENING_NODE_RADIUS = 1100.0  # ...considering nodes within this of base
OPENING_ENEMY_AVOID = 3       # skip a node if this many enemies sit near it

# Command-rate budget (v4, ONLINE-ONLY â€” main() enables it). The server
# sustains 10 commands/s with burst 20 and SILENTLY DROPS the excess (observed
# 30-60/s spikes late-game in online session 1). Mirroring the bucket client-
# side lets US pick which commands survive, by priority: toggles/upgrades
# (rare, high-value), then group commands (one command moves N units), then
# singles. Offline it stays off: eval showed it costs ~5 rank-reward where no
# server limit exists (23/64 +16.1 vs 25/64 +21.4 over the fixed seed set).
CMD_BUCKET_CAPACITY = 20.0    # server burst allowance
CMD_REFILL_PER_TICK = 10.0 / 24.0  # 10/s at 24 ticks/s

# v6: production-toggle hysteresis (ONLINE-ONLY, like the bucket). Resources
# oscillating around EXPAND_THRESHOLD flip the active-building set every AI
# cycle, emitting ToggleSpawn x2-3 at ~10/s for minutes (observed online,
# session 2) â€” wasting command budget AND running flapped buildings at ~50%
# duty cycle. A building's toggle may change at most once per cooldown.
# Offline eval was a wash (25/64 +20.5 vs 26/64 +21.4) so offline stays v5.
TOGGLE_COOLDOWN_TICKS = 96    # 4 s at 24 tps

SCOUT_MIN_TICK   = 48
SCOUT_ORBIT_FRAC = 0.35

MAX_ITEM_HUNTERS = 3

KITE_RANGE      = 35.0
KITE_FLEE_DIST  = 60.0
CIRCLE_BACKLINE = 80.0

COUNTER_LOCK_DUR = 120
STAGING_RADIUS   = 250.0

UPGRADE_RESERVE   = 600
# When resources exceed this we're hoarding â€” spend aggressively (small reserve,
# multiple upgrades per cycle) so income converts to tech instead of piling up.
SURPLUS_THRESHOLD      = 3000
MAX_UPGRADES_PER_CYCLE = 3
# Re-issue an upgrade if the server hasn't reflected it within this many ticks
# (a dropped/rejected command must not block that upgrade forever).
PENDING_TTL = 16
# Economy upgrade (refinery mining_rate) fires behind only this small reserve,
# even under pressure â€” it compounds income and is the lever out of a starved
# economy.
ECON_UPGRADE_RESERVE = 60   # small buffer â†’ mining upgrades start early (econ-first)
# Prioritise econ early: start mining upgrades as soon as we hold a node and have
# a few units (bigger econ â†’ bigger late-game army).
ECON_UPGRADE_MIN_NODES = 1
ECON_UPGRADE_MIN_UNITS = 4

# Upgrade-priority plan (economy-first, then balanced unit tech, econ never stops):
#   1. RUSH mining_rate to ECON_RUSH_TARGET fast (small reserve).
#   2. Then max the unit upgrades for our 2-building army comp, picking the
#      LEAST-upgraded slot each time so the comp stays balanced (not all into one).
#   3. Thereafter alternate: keep mining on pace with the unit tech so economy
#      keeps compounding all game (no hard mining cap).
ECON_RUSH_TARGET = 10
UNIT_UPGRADES    = ("spawn_rate", "weapon_damage", "armor", "move_speed")
# Our army composition: circle (ranged DPS) + triangle (fast, captures nodes).
# The two unit buildings we run and upgrade. ("squarracks","circhery") = square+circle.
COMP_BUILDINGS   = ("circhery", "triables")
COMP_UNIT_TYPES  = ("circle", "triangle")

# Canonical unit/building/upgrade tables. As of SDK 0.5.0 these are served by
# load_specs() (the same data simple_ai.rs / game_specs is built from), so we
# pull them at import instead of hand-mirroring the Rust constants â€” no more
# drift when the engine retunes a cost. Baked-in literals are kept only as an
# offline fallback. Note healing_aura is now a real hematite upgrade (it used to
# be omitted because the old Python SDK didn't expose it).
_FALLBACK_UPGRADE_BASE_COSTS = {
    "spawn_rate": 150, "weapon_damage": 200, "armor": 200,
    "move_speed": 250, "mining_rate": 100, "healing_aura": 500,
}
_FALLBACK_UPGRADE_MAX_LEVEL = {  # None == uncapped
    "spawn_rate": None, "weapon_damage": None, "armor": None,
    "move_speed": None, "mining_rate": None, "healing_aura": 1,
}
_FALLBACK_VALID_UPGRADES = {
    "squarracks": ("spawn_rate", "weapon_damage", "armor", "move_speed"),
    "circhery":   ("spawn_rate", "weapon_damage", "armor"),
    "triables":   ("spawn_rate", "weapon_damage", "armor", "move_speed"),
    "hematite":   ("mining_rate", "healing_aura"),
    "arrow_tower": (),
}
_FALLBACK_MILITARY_KINDS = {"squarracks", "circhery", "triables"}
_FALLBACK_BUILDING_TO_UNIT = {
    "squarracks": "square", "circhery": "circle", "triables": "triangle",
}


def _derive_specs():
    """(base_costs, max_levels, valid_upgrades, military_kinds, building_to_unit)
    from load_specs(), falling back to the baked-in literals if the SDK can't
    provide them (e.g. offline)."""
    if _load_specs is None:
        return (_FALLBACK_UPGRADE_BASE_COSTS, _FALLBACK_UPGRADE_MAX_LEVEL,
                _FALLBACK_VALID_UPGRADES, _FALLBACK_MILITARY_KINDS,
                _FALLBACK_BUILDING_TO_UNIT)
    try:
        gs = _load_specs()
        base_costs = {n: u.base_cost for n, u in gs.upgrades.items()}
        max_levels = {n: u.max_level for n, u in gs.upgrades.items()}
        valid = {n: tuple(b.valid_upgrades) for n, b in gs.buildings.items()}
        military = {n for n, b in gs.buildings.items() if b.is_military}
        b2u = {n: b.produces for n, b in gs.buildings.items() if b.produces}
        return base_costs, max_levels, valid, military, b2u
    except Exception as exc:  # pragma: no cover
        if False: print(f"[simple_ai] load_specs() failed ({exc}); using baked-in specs", flush=True)
        return (_FALLBACK_UPGRADE_BASE_COSTS, _FALLBACK_UPGRADE_MAX_LEVEL,
                _FALLBACK_VALID_UPGRADES, _FALLBACK_MILITARY_KINDS,
                _FALLBACK_BUILDING_TO_UNIT)


(UPGRADE_BASE_COSTS, UPGRADE_MAX_LEVEL, VALID_UPGRADES,
 MILITARY_KINDS, _BUILDING_TO_UNIT) = _derive_specs()

GARRISON_LEAVE_FREE = 4
THREAT_RADIUS       = 120.0
OVERWHELM_MIN_FREE  = 8
OVERWHELM_RATIO     = 3
NODE_OWN_BONUS      = 30
NODE_NEUTRAL_BONUS  = 15
NODE_ENEMY_BONUS    = 5
NODE_COVER_RADIUS   = 200.0  # 2 * GARRISON_RADIUS

# MILITARY_KINDS / _BUILDING_TO_UNIT are derived from load_specs() above.

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _dist(ax, ay, bx, by):
    return math.hypot(ax - bx, ay - by)

def _dist_sq(ax, ay, bx, by):
    dx = ax - bx; dy = ay - by
    return dx * dx + dy * dy

def _circle_backline(tx, ty, bx, by):
    dx = bx - tx; dy = by - ty
    ln = math.hypot(dx, dy) or 1.0
    return tx + (dx / ln) * CIRCLE_BACKLINE, ty + (dy / ln) * CIRCLE_BACKLINE

def _kite_pos(ux, uy, enemy_units):
    kite_sq = KITE_RANGE * KITE_RANGE
    melee = [
        e for e in enemy_units
        if e.unit_type in ("square", "triangle")
        and _dist_sq(ux, uy, e.x, e.y) <= kite_sq
    ]
    if not melee:
        return None
    t = min(melee, key=lambda e: _dist_sq(ux, uy, e.x, e.y))
    dx = ux - t.x; dy = uy - t.y
    ln = math.hypot(dx, dy) or 1.0
    return ux + (dx / ln) * KITE_FLEE_DIST, uy + (dy / ln) * KITE_FLEE_DIST

def _score_target(bx, by, base_x, base_y, enemy_units):
    d = _dist(base_x, base_y, bx, by)
    defenders = sum(1 for u in enemy_units if _dist_sq(u.x, u.y, bx, by) <= 200.0 ** 2)
    return (d + defenders * 40.0) * 0.7

def _best_attack_target(enemy_buildings, base_x, base_y, enemy_units):
    mil = [b for b in enemy_buildings if b.kind in MILITARY_KINDS]
    if not mil:
        return None
    b = min(mil, key=lambda b: _score_target(b.x, b.y, base_x, base_y, enemy_units))
    return b.x, b.y

def _best_harass_target(enemy_buildings, base_x, base_y, enemy_units, main_target):
    mil = [b for b in enemy_buildings if b.kind in MILITARY_KINDS]
    if main_target:
        mx, my = main_target
        mil = [b for b in mil if _dist_sq(b.x, b.y, mx, my) >= 200.0 ** 2]
    if not mil:
        return None
    def _score(b):
        defenders = sum(1 for u in enemy_units if _dist_sq(u.x, u.y, b.x, b.y) <= 200.0 ** 2)
        return (defenders, _dist_sq(base_x, base_y, b.x, b.y))
    b = min(mil, key=_score)
    return b.x, b.y

def _recruit_nearest(units_list, assigned, tx, ty, count):
    candidates = sorted(
        [(i, _dist_sq(u.x, u.y, tx, ty)) for i, u in enumerate(units_list) if not assigned[i]],
        key=lambda c: c[1]
    )
    out = []
    for i, _ in candidates:
        if len(out) >= count:
            break
        assigned[i] = True
        out.append(i)
    return out

def _recruit_prefer_type(units_list, assigned, tx, ty, count, preferred):
    PENALTY = 500.0 ** 2
    candidates = sorted(
        [
            (i, _dist_sq(u.x, u.y, tx, ty) + (0 if u.unit_type == preferred else PENALTY))
            for i, u in enumerate(units_list) if not assigned[i]
        ],
        key=lambda c: c[1]
    )
    out = []
    for i, _ in candidates:
        if len(out) >= count:
            break
        assigned[i] = True
        out.append(i)
    return out

def _scout_waypoints(cx, cy):
    return [snap_to_patch(x, y) for x, y in _scout_waypoints_raw(cx, cy)]


def _scout_waypoints_raw(cx, cy):
    rx = WORLD_W * SCOUT_ORBIT_FRAC
    ry = WORLD_H * SCOUT_ORBIT_FRAC
    return [
        (cx + rx, cy),
        (cx,      cy + ry),
        (cx - rx, cy),
        (cx,      cy - ry),
    ]

# ---------------------------------------------------------------------------
# Bot class
# ---------------------------------------------------------------------------

class SimpleAI(Bot):
    def __init__(self):
        self.base_x   = 0.0
        self.base_y   = 0.0
        self.center_x = WORLD_W / 2.0
        self.center_y = WORLD_H / 2.0

        self._enemy_tx = WORLD_W
        self._enemy_ty = WORLD_H

        self._main_wave_ids  : set[int] = set()
        self._main_wave_tick : int      = 0
        self._main_target               = None

        self._harass_ids    : set[int] = set()
        self._harass_tick   : int      = 0
        self._harass_target             = None

        self._scout_id                  = None
        self._scout_wp  : int           = 0

        self._counter_kind  : str = "squarracks"
        self._counter_until : int = 0

        # Number of players in the match, captured at game_start so under_pressure
        # uses the per-enemy average (Rust:simple_ai.rs:658) instead of the raw
        # total. Defaults to 2 (1v1) until on_game_start arrives.
        self._num_players: int = 2

        # (unit_id, command_kind) -> (target_x, target_y) of the last command
        # we issued. Keyed on kind so AttackMove and Move don't suppress each
        # other when they happen to share coordinates. Used to stay under the
        # server's 10 cmd/s budget by not re-issuing identical orders.
        self._last_target: dict[tuple[int, str], tuple[float, float]] = {}

        # (building_id, upgrade_kind) -> level we expected after issuing the
        # request. Suppresses spamming the same Upgrade every decision cycle
        # while the server processes it.
        self._pending_upgrade: dict[tuple[int, str], int] = {}

        # Big blind for the betting meta-game; refreshed from the mulligan obs.
        self._big_blind: int = 100

        # building_id -> tick of last ToggleSpawn we sent (v6 hysteresis).
        self._last_toggle: dict[int, int] = {}

        # Economy snapshot for the upgrade policy, refreshed each tick.
        self._unit_count: int = 0
        self._eco_nodes: int = 0

        self._tick: int = 0           # current game tick (for upgrade-pending TTL)

        # Mid-game standing (updated each tick) so the betting policy can bet on
        # how the game is actually going, not just on the starting item draft.
        self._in_game: bool = False   # True once the RTS has started (on_tick fired)

        # Command-rate token bucket (v4, online-only â€” see constants above).
        self.rate_limit: bool = False
        self._cmd_tokens: float = CMD_BUCKET_CAPACITY
        self._cmd_last_tick: int = 0
        self._rts_units: int = 0      # our current army size
        self._rts_nodes: int = 0      # nodes we control
        self._my_score: int = 0       # our leaderboard score
        self._best_other_score: int = 0  # best opponent's score
        self._rerolls_done: int = 0   # mulligan rerolls used this game (cap: 2)

    def on_game_start(self, data: dict) -> None:
        self._in_game = False
        self._rts_units = 0
        self._rts_nodes = 0
        self._rerolls_done = 0
        ww = data.get("world_width",  WORLD_W)
        wh = data.get("world_height", WORLD_H)
        self.center_x = ww / 2.0
        self.center_y = wh / 2.0
        # num_players may also live under "players" as a list â€” fall back if so.
        np = data.get("num_players")
        if np is None:
            players = data.get("players") or []
            np = len(players) if players else 2
        self._num_players = max(2, int(np))
        self._last_target.clear()
        self._pending_upgrade.clear()
        self._cmd_tokens = CMD_BUCKET_CAPACITY
        self._cmd_last_tick = 0
        self._last_toggle = {}
        # Omit map_info from the log line — under run_local it carries the full
        # terrain grid (~20k chars/game) and drowns eval output.
        _brief = {k: v for k, v in data.items() if k != "map_info"}
        if False: print(f"[simple_ai] game start: {_brief}", flush=True)

    def _emit_toggle(self, actions, building, want_on: bool) -> None:
        """ToggleSpawn with hysteresis (v6, online-only â€” see constants)."""
        if building.spawn_toggle == want_on:
            return
        if self.rate_limit:
            last = self._last_toggle.get(building.id)
            if last is not None and (self._tick - last) < TOGGLE_COOLDOWN_TICKS:
                return
        actions.append(ToggleSpawn(building.id, want_on))
        self._last_toggle[building.id] = self._tick

    # â”€â”€ command-rate budget (v4, online-only) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    _CMD_PRIORITY = {"ToggleSpawn": 0, "Upgrade": 1, "AttackMoveGroup": 2,
                     "MoveGroup": 2, "AttackGroup": 2, "AttackMove": 3,
                     "Move": 3, "Attack": 3, "Halt": 3}

    def _forget(self, a) -> None:
        """Erase the dedup bookkeeping for a dropped command so it re-emits
        on a later cycle instead of being suppressed forever."""
        t = type(a).__name__
        if t == "AttackMove":
            self._last_target.pop((a.unit_id, "attack_move"), None)
        elif t == "Move":
            self._last_target.pop((a.unit_id, "move"), None)
        elif t in ("AttackMoveGroup", "MoveGroup"):
            for uid in a.unit_ids:
                self._last_target.pop((uid, "attack_move"), None)
        elif t == "AttackGroup":
            for uid in a.unit_ids:
                self._last_target.pop((uid, "attack_unit"), None)
        elif t == "Upgrade":
            self._pending_upgrade.pop((a.building_id, a.upgrade_type), None)

    def on_tick(self, state) -> list:
        actions = self._think(state)
        if not actions or not self.rate_limit:
            return actions
        dt = max(0, state.tick - self._cmd_last_tick)
        self._cmd_last_tick = state.tick
        self._cmd_tokens = min(CMD_BUCKET_CAPACITY,
                               self._cmd_tokens + dt * CMD_REFILL_PER_TICK)
        budget = int(self._cmd_tokens)
        if len(actions) <= budget:
            self._cmd_tokens -= len(actions)
            return actions

        def key(i):
            a = actions[i]
            cls = self._CMD_PRIORITY.get(type(a).__name__, 3)
            size = len(getattr(a, "unit_ids", ())) or 1
            return (cls, -size, i)

        order = sorted(range(len(actions)), key=key)
        kept_idx = sorted(order[:budget])
        for i in order[budget:]:
            self._forget(actions[i])
        self._cmd_tokens -= len(kept_idx)
        return [actions[i] for i in kept_idx]

    def _think(self, state) -> list:
        tick = state.tick
        if tick % AI_TICK_INTERVAL != 0:
            return []
        self._tick = tick

        actions = []
        self._gc_targets(state)
        my_units        = state.my_units
        my_buildings    = state.my_buildings
        enemy_units     = state.enemy_units
        enemy_buildings = state.enemy_buildings
        resources       = state.resources
        unit_ids        = {u.id for u in my_units}

        if my_buildings:
            self.base_x = sum(b.x for b in my_buildings) / len(my_buildings)
            self.base_y = sum(b.y for b in my_buildings) / len(my_buildings)

        # Enemy target: farthest enemy building (their "main"), else mirror corner.
        if enemy_buildings:
            eb = max(enemy_buildings, key=lambda b: _dist_sq(self.base_x, self.base_y, b.x, b.y))
            self._enemy_tx, self._enemy_ty = eb.x, eb.y
        else:
            self._enemy_tx, self._enemy_ty = snap_to_patch(WORLD_W - self.base_x,
                                                           WORLD_H - self.base_y)

        self._main_wave_ids &= unit_ids
        self._harass_ids    &= unit_ids
        if self._scout_id not in unit_ids:
            self._scout_id = None

        unit_count     = len(my_units)
        # Snapshot economy state for the upgrade policy (mining is gated on
        # actually controlling nodes â€” see _upgrades).
        self._unit_count = unit_count
        self._eco_nodes  = sum(1 for n in state.resource_nodes if n.control == "own")
        # Snapshot RTS standing for the mid-game betting policy.
        self._in_game    = True
        self._rts_units  = unit_count
        self._rts_nodes  = self._eco_nodes
        # Live leaderboard from state.scores â€” the real "am I winning" signal.
        scores = getattr(state, "scores", None) or []
        slot = getattr(state, "player_slot", None)
        if scores and slot is not None and 0 <= slot < len(scores):
            self._my_score = scores[slot]
            self._best_other_score = max([s for i, s in enumerate(scores) if i != slot] or [0])
        is_rich        = resources >= RICH_THRESHOLD

        # Defensive posture: only attack enemy bases once we've massed an army.
        # Below the threshold, disband any standing attack squads so those units
        # return to economy / node / defense duty.
        allow_attack = unit_count >= ATTACK_MIN_ARMY
        if not allow_attack:
            self._main_wave_ids.clear()
            self._harass_ids.clear()
        # Rust:simple_ai.rs:658-661 â€” average per-enemy count so the 0.75
        # threshold scales correctly in 2v2 / FFA. In 1v1 this is identical
        # to len(enemy_units).
        num_enemies     = max(1, self._num_players - 1)
        avg_enemy_count = len(enemy_units) / num_enemies
        under_pressure  = avg_enemy_count > 0 and unit_count < avg_enemy_count * 0.75

        # ----------------------------------------------------------------
        # 1. Production â€” run a fixed 2-unit army comp (COMP_BUILDINGS =
        # circle + triangle) so upgrades and composition stay consistent.
        # primary/secondary are still derived (for main-wave unit preference).
        # ----------------------------------------------------------------
        if tick < EARLY_CAV_TICKS:
            primary = "triables"
        else:
            primary = self._pick_counter(enemy_units, tick)
        secondary = {"squarracks": "triables", "circhery": "squarracks", "triables": "circhery"}.get(primary, "squarracks")
        effective_cap = RICH_ARMY_CAP if is_rich else ARMY_CAP

        if unit_count >= effective_cap:
            active: set[str] = set()
        elif is_rich or under_pressure:
            active = {"squarracks", "circhery", "triables"}  # flood all 3 when rich / behind
        elif resources >= EXPAND_THRESHOLD and tick >= EXPAND_MIN_TICK:
            active = set(COMP_BUILDINGS)                       # steady state: our 2-unit comp
        else:
            active = {"triables"}                              # early / low-econ: triangle rush

        # v7: mining kickstart. In marginal games income (~1/tick from 1-2
        # nodes) never pools the 160 res for mining level 1 because the spawn
        # drain (3/tick/building) eats it â€” so the +25%/level compounding
        # never starts. Once we hold a node and have a few units, pause
        # spawning until the first mining upgrade is affordable (~100-160
        # ticks), then resume. Only for level 0; later levels ride EXPAND res.
        # 64-game eval: 28/64 +26.8 vs v5 26/64 +21.4, biggest gain in the
        # weakest seed block (4->6 wins) â€” exactly the diagnosed population.
        # v8: kickstart extends through mining level 2 (a second pause banks
        # the 260-res lump), gated to army<25 â€” past that, EXPAND-level income
        # buys upgrades without pausing. 64-game eval: 31/64 +36.2 vs v7
        # 28/64 +26.8, better in all four seed blocks.
        if active and self._eco_nodes >= ECON_UPGRADE_MIN_NODES \
                and unit_count >= ECON_UPGRADE_MIN_UNITS \
                and unit_count < NODE_EARLY_MAX_ARMY:
            _ref = next((b for b in my_buildings if b.kind == "hematite"), None)
            if _ref is not None:
                _mlv = _ref.upgrades.get("mining_rate", 0)
                _cost = UPGRADE_BASE_COSTS["mining_rate"] * (_mlv + 1)
                if _mlv < 2 and resources < _cost + ECON_UPGRADE_RESERVE:
                    active = set()

        for b in my_buildings:
            if b.kind not in MILITARY_KINDS:
                continue
            self._emit_toggle(actions, b, b.kind in active)

        # ----------------------------------------------------------------
        # 2. Upgrades (under_pressure handled inside _upgrades itself)
        # ----------------------------------------------------------------
        actions += self._upgrades(my_buildings, resources, primary, secondary, is_rich, under_pressure)

        # ----------------------------------------------------------------
        # 3. Assignment tracking
        # ----------------------------------------------------------------
        units_list = list(my_units)
        assigned   = [False] * len(units_list)
        idx_by_id  = {u.id: i for i, u in enumerate(units_list)}

        for uid in self._main_wave_ids:
            if uid in idx_by_id:
                assigned[idx_by_id[uid]] = True
        for uid in self._harass_ids:
            if uid in idx_by_id:
                assigned[idx_by_id[uid]] = True
        if self._scout_id is not None and self._scout_id in idx_by_id:
            assigned[idx_by_id[self._scout_id]] = True

        # ----------------------------------------------------------------
        # 3b. OPENING (FFA v2): no owned node + tiny army â†’ the whole army
        # moves as ONE ball to the single best nearby node until the first
        # capture lands. Splitting the 2-3 opening triangles across nodes,
        # or letting them trade with a scout, means income never starts and
        # the game is economically lost by ~tick 900 (probed, seed 200014).
        # Skips all other unit micro â€” with <= OPENING_MAX_UNITS there is
        # nothing to spare for garrison/scout/harass anyway.
        # ----------------------------------------------------------------
        if self._eco_nodes == 0 and 0 < unit_count <= OPENING_MAX_UNITS:
            best = None
            best_score = -1e18
            for node in state.resource_nodes:
                if node.control == "own":
                    continue
                d = _dist(node.x, node.y, self.base_x, self.base_y)
                if d > OPENING_NODE_RADIUS:
                    continue
                defenders = sum(
                    1 for e in enemy_units
                    if _dist_sq(e.x, e.y, node.x, node.y) <= GARRISON_RADIUS ** 2
                )
                if defenders >= OPENING_ENEMY_AVOID:
                    continue
                score = node.richness * 10.0 - d / 60.0 - defenders * 8.0
                if score > best_score:
                    best_score = score
                    best = node
            if best is not None:
                self._emit_attack_move_group(
                    actions, [u.id for u in units_list], best.x, best.y
                )
                return actions

        # ----------------------------------------------------------------
        # 4. Compute targets
        # ----------------------------------------------------------------
        main_target = _best_attack_target(enemy_buildings, self.base_x, self.base_y, enemy_units)
        if main_target:
            self._main_target = main_target
        elif self._main_target is None:
            self._main_target = (self._enemy_tx, self._enemy_ty)

        harass_target = _best_harass_target(
            enemy_buildings, self.base_x, self.base_y, enemy_units, self._main_target
        )
        if harass_target:
            self._harass_target = harass_target

        # Recall main wave if base is under heavy attack.
        base_threats = sum(
            1 for u in enemy_units
            if _dist_sq(u.x, u.y, self.base_x, self.base_y) <= GARRISON_SCAN_R ** 2
        )
        if base_threats >= BASE_RECALL_THRESH and self._main_wave_ids:
            self._emit_attack_move_group(actions, list(self._main_wave_ids), self.base_x, self.base_y)
            self._main_wave_ids.clear()

        if self._main_wave_ids:
            no_targets = not any(b.kind in MILITARY_KINDS for b in enemy_buildings)
            if (
                tick - self._main_wave_tick > WAVE_STALL_TICKS
                or len(self._main_wave_ids) <= WAVE_DEPLETED
                or no_targets
            ):
                self._main_wave_ids.clear()
        if self._harass_ids:
            if tick - self._harass_tick > HARASS_STALL_TICKS or len(self._harass_ids) <= 1:
                self._harass_ids.clear()

        # ----------------------------------------------------------------
        # 4b. Lock units parked on resource nodes â€” but only up to NODE_LOCK_CAP
        # per node. One unit already holds a node (control flips inside the
        # capture radius), so gluing every nearby unit to it just starves
        # expansion: surplus bodies pile on 1-2 home nodes while other nodes sit
        # empty. Capping the lock frees the surplus so sections 7/7b can spread
        # them onto uncaptured nodes. Closest units claim the slots first.
        # ----------------------------------------------------------------
        nodes_list = list(state.resource_nodes)
        garrison_radius_sq = GARRISON_RADIUS ** 2
        node_locked = [0] * len(nodes_list)
        # (unit_idx, node_idx, dist_sq) for every in-radius pairing, nearest first
        pairs = []
        for i, u in enumerate(units_list):
            if assigned[i]:
                continue
            for ni, n in enumerate(nodes_list):
                d = _dist_sq(u.x, u.y, n.x, n.y)
                if d <= garrison_radius_sq:
                    pairs.append((d, i, ni))
        pairs.sort()
        for _d, i, ni in pairs:
            if assigned[i] or node_locked[ni] >= NODE_LOCK_CAP:
                continue
            assigned[i] = True
            node_locked[ni] += 1

        # ----------------------------------------------------------------
        # 5. Drive existing main wave
        # ----------------------------------------------------------------
        if self._main_wave_ids and self._main_target:
            tx, ty = self._main_target
            bx, by = _circle_backline(tx, ty, self.base_x, self.base_y)
            melee_drive_uids: list[int] = []
            circle_backline_uids: list[int] = []
            for uid in self._main_wave_ids:
                if uid not in idx_by_id:
                    continue
                u = units_list[idx_by_id[uid]]
                if u.unit_type == "circle":
                    kp = _kite_pos(u.x, u.y, enemy_units)
                    if kp:
                        self._emit_move(actions, uid, kp[0], kp[1])
                    elif not u.has_target:
                        circle_backline_uids.append(uid)
                else:
                    if not u.has_target:
                        melee_drive_uids.append(uid)
            self._emit_attack_move_group(actions, melee_drive_uids, tx, ty)
            self._emit_attack_move_group(actions, circle_backline_uids, bx, by)

        if self._harass_ids and self._harass_target:
            htx, hty = self._harass_target
            harass_drive_uids: list[int] = []
            for uid in self._harass_ids:
                if uid not in idx_by_id:
                    continue
                u = units_list[idx_by_id[uid]]
                if not u.has_target:
                    harass_drive_uids.append(uid)
            self._emit_attack_move_group(actions, harass_drive_uids, htx, hty)

        # ----------------------------------------------------------------
        # 6. Garrison
        # Rust:simple_ai.rs:953-1008. Critically caps garrison at
        # (unit_count - GARRISON_LEAVE_FREE) so a small army isn't fully
        # garrisoned â€” there always have to be units free for nodes/attack.
        # ----------------------------------------------------------------
        threat_count = base_threats
        desired_garrison = int(GARRISON_BASE + threat_count * GARRISON_PER_THREAT)
        free_units_for_garrison = sum(1 for a in assigned if not a)
        garrison_size = max(0, min(
            GARRISON_MAX,
            desired_garrison,
            free_units_for_garrison - GARRISON_LEAVE_FREE,
        ))
        garrison_idxs = _recruit_nearest(units_list, assigned, self.base_x, self.base_y, garrison_size)

        nearby_threats = [
            e for e in enemy_units
            if _dist_sq(e.x, e.y, self.base_x, self.base_y) <= (GARRISON_DEFEND_R * 1.5) ** 2
        ]
        # Bucket garrison units by chosen threat so N units engaging M threats
        # send M AttackMoveGroup commands instead of N individual AttackMoves.
        # This is what was producing the residual "AttackMoveÃ—9" rate warnings.
        threat_buckets: dict[tuple[float, float], list[int]] = {}
        garrison_return_uids: list[int] = []
        for i in garrison_idxs:
            u = units_list[i]
            if nearby_threats:
                t = min(nearby_threats, key=lambda e: _dist_sq(e.x, e.y, u.x, u.y))
                threat_buckets.setdefault((t.x, t.y), []).append(u.id)
            elif not u.has_target:
                garrison_return_uids.append(u.id)
        for (tx, ty), uids in threat_buckets.items():
            self._emit_attack_move_group(actions, uids, tx, ty)
        self._emit_attack_move_group(actions, garrison_return_uids, self.base_x, self.base_y)

        # ----------------------------------------------------------------
        # 7. Node garrisoning. Faithful port of Rust simple_ai.rs:1093-1215.
        # Sort by (deficit + richness*10 + ownership_bonus): OWN nodes win the
        # tie-break so we re-garrison the eco we already have before chasing
        # neutrals. Cross-node exclusion stops us pulling a guard off node A
        # to defend node B. Triangle-preferred recruit because they're fast
        # capturers.
        # ----------------------------------------------------------------
        # v5: winner builtins hold 10-20 nodes late; MAX_NODE_GARRISON=18
        # capped us at ~9 nodes no matter how big the army got. With a large
        # army, spend more of it on economy â€” each staffed node is income
        # (nodes are presence-mines, see probe_node_income.py).
        node_cap = 36 if unit_count >= 75 else MAX_NODE_GARRISON
        max_node_garrison = min(node_cap, int(unit_count * NODE_ARMY_FRAC))

        # Index nodes by distance from base (used as a stable tie-break and for
        # the all_nodes/idx mapping).
        ranked_nodes = sorted(
            enumerate(state.resource_nodes),
            key=lambda kv: _dist_sq(kv[1].x, kv[1].y, self.base_x, self.base_y),
        )

        # Count own units currently within GARRISON_RADIUS of each node. Includes
        # ALL my_units (not just unassigned) because units locked by section 4b
        # still count as held capacity.
        node_counts: list[int] = []
        for _, node in ranked_nodes:
            node_counts.append(sum(
                1 for u in units_list
                if _dist_sq(u.x, u.y, node.x, node.y) <= garrison_radius_sq
            ))

        # Nodes sitting inside/next to a visible enemy base â€” flag them so we
        # never trickle garrison/scout units into the grinder (see the user's
        # "streaming units to their death" observation).
        enemy_bldgs = state.enemy_buildings
        danger_sq = ENEMY_BASE_DANGER_RADIUS ** 2
        near_enemy_base = [
            bool(enemy_bldgs) and any(
                _dist_sq(node.x, node.y, b.x, b.y) <= danger_sq for b in enemy_bldgs)
            for _, node in ranked_nodes
        ]

        # Per-node target capacity. 0.5.0 exposes node.contested, so reinforce
        # any node currently being fought over (even one we already own) to the
        # heavier contest garrison instead of the steady-state two. A node in an
        # enemy base gets target 0 â€” the main army takes it, not a drip of guards.
        node_targets: list[int] = []
        for di, (_, node) in enumerate(ranked_nodes):
            contested = getattr(node, "contested", False)
            if near_enemy_base[di]:
                node_targets.append(0)
            elif node.control in ("own", "neutral") and not contested:
                node_targets.append(GARRISON_PER_NODE)
            else:
                node_targets.append(CONTEST_PER_NODE)

        # Priority queue: filter to nodes with deficit > 0, score by
        # ownership + richness + deficit, sort descending.
        # FFA v2: distance from base penalizes the score, and while the
        # army is small we refuse to dispatch beyond NODE_EARLY_RADIUS at all.
        early_lockdown = unit_count < NODE_EARLY_MAX_ARMY
        priority: list[tuple[int, float]] = []  # (rank_index, score)
        for di, (_, node) in enumerate(ranked_nodes):
            deficit = node_targets[di] - node_counts[di]
            if deficit <= 0:
                continue
            node_dist = _dist(node.x, node.y, self.base_x, self.base_y)
            if early_lockdown and node_dist > NODE_EARLY_RADIUS:
                continue
            richness_bonus = int(node.richness * 10)
            if node.control == "own":
                ownership_bonus = NODE_OWN_BONUS
            elif node.control == "neutral":
                ownership_bonus = NODE_NEUTRAL_BONUS
            else:
                ownership_bonus = NODE_ENEMY_BONUS
            priority.append((di, deficit + richness_bonus + ownership_bonus
                             - node_dist * NODE_DIST_PENALTY))
        priority.sort(key=lambda x: x[1], reverse=True)

        node_garrison_budget = max(0, max_node_garrison - sum(node_counts))

        for di, _score in priority:
            if node_garrison_budget == 0:
                break
            _, node = ranked_nodes[di]
            deficit = max(0, node_targets[di] - node_counts[di])
            if deficit == 0:
                continue
            to_send = min(deficit, node_garrison_budget)

            # Cross-node exclusion: mask out units within GARRISON_RADIUS of
            # any OTHER own node that's still under its target capacity, so
            # we don't pull a guard off an underprotected friendly node.
            # Rust:simple_ai.rs:1166-1181.
            temp_assigned = list(assigned)
            for other_di, (_, other_node) in enumerate(ranked_nodes):
                if other_di == di:
                    continue
                if other_node.control != "own":
                    continue
                if node_counts[other_di] >= node_targets[other_di]:
                    continue
                for ui, u in enumerate(units_list):
                    if _dist_sq(u.x, u.y, other_node.x, other_node.y) <= garrison_radius_sq:
                        temp_assigned[ui] = True

            recruited = _recruit_prefer_type(
                units_list, temp_assigned, node.x, node.y, to_send, "triangle"
            )
            if not recruited:
                continue
            # Enemy-held node: only commit if we can send a group that overpowers
            # the local defender â€” don't feed it one unit at a time. Wait for more.
            if (node.control not in ("own", "neutral")
                    and len(recruited) < MIN_ENEMY_CAPTURE):
                continue
            for ui in recruited:
                assigned[ui] = True
                node_counts[di] += 1
                node_garrison_budget -= 1
            self._emit_attack_move_group(
                actions, [units_list[ui].id for ui in recruited], node.x, node.y
            )

        # 7b. Roaming Triangle scouts: after the budget, send one Triangle to
        # any uncaptured node not already covered. No range limit. Per Rust
        # simple_ai.rs:1198-1215.
        scouts_sent = 0
        node_cover_sq = NODE_COVER_RADIUS ** 2
        for di, (_, node) in enumerate(ranked_nodes):
            if scouts_sent >= MAX_NODE_SCOUTS:
                break
            # Only a lone scout for SAFE NEUTRAL nodes. Never solo-charge an
            # enemy-held node or one in an enemy base â€” that's the death-stream.
            # Enemy nodes are taken by grouped garrison recruits (section 7).
            if node.control != "neutral" or near_enemy_base[di]:
                continue
            # FFA: no lone scouts to distant nodes while the army is small â€”
            # singles crossing the map in 8p just feed the neighbors.
            if early_lockdown and _dist(node.x, node.y, self.base_x, self.base_y) > NODE_EARLY_RADIUS:
                continue
            already_covered = any(
                assigned[ui] and _dist_sq(u.x, u.y, node.x, node.y) <= node_cover_sq
                for ui, u in enumerate(units_list)
            )
            if already_covered:
                continue
            recruited = _recruit_prefer_type(
                units_list, assigned, node.x, node.y, 1, "triangle"
            )
            if recruited:
                self._emit_attack_move_group(
                    actions, [units_list[ui].id for ui in recruited], node.x, node.y
                )
                scouts_sent += 1

        # ----------------------------------------------------------------
        # 8. Scout. Rust:simple_ai.rs:1010-1056.
        # Only spawn a scout when there's a real surplus; retreat on threat;
        # tighter waypoint threshold so we actually orbit instead of cutting
        # corners.
        # ----------------------------------------------------------------
        if tick >= SCOUT_MIN_TICK:
            if self._scout_id is None:
                # Surplus rule: don't peel off a scout until the army can spare it.
                if unit_count > garrison_size + MAIN_SQUAD_SIZE:
                    recs = _recruit_nearest(units_list, assigned, self.center_x, self.center_y, 1)
                    if recs:
                        self._scout_id = units_list[recs[0]].id

            if self._scout_id is not None and self._scout_id in idx_by_id:
                scout = units_list[idx_by_id[self._scout_id]]
                # Threat retreat: if any enemy is within THREAT_RADIUS, run home.
                nearest = min(
                    (e for e in enemy_units),
                    key=lambda e: _dist_sq(e.x, e.y, scout.x, scout.y),
                    default=None,
                )
                threat_sq = THREAT_RADIUS ** 2
                if nearest is not None and _dist_sq(nearest.x, nearest.y, scout.x, scout.y) <= threat_sq:
                    self._emit_move(actions, scout.id, self.base_x, self.base_y)
                else:
                    waypoints = _scout_waypoints(self.center_x, self.center_y)
                    wp = waypoints[self._scout_wp % 4]
                    if _dist_sq(scout.x, scout.y, wp[0], wp[1]) < 60.0 ** 2:
                        self._scout_wp = (self._scout_wp + 1) % 4
                        wp = waypoints[self._scout_wp]
                    if not scout.has_target:
                        self._emit_move(actions, scout.id, wp[0], wp[1])

        # ----------------------------------------------------------------
        # 9. Farm neutrals: grab dropped items and kill nearby stars. Both are
        # free economy/power while we turtle. Runs AFTER node garrison, so nodes
        # keep priority; sends units to the ACTUAL entity positions (the old code
        # just sent "hunters" to the map centre and never touched stars).
        # ----------------------------------------------------------------
        items = list(getattr(state, "dropped_items", None) or [])
        stars = list(getattr(state, "stars", None) or [])

        # nearest dropped items: one closest free unit each
        for it in sorted(items, key=lambda z: _dist_sq(z.x, z.y, self.base_x, self.base_y))[:MAX_ITEM_HUNTERS]:
            recs = _recruit_nearest(units_list, assigned, it.x, it.y, 1)
            uids = [units_list[i].id for i in recs if not units_list[i].has_target]
            self._emit_attack_move_group(actions, uids, it.x, it.y)

        # nearby stars: send a squad to KILL each. Stars are neutral, so
        # attack-move won't engage them â€” must target by id (attack_unit).
        near_stars = sorted(
            (s for s in stars
             if _dist_sq(s.x, s.y, self.base_x, self.base_y) <= STAR_HUNT_RADIUS ** 2
             and not any(_dist_sq(e.x, e.y, s.x, s.y) <= STAR_SAFE_RADIUS ** 2
                         for e in enemy_units)),
            key=lambda z: _dist_sq(z.x, z.y, self.base_x, self.base_y),
        )[:MAX_STAR_HUNTS]
        for s in near_stars:
            # Size the kill squad by star tier (green 5 / orange 15 / red 20).
            squad = STAR_SQUAD_BY_TIER.get(getattr(s, "tier", 0), 5)
            recs = _recruit_nearest(units_list, assigned, s.x, s.y, squad)
            # Only commit if we mustered enough to actually kill it (don't feed it).
            if len(recs) < squad:
                for i in recs:  # release under-strength recruits back to the pool
                    assigned[i] = False
                continue
            self._emit_attack_unit_group(actions, [units_list[i].id for i in recs], s.id)

        # ----------------------------------------------------------------
        # 10. Main wave launch. Rust:simple_ai.rs:1284-1311.
        # Launches either when MAIN_SQUAD_SIZE units are staged near base, OR
        # on "overwhelm" â€” significantly more free units than enemies, or no
        # enemies at all. Squad composition prefers the primary counter unit.
        # ----------------------------------------------------------------
        if allow_attack and not self._main_wave_ids and self._main_target:
            tx, ty = self._main_target
            free_count = sum(1 for a in assigned if not a)
            staged = [
                i for i, u in enumerate(units_list)
                if not assigned[i]
                and _dist_sq(u.x, u.y, self.base_x, self.base_y) <= STAGING_RADIUS ** 2
            ]
            staged_enough = len(staged) >= MAIN_SQUAD_SIZE
            overwhelm = (
                free_count >= OVERWHELM_MIN_FREE
                and (len(enemy_units) == 0 or free_count >= len(enemy_units) * OVERWHELM_RATIO)
            )
            if staged_enough or overwhelm:
                primary_unit = _BUILDING_TO_UNIT.get(primary, "square")
                recruited = _recruit_prefer_type(
                    units_list, assigned, self.base_x, self.base_y, MAIN_SQUAD_SIZE, primary_unit,
                )
                if recruited:
                    self._main_wave_ids  = {units_list[i].id for i in recruited}
                    self._main_wave_tick = tick
                    bx, by = _circle_backline(tx, ty, self.base_x, self.base_y)
                    launch_circle_uids = [units_list[i].id for i in recruited if units_list[i].unit_type == "circle"]
                    launch_melee_uids  = [units_list[i].id for i in recruited if units_list[i].unit_type != "circle"]
                    self._emit_attack_move_group(actions, launch_circle_uids, bx, by)
                    self._emit_attack_move_group(actions, launch_melee_uids, tx, ty)

        # ----------------------------------------------------------------
        # 11. Harass squad launch. Rust:simple_ai.rs:1314-1346.
        # Gated on free_count so harass doesn't launch when the main wave
        # still needs the reserves.
        # ----------------------------------------------------------------
        free_count_for_harass = sum(1 for a in assigned if not a)
        if (
            allow_attack
            and not self._harass_ids
            and tick >= HARASS_MIN_TICK
            and unit_count >= HARASS_MIN_ARMY
            and free_count_for_harass >= MAIN_SQUAD_SIZE + HARASS_SQUAD_SIZE
            and self._harass_target
        ):
            htx, hty = self._harass_target
            recruited = _recruit_prefer_type(
                units_list, assigned, self.base_x, self.base_y, HARASS_SQUAD_SIZE, "triangle"
            )
            if recruited:
                self._harass_ids  = {units_list[i].id for i in recruited}
                self._harass_tick = tick
                self._emit_attack_move_group(
                    actions, [units_list[i].id for i in recruited], htx, hty
                )

        # ----------------------------------------------------------------
        # 12. Remaining free units. If we're cleared to attack (big army), send
        # them at the enemy; otherwise rally them home as a defensive ball so
        # they intercept incoming threats instead of feeding attrition.
        # ----------------------------------------------------------------
        residual_uids: list[int] = []
        for i, u in enumerate(units_list):
            if assigned[i]:
                continue
            if u.unit_type == "circle":
                kp = _kite_pos(u.x, u.y, enemy_units)
                if kp and not u.has_target:
                    self._emit_move(actions, u.id, kp[0], kp[1])
                    continue
            if not u.has_target:
                residual_uids.append(u.id)
        if allow_attack and self._main_target:
            self._emit_attack_move_group(actions, residual_uids, self._enemy_tx, self._enemy_ty)
        else:
            # defensive rally: hold near base (attack-move so they engage
            # anything that wanders into our economy)
            self._emit_attack_move_group(actions, residual_uids, self.base_x, self.base_y)

        return actions

    # â”€â”€ command de-dup helpers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    def _needs_command(self, uid: int, kind: str, tx: float, ty: float) -> bool:
        prev = self._last_target.get((uid, kind))
        if prev is None:
            return True
        return math.hypot(prev[0] - tx, prev[1] - ty) > TARGET_EPSILON

    def _emit_attack_move(self, actions, uid: int, tx: float, ty: float) -> None:
        if self._needs_command(uid, "attack_move", tx, ty):
            actions.append(AttackMove(uid, tx, ty))
            self._last_target[(uid, "attack_move")] = (tx, ty)

    def _emit_move(self, actions, uid: int, tx: float, ty: float) -> None:
        if self._needs_command(uid, "move", tx, ty):
            actions.append(Move(uid, tx, ty))
            self._last_target[(uid, "move")] = (tx, ty)

    def _emit_attack_move_group(self, actions, uids, tx: float, ty: float) -> None:
        """Send one AttackMoveGroup carrying every uid that genuinely needs a
        new order. Skips entirely if all uids are already aimed at (tx, ty)."""
        fresh = [uid for uid in uids if self._needs_command(uid, "attack_move", tx, ty)]
        if not fresh:
            return
        actions.append(AttackMoveGroup(fresh, tx, ty))
        for uid in fresh:
            self._last_target[(uid, "attack_move")] = (tx, ty)

    def _emit_attack_unit_group(self, actions, uids, target_id: int) -> None:
        """Attack a specific entity (e.g. a neutral star) by id. Dedups per unit
        on the target so we don't re-issue every cycle while it's being killed."""
        fresh = [uid for uid in uids
                 if self._last_target.get((uid, "attack_unit")) != (target_id,)]
        if not fresh:
            return
        actions.append(AttackGroup(fresh, target_id))
        for uid in fresh:
            self._last_target[(uid, "attack_unit")] = (target_id,)

    def _gc_targets(self, state) -> None:
        alive = {u.id for u in state.my_units}
        self._last_target = {k: t for k, t in self._last_target.items() if k[0] in alive}
        alive_buildings = {b.id for b in state.my_buildings}
        self._pending_upgrade = {
            k: lvl for k, lvl in self._pending_upgrade.items() if k[0] in alive_buildings
        }

    def _emit_upgrade(self, actions, building, kind: str) -> bool:
        """Issue Upgrade(building.id, kind) unless an equivalent request is still
        in flight. The in-flight guard EXPIRES after PENDING_TTL ticks so a
        dropped/rejected command can't block this upgrade forever."""
        current = building.upgrades.get(kind, 0)
        entry = self._pending_upgrade.get((building.id, kind))
        if entry is not None:
            expected, set_tick = entry
            # Still waiting and the request is fresh â†’ don't spam a duplicate.
            if current < expected and (self._tick - set_tick) < PENDING_TTL:
                return False
            # else: applied, or stale (assume dropped) â†’ fall through and re-issue
        actions.append(Upgrade(building.id, kind))
        self._pending_upgrade[(building.id, kind)] = (current + 1, self._tick)
        return True

    def on_game_over(self, data: dict) -> None:
        if False: print(f"[simple_ai] game over: {data}", flush=True)

    # â”€â”€ betting / draft meta-game (SDK 0.5.0) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    # The base Bot defaults are passive (always call, never reroll). These
    # override them with a bankroll-aware policy. With no hole cards, our only
    # private signal at bet time is our own starting-item draft, so we treat
    # draft strength as a proxy for RTS equity and bet by pot odds against it.
    _RARITY_WEIGHT = {"COMMON": 1.0, "UNCOMMON": 2.0, "RARE": 3.5, "LEGENDARY": 6.0}

    @staticmethod
    def _rarity_name(item) -> str:
        r = getattr(item, "rarity", None)
        if r is None:
            return "COMMON"
        return getattr(r, "name", None) or str(r).rsplit(".", 1)[-1].upper()

    def _estimate_equity(self, items) -> float:
        """Map our starting-item draft to a heads-up equity proxy in [0.42, 0.72].
        More / rarer items â†’ better expected RTS result â†’ higher equity."""
        strength = sum(self._RARITY_WEIGHT.get(self._rarity_name(it), 1.0) for it in items)
        return max(0.42, min(0.72, 0.42 + 0.03 * strength))

    @staticmethod
    def _node_xyr(n):
        if isinstance(n, dict):
            return n["x"], n["y"], n.get("richness", 0.0)
        return n.x, n.y, getattr(n, "richness", 0.0)

    def _position_strength(self, map_info):
        """Assess our OWN starting position from the pre-game map (fair: opponent
        spawns are hidden). Returns (is_weak, reason). Weak when the spawn is
        central (attackable from all sides) or lacks enough rich nearby nodes to
        build an economy on."""
        if map_info is None:
            return False, "no-map-info"
        spawn = getattr(map_info, "my_spawn", None)
        nodes = getattr(map_info, "resource_nodes", None) or []
        if not spawn:
            return False, "no-spawn"
        sx, sy = (spawn[0], spawn[1]) if isinstance(spawn, (tuple, list)) else (spawn.x, spawn.y)

        if _dist_sq(sx, sy, WORLD_W / 2, WORLD_H / 2) <= CENTRAL_RADIUS ** 2:
            return True, "central-spawn (exposed on all sides)"

        quality = 0
        for n in nodes:
            nx, ny, rich = self._node_xyr(n)
            if rich >= MIN_NODE_RICHNESS and _dist_sq(sx, sy, nx, ny) <= NEARBY_NODE_RADIUS ** 2:
                quality += 1
        if quality < MIN_QUALITY_NODES:
            return True, f"only {quality} rich node(s) near spawn (< {MIN_QUALITY_NODES})"
        return False, f"ok ({quality} rich nodes near spawn)"

    def on_bet_action(self, obs):
        to_call = max(0, int(getattr(obs, "to_call", 0)))
        me = getattr(obs, "me", None)
        bankroll = int(getattr(me, "bankroll", 0)) if me is not None else 0
        pot = int(getattr(obs, "pot", 0))

        def raise_pot(frac=1.0):
            """Raise ~frac of the pot (>= one big blind), but NEVER more than
            MAX_RAISE_FRACTION of our stack (no accidental all-in), and never
            more than we can cover. Falls back to call if we can't cover the bet."""
            if bankroll <= to_call:
                return BetDecision.call()
            amt = max(self._big_blind, int((pot or self._big_blind) * frac))
            amt = min(amt, int(bankroll * MAX_RAISE_FRACTION), bankroll - to_call)
            return BetDecision.raise_(max(1, amt))

        if not self._in_game:
            # ---- PRE-GAME (v10): NEVER FOLD, always build the pot. ----
            # Folding forfeits the whole RTS game; our bot wins ~80-92% vs the
            # builtin field, so every fresh game is hugely +EV regardless of
            # spawn. Measured in the SDK full sim (diagnostics/bet_ab.py, 128
            # games, same-process): never-fold + always-raise = +702.9
            # chips/game / 92.2% first vs the old weak-spawn fold's +580.0 /
            # 78.9% — folding was throwing away winnable games (9 8th-place
            # forfeits went to 0). Raising (not just calling) is +EV because
            # we're a heavy favourite, so pressure the pot every good position.
            return raise_pot(1.0)

        # ---- MID-GAME: bet on the live leaderboard (state.scores) ----
        best = self._best_other_score
        if best > 0:
            ratio = self._my_score / best
        else:  # no opponent scores yet â†’ fall back to army size
            ratio = 2.0 if self._rts_units >= MIDGAME_STRONG_UNITS else 1.0

        if ratio >= SCORE_LEAD_RATIO:
            return raise_pot(1.0)               # clearly ahead â†’ pressure (capped)
        if to_call <= 0:
            return BetDecision.call()           # nothing to call â†’ check, stay in free

        # Facing a bet while behind on score: CALL, never fold (v10). Folding
        # mid-game forfeits the game, and our RTS bot wins even from a
        # scoreboard deficit (score lags the eventual military result), so
        # staying in is +EV vs conceding. We don't RAISE when behind (no extra
        # chips into a pot we're not favoured in) — just call to stay alive.
        return BetDecision.call()

    def on_mulligan(self, obs):
        items = list(getattr(obs, "items", None) or [])
        self._big_blind = int(getattr(obs, "big_blind", self._big_blind) or self._big_blind)
        bankroll = int(getattr(obs, "bankroll", 0))
        # Hard cap at 2 rerolls TOTAL per game (the server re-invokes this each
        # pass and does NOT enforce the human 2-card limit, so we must â€” otherwise
        # it churns commons 4-6 times and bleeds ~400-600 chips early. Each reroll
        # costs one big blind; keep a bankroll buffer for the betting rounds too.
        remaining = MULLIGAN_MAX_REROLLS - self._rerolls_done
        if remaining <= 0:
            return MulliganDecision.accept()
        weak = [i for i, it in enumerate(items) if self._rarity_name(it) == "COMMON"]
        affordable = max(0, (bankroll - MULLIGAN_MIN_BANKROLL) // max(1, self._big_blind))
        n = min(len(weak), remaining, affordable)
        if n <= 0:
            return MulliganDecision.accept()
        self._rerolls_done += n
        return MulliganDecision.reroll(weak[:n])

    def on_match_settled(self, settlement) -> None:
        if False: print(f"[simple_ai] match settled: won={getattr(settlement, 'won', None)} "
              f"net={getattr(settlement, 'net', None)} pot={getattr(settlement, 'pot', None)}",
              flush=True)

    # ------------------------------------------------------------------

    def _pick_counter(self, enemy_units, tick: int) -> str:
        if tick < self._counter_until:
            return self._counter_kind

        sq = sum(1 for u in enemy_units if u.unit_type == "square")
        ci = sum(1 for u in enemy_units if u.unit_type == "circle")
        tr = sum(1 for u in enemy_units if u.unit_type == "triangle")

        if tr > max(sq, ci):
            choice = "squarracks"
        elif sq > max(ci, tr):
            choice = "circhery"
        elif ci > max(sq, tr):
            choice = "triables"
        else:
            choice = "squarracks"

        if choice != self._counter_kind:
            self._counter_kind  = choice
            self._counter_until = tick + COUNTER_LOCK_DUR

        return self._counter_kind

    def _upgrades(self, my_buildings, resources: int, primary: str, secondary: str,
                  is_rich: bool, under_pressure: bool) -> list:
        """Economy-first, comp-balanced upgrade priority. One upgrade per cycle.

          1. RUSH mining_rate to ECON_RUSH_TARGET (fast, small reserve) â€” nothing
             else buys until the economy engine is going.
          2. Then max the army comp's unit upgrades, always advancing the
             LEAST-upgraded slot across the 2 comp buildings so tech stays
             balanced (not everything dumped into one unit's weapon_damage).
          3. Thereafter keep mining ON PACE with the unit tech (buy mining
             whenever its level has fallen to/below the average unit-upgrade
             level) so the economy keeps compounding all game â€” no mining cap.
        """
        actions: list = []
        refinery = next((b for b in my_buildings if b.kind == "hematite"), None)
        comp_buildings = [b for b in my_buildings if b.kind in COMP_BUILDINGS]

        eco_ready = (self._eco_nodes >= ECON_UPGRADE_MIN_NODES
                     and self._unit_count >= ECON_UPGRADE_MIN_UNITS)
        if not eco_ready:
            return actions

        # Spend harder when hoarding: more upgrades per cycle, smaller reserve, so
        # surplus income (e.g. at the unit cap) converts to tech instead of piling
        # up to 100k+ unspent.
        hoarding = resources > SURPLUS_THRESHOLD
        budget = MAX_UPGRADES_PER_CYCLE if hoarding else 1
        reserve = ECON_UPGRADE_RESERVE if hoarding else UPGRADE_RESERVE

        remaining = resources
        est = {}  # (building_id, upgrade) -> estimated level after this cycle's buys

        def cur(b, up):
            return est.get((b.id, up), b.upgrades.get(up, 0))

        def buy(b, up, rsv):
            nonlocal remaining
            cost = UPGRADE_BASE_COSTS[up] * (cur(b, up) + 1)
            if remaining >= cost + rsv and self._emit_upgrade(actions, b, up):
                est[(b.id, up)] = cur(b, up) + 1
                remaining -= cost
                return True
            return False

        for _ in range(budget):
            mining = cur(refinery, "mining_rate") if refinery else 0
            # Phase 1: rush mining to target â€” nothing else until then.
            if refinery is not None and mining < ECON_RUSH_TARGET:
                if not buy(refinery, "mining_rate", ECON_UPGRADE_RESERVE):
                    break
                continue
            # Under pressure: keep econ ticking, skip unit tech.
            if under_pressure:
                if refinery is not None:
                    buy(refinery, "mining_rate", ECON_UPGRADE_RESERVE)
                break
            # Phase 2/3: balanced comp unit tech, econ kept on pace.
            cands = sorted(
                [(cur(b, up), b, up) for b in comp_buildings
                 for up in UNIT_UPGRADES if up in VALID_UPGRADES.get(b.kind, ())],
                key=lambda c: c[0])  # least-upgraded slot first â†’ balance
            avg_unit = sum(c[0] for c in cands) / len(cands) if cands else 0.0
            # Keep mining on pace with unit tech (~50/50 after the rush).
            if refinery is not None and mining <= avg_unit and buy(refinery, "mining_rate", reserve):
                continue
            # Else advance the least-upgraded comp slot.
            if any(buy(b, up, reserve) for _l, b, up in cands):
                continue
            # Nothing unit-side affordable â†’ keep economy growing, else stop.
            if not (refinery is not None and buy(refinery, "mining_rate", reserve)):
                break
        return actions


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    token = os.environ.get("PACHINKO_BOT_TOKEN")
    orch = os.environ.get("PACHINKO_ORCHESTRATOR")
    if not token or not orch:
        sys.exit(
            "set PACHINKO_BOT_TOKEN and PACHINKO_ORCHESTRATOR env vars first"
        )

    bot = SimpleAI()
    bot.rate_limit = True   # mirror the server's 10/s budget with OUR priorities
    run_online(bot, orchestrator_url=orch, bot_token=token)


if __name__ == "__main__":
    main()

