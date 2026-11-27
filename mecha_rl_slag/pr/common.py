"""Shared constants for the pachinko-rl stack.

Observation fields are restricted to what BOTH transports deliver identically:
offline LocalGame/LiveGame.observe() JSON and the online websocket GameState. Since SDK
0.8.3 the server sends own-unit intent and `has_target` means "has an order" on both;
resource-node control is fogged (out-of-vision nodes read as neutral). Own-unit verbs
and pointer targets still come from the controller's own record (pr.controller).
"""

WORLD = 2500.0
TICKS_PER_SEC = 24
DECISION_TICKS = 6          # online state frames arrive ~4/s -> act every 6 ticks
MAX_TICKS_BOT_LOBBY = 21600  # bot-only lobbies are capped at 15 min
MAX_PLAYERS = 8

CAPTURE_RADIUS = 120.0

# ---- entity caps (rows beyond a cap are dropped from the observation) ----
MAX_OWN_UNITS = 512
MAX_ENEMY_UNITS = 256
MAX_OWN_BLD = 8
MAX_ENEMY_BLD = 64          # visible + remembered
MAX_NODES = 32
MAX_STARS = 16
MAX_ITEMS = 16
PATCH_GRID = 8              # 8x8 region tokens, each 312.5 world units wide
N_PATCHES = PATCH_GRID * PATCH_GRID
PLANE = 32                  # spatial planes are PLANE x PLANE

UNIT_TYPES = ("square", "circle", "triangle")
UNIT_TYPE_ID = {n: i for i, n in enumerate(UNIT_TYPES)}
BLD_KINDS = ("squarracks", "circhery", "triables", "hematite", "arrow_tower")
BLD_KIND_ID = {n: i for i, n in enumerate(BLD_KINDS)}
MILITARY_KINDS = (0, 1, 2)
UPGRADES = ("spawn_rate", "weapon_damage", "armor", "move_speed", "mining_rate", "healing_aura")
UPGRADE_ID = {n: i for i, n in enumerate(UPGRADES)}
VALID_UPGRADES = {          # by building kind id
    0: (0, 1, 2, 3),
    1: (0, 1, 2),
    2: (0, 1, 2, 3),
    3: (4, 5),
    4: (),
}
N_UPGRADE_ACTIONS = 1 + MAX_OWN_BLD * len(UPGRADES)   # 0 = none, 1 + b*6 + k

# ---- unit verbs ----
V_KEEP, V_AM, V_MV, V_AT, V_KT = range(5)
VERBS = ("keep", "attack_move", "move", "attack", "kite")
N_VERBS = len(VERBS)
VERB_HAS_TARGET = (False, True, True, True, False)

# ---- pointer target groups (canonical order of the flat target list) ----
TG_HOME, TG_OWN_BLD, TG_ENEMY_BLD, TG_NODE, TG_STAR, TG_ITEM, TG_ENEMY_UNIT, TG_PATCH = range(8)
TARGET_GROUPS = ("home", "own_bld", "enemy_bld", "node", "star", "item", "enemy_unit", "patch")
N_TARGET_GROUPS = len(TARGET_GROUPS)
# attack-target (V_AT) is only meaningful on entities that can be attacked by id
AT_GROUPS = (TG_ENEMY_BLD, TG_STAR, TG_ENEMY_UNIT)

# ---- teacher-mirroring micro constants (mecha_slag) ----
KITE_RANGE = 35.0
KITE_FLEE_DIST = 60.0
CIRCLE_BACKLINE = 80.0
REISSUE_EPS = 25.0          # don't re-issue an order whose target moved less than this

# ---- command budget (server token bucket: 10/s sustained, burst 20) ----
CMD_BURST = 18.0            # keep a little headroom under the server's 20
CMD_REFILL_PER_TICK = 10.0 / TICKS_PER_SEC
