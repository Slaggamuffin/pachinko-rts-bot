"""Observation encoding: PachinkoEnv 0.8.1 FFA gym obs -> batched tensors + masks.

pachinko_pybind 0.8.1 rewrote the flat gym obs to be FFA-native (probed live in
diagnostics/audit_obs_081.py, all invariants PASS 2026-07-05):
  own_units        : (512, 7)   [x/2500, y/2500, unit_type/3, hp_frac,
                                 col4=has_target, col5=attack_moving, alive@6]
                                 (cols 4/5 decoded 2026-08-11 at 100% agreement
                                 over 118 matched units; they are NOT dead)
  enemy_units      : (8, 512, 7) axis0 = ABSOLUTE player slot 0..7; own slot's
                                 plane is all-zero, opponent k's units live in
                                 plane k. (Fog: an idle/blind seat sees none.)
  own_buildings    : (8, 13)    [x, y, kind/4, hp, toggle, progress, alive@6,
                                 6xupg/5]
  enemy_buildings  : (8, 8, 13) axis0 = absolute player slot, same as enemy_units
  resource_nodes   : (32, 5)    [x/2500, y/2500, richness/2,
                                 control(-1/0/1 observer-relative),
                                 owner_slot (absolute id, -1 unowned)]
  stars            : (16, 5)    [x/2500, y/2500, hp_frac, tier/2, present@4]
                                 *** NOT FOG-FILTERED BY THE ENGINE *** — probed
                                 2026-08-12: at tick 0 all 7 map stars are listed
                                 with exact x/y/hp/tier while get_state's
                                 `visible_stars` is empty, though gym enemy_units
                                 matches the fog exactly (0/0, 1/1, 9/9, 19/19).
                                 That is god's-eye intel SERVING CANNOT SUPPLY:
                                 the SDK's `Star` is FOW-filtered by the server
                                 by design, so the deployed adapter usually sees
                                 0-3 stars where training saw 6-7 — and star hp
                                 DECAY additionally reveals unseen opponents
                                 farming across the map. Call `fog_filter_stars`
                                 on every raw obs before it reaches the policy
                                 (cfg.fog_stars, default ON); see
                                 diagnostics/rl_adapter_audit.py.
  dropped_items    : (32, 5)    (engine-filtered and near-always empty: probed
                                 populated on 1.7% of ticks, max 1 row, matching
                                 visible_items — not a skew worth chasing)
  globals          : (11,)      [res/2000 (can exceed 1), tick/7200,
                                 bankroll/1000, games_rem, won_last, lost_last,
                                 items, col7=0, col8=num_players/8 (decoded),
                                 col9=0, col10=0]   (7-10 mostly 0 for an idle
                                 seat; fed raw, the globals MLP adapts)
  info (terminal)  : rewards / ranks / bankrolls are length == num_players
                     (NOT always 8); terminal FFA reward = info['rewards'][0],
                     placement = info['ranks'][0] (1-based).

FFA-native model design (collapse, not per-opponent axis — a per-opponent
transformer axis would be ~4700 tokens and infeasible):
  * `collapse_obs` folds the (8,512,7) enemy tensor into ONE owner-tagged table
    (256, 8): the last feature is the owner slot / 7. Alive enemies across all
    opponent planes are gathered; if more than 256, the 256 NEAREST to the own
    army centroid are kept (a stable argsort, so the ordering is deterministic
    and identical after float16 storage — the pointer-head labels stay valid).
  * enemy_buildings similarly collapse to (64, 14) (8 players x 8, owner/7).
  * own_units stays 512 FIXED action slots (the policy emits one command per
    own-unit row; env_vec maps row -> engine command).
The pointer head points into the single collapsed enemy table; env_vec and
imitate map a collapsed enemy row back to the RAW ENTITY ID via `enemy_row_ids`
(attack_unit's target is a raw entity id; a row index silently no-ops).

Action encoding for env.step(ua, ba, ua1, ba1):
  ua[i] commands the unit at own_units row i:
      (action_type, tx_norm, ty_norm, target_slot)
      action_type: 0=skip 1=move 2=attack_move 3=halt 4=attack_unit
      tx/ty in [0,1] world-normalized (floats, no snapping).
      target_slot for attack_unit is the RAW ENTITY ID of the target.
  Unit/building obs rows are a STABLE SLOT TABLE (own side): deaths leave gaps
  and slots get REUSED, so compacted get_state() lists do NOT stay in row order
  — map ids to rows by POSITION MATCH, never by list order.
  ba[j] commands the building at own_buildings row j:
      (toggle, upgrade)  toggle: 0=no-op, 1=on, -1=off
      upgrade: 0=none 1=SpawnRate 2=WeaponDamage 3=Armor 4=MoveSpeed 5=MiningRate
"""
import numpy as np

UNIT_DIM = 7
ENEMY_UNIT_DIM = 8          # 7 base + owner_slot/7
BLD_DIM = 13
ENEMY_BLD_DIM = 14          # 13 base + owner_slot/7
NODE_DIM = 5
STAR_DIM = 5
ITEM_DIM = 5
GLOBAL_DIM = 11

WORLD = 2500.0              # world span both coords are normalized by
MAX_PLAYERS = 8
MAX_UNITS = 512             # own action slots (fixed)
MAX_ENEMY = 256             # collapsed enemy-unit table cap (nearest to army)
MAX_BLD = 8                 # own buildings
MAX_ENEMY_BLD = 64          # collapsed enemy-building table (8 players x 8)
MAX_NODES = 32
MAX_STARS = 16
MAX_ITEMS = 32

UNIT_ALIVE_COL = 6
BLD_ALIVE_COL = 6
OWNER_NORM = float(MAX_PLAYERS - 1)   # owner slot k -> k/7

# entity groups in the order they are concatenated into the transformer sequence
GROUPS = (
    ("own_units", MAX_UNITS, UNIT_DIM),
    ("enemy_units", MAX_ENEMY, ENEMY_UNIT_DIM),
    ("own_buildings", MAX_BLD, BLD_DIM),
    ("enemy_buildings", MAX_ENEMY_BLD, ENEMY_BLD_DIM),
    ("resource_nodes", MAX_NODES, NODE_DIM),
    ("stars", MAX_STARS, STAR_DIM),
    ("dropped_items", MAX_ITEMS, ITEM_DIM),
)
SEQ_LEN = sum(n for _, n, _ in GROUPS)   # 512+256+8+64+32+16+32 = 920
# sequence offsets of the slices the action heads need
OWN_UNIT_OFS = 0
ENEMY_UNIT_OFS = MAX_UNITS
OWN_BLD_OFS = MAX_UNITS + MAX_ENEMY

N_PLANES = 6  # mountain, own_units, enemy_units, own_bld, enemy_bld, nodes

# valid gym-upgrade actions (1-based) per building kind (kind col = kind/4):
# squarracks 0, circhery .25, triables .5, hematite .75, arrow_tower 1.
VALID_UPGRADES_BY_KIND = {
    0: (1, 2, 3, 4),   # squarracks
    1: (1, 2, 3),      # circhery
    2: (1, 2, 3, 4),   # triables
    3: (5,),           # hematite (mining_rate; healing_aura not in gym enum)
    4: (),             # arrow_tower
}

OBS_KEYS = ("own_units", "enemy_units", "own_buildings", "enemy_buildings",
            "resource_nodes", "stars", "dropped_items", "globals")


def _collapse_planes(planes, own_units, cap, alive_col):
    """Fold a (P, N, D) per-player entity tensor into one owner-tagged (cap, D+1)
    table: gather alive rows across all player planes (own plane is empty), tag
    each with owner_slot/7 in the last column, and keep the `cap` NEAREST to the
    own-army centroid when there are more than cap. Padding rows stay all-zero.
    A stable argsort makes the row ordering deterministic (survives float16
    storage), so imitation pointer labels indexed here remain valid in bc."""
    P, N, D = planes.shape
    out = np.zeros((cap, D + 1), np.float32)
    rows, owners = [], []
    for k in range(P):
        alive = planes[k][:, alive_col] > 0.5
        if alive.any():
            r = planes[k][alive]
            rows.append(r)
            owners.append(np.full(len(r), k, np.float32))
    if not rows:
        return out
    rows = np.concatenate(rows, 0)
    owners = np.concatenate(owners, 0)
    m = len(rows)
    if m > cap:
        own_alive = own_units[own_units[:, UNIT_ALIVE_COL] > 0.5][:, :2]
        c = own_alive.mean(0) if len(own_alive) else np.array([0.5, 0.5], np.float32)
        d2 = ((rows[:, :2] - c) ** 2).sum(1)
        keep = np.sort(np.argsort(d2, kind="stable")[:cap])
        rows, owners, m = rows[keep], owners[keep], cap
    out[:m, :D] = rows
    out[:m, D] = owners / OWNER_NORM
    return out


def stars_from_visible(visible_stars):
    """FOG-FILTERED star list -> (16, 5) rows in the ENGINE's own encoding.

    `visible_stars` is get_state's fog-filtered list (offline) or the SDK's
    `GameState.stars` (online) — the same set either way, which is the point:
    this is the one star population that exists on BOTH sides of the train/serve
    boundary. The encoding matches agents/rl_online.py exactly, so a filtered
    training obs and the deployed obs are bit-identical given the same stars.
    Row ORDER differs from the engine's, which is harmless: rl/model.py gives a
    token only a GROUP embedding, so the transformer is permutation-invariant
    within a group (same argument as the own_units slot-table permutation)."""
    out = np.zeros((MAX_STARS, STAR_DIM), np.float32)
    for j, s in enumerate(list(visible_stars)[:MAX_STARS]):
        out[j] = (s.x / WORLD, s.y / WORLD,
                  s.hp / max(s.max_hp, 1),
                  min(int(getattr(s, "tier", 0)), 2) / 2.0,
                  1.0)
    return out


def fog_filter_stars(raw, visible_stars):
    """Replace the engine's god's-eye `stars` with the fog-filtered set, in place.

    The gym obs hands out every star on the map regardless of vision (see the
    module docstring), which is privileged information the deployed policy can
    never receive. Every training path (env_vec live, imitate/dagger demo
    writing) routes its raw obs through here so the policy learns on the
    observation it will actually be served. Gated by cfg.fog_stars so an old
    god's-eye checkpoint can still be reproduced with fog_stars=False."""
    raw["stars"] = stars_from_visible(visible_stars)
    return raw


def collapse_obs(raw):
    """Raw 0.8.1 PachinkoEnv obs dict (P0 perspective) -> FFA-collapsed obs dict
    with a single owner-tagged enemy table. Every consumer (env_vec live,
    imitate storage, bc training) works on THIS shape; encode_batch no longer
    collapses (it just embeds), so there is no double-collapse divergence."""
    own_u = np.asarray(raw["own_units"], np.float32)
    return {
        "own_units": own_u,
        "enemy_units": _collapse_planes(
            np.asarray(raw["enemy_units"], np.float32), own_u,
            MAX_ENEMY, UNIT_ALIVE_COL),
        "own_buildings": np.asarray(raw["own_buildings"], np.float32),
        "enemy_buildings": _collapse_planes(
            np.asarray(raw["enemy_buildings"], np.float32), own_u,
            MAX_ENEMY_BLD, BLD_ALIVE_COL),
        "resource_nodes": np.asarray(raw["resource_nodes"], np.float32),
        "stars": np.asarray(raw["stars"], np.float32),
        "dropped_items": np.asarray(raw["dropped_items"], np.float32),
        "globals": np.asarray(raw["globals"], np.float32),
    }


def enemy_row_ids(collapsed_enemy, state_enemy_units, tol2=4.0):
    """Map each COLLAPSED enemy-unit row -> raw entity id by nearest position.
    Returns an int array of length len(collapsed_enemy) (-1 for padding/unmatched).
    attack_unit needs the raw entity id, so the pointer head's row index is
    converted through this table. Positions matched within tol2 (world units^2)."""
    ids = np.full(len(collapsed_enemy), -1, np.int64)
    alive = np.nonzero(collapsed_enemy[:, UNIT_ALIVE_COL] > 0.5)[0]
    if not len(alive):
        return ids
    pos = collapsed_enemy[alive][:, :2] * 2500.0
    for u in state_enemy_units:
        d2 = (pos[:, 0] - u.x) ** 2 + (pos[:, 1] - u.y) ** 2
        j = int(np.argmin(d2))
        if d2[j] < tol2:
            ids[alive[j]] = u.id
    return ids


def terrain_plane(map_info, plane_size):
    """Static mountain-occupancy plane, downsampled from the terrain grid."""
    gw, gh = map_info["grid_width"], map_info["grid_height"]
    t = np.asarray(map_info["terrain"], dtype=np.uint8).reshape(gh, gw)
    mountain = (t == 2).astype(np.float32)
    ys = (np.arange(gh) * plane_size // gh)
    xs = (np.arange(gw) * plane_size // gw)
    plane = np.zeros((plane_size, plane_size), dtype=np.float32)
    cnt = np.zeros((plane_size, plane_size), dtype=np.float32)
    np.add.at(plane, (ys[:, None], xs[None, :]), mountain)
    np.add.at(cnt, (ys[:, None], xs[None, :]), 1.0)
    return plane / np.maximum(cnt, 1.0)


def _counts(rows, mask, S):
    """Per-cell entity counts as a (M, S, S) plane, vectorized over the whole
    batch: ONE np.bincount instead of the old M*5 np.add.at calls (that Python
    loop was the single-core dataloader bottleneck starving the GPU). Output is
    identical (integer counts per cell)."""
    M = mask.shape[0]
    out = np.zeros((M, S, S), np.float32)
    ms, ns = np.nonzero(mask)
    if len(ms):
        xy = rows[ms, ns, :2]
        gx = np.clip((xy[:, 0] * S).astype(np.int64), 0, S - 1)
        gy = np.clip((xy[:, 1] * S).astype(np.int64), 0, S - 1)
        flat = (ms * S + gy) * S + gx
        out.reshape(-1)[:] = np.bincount(flat, minlength=M * S * S)
    return out


def encode_batch(obs_list, terrain_planes, plane_size):
    """obs_list: list of COLLAPSED gym obs dicts (see collapse_obs), one per env.
    terrain_planes: (M, S, S) static mountain planes.
    Returns a dict of stacked float32 arrays + boolean masks."""
    M = len(obs_list)
    out = {}
    for key, n, d in GROUPS:
        out[key] = np.stack([o[key] for o in obs_list]).astype(np.float32)
    out["globals"] = np.stack([o["globals"] for o in obs_list]).astype(np.float32)

    out["own_units_mask"] = out["own_units"][:, :, UNIT_ALIVE_COL] > 0.5
    out["enemy_units_mask"] = out["enemy_units"][:, :, UNIT_ALIVE_COL] > 0.5
    out["own_buildings_mask"] = out["own_buildings"][:, :, BLD_ALIVE_COL] > 0.5
    out["enemy_buildings_mask"] = out["enemy_buildings"][:, :, BLD_ALIVE_COL] > 0.5
    for key in ("resource_nodes", "stars", "dropped_items"):
        out[key + "_mask"] = np.abs(out[key]).sum(axis=2) > 1e-6

    S = plane_size
    planes = np.zeros((M, N_PLANES, S, S), dtype=np.float32)
    planes[:, 0] = terrain_planes
    planes[:, 1] = _counts(out["own_units"], out["own_units_mask"], S)
    planes[:, 2] = _counts(out["enemy_units"], out["enemy_units_mask"], S)
    planes[:, 3] = _counts(out["own_buildings"], out["own_buildings_mask"], S)
    planes[:, 4] = _counts(out["enemy_buildings"], out["enemy_buildings_mask"], S)
    planes[:, 5] = _counts(out["resource_nodes"], out["resource_nodes_mask"], S)
    planes[:, 1:] = np.tanh(planes[:, 1:] / 4.0)   # squash count planes
    out["planes"] = planes

    # per-building upgrade-action masks (6-way head: 0=none always valid)
    upg_mask = np.zeros((M, MAX_BLD, 6), dtype=bool)
    upg_mask[:, :, 0] = True
    kinds = np.rint(out["own_buildings"][:, :, 2] * 4).astype(np.int64)
    for k, valid in VALID_UPGRADES_BY_KIND.items():
        sel = (kinds == k) & out["own_buildings_mask"]
        for u in valid:
            upg_mask[:, :, u][sel] = True
    out["upgrade_mask"] = upg_mask
    return out
