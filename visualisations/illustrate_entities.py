"""
Illustrate the pachinko-pybind entity layers overlaid on the static terrain map.

Companion to illustrate_obs.py / obs_map_seed7.png. That image showed only the
map_info() terrain + the tick-0 snapshot (8 buildings, 8 resource nodes, no units
have spawned yet). This script *drives a short game* so units exist, then renders
get_state(0) — the per-tick, fog-of-war-filtered snapshot — on top of the terrain:

    static layer   : map_info()["terrain"]            (call once, never changes)
    dynamic layers : get_state(0)[...]                (per tick, FOW-filtered for P0)
        my_units / my_buildings      — always visible (mine)
        enemy_units / enemy_buildings — only within my units' vision (the FOW story)
        resource_nodes (control/richness), visible_stars, visible_items

Run:  ./venv/bin/python illustrate_entities.py [seed] [ticks]
Out:  entities_overlay_seed<seed>.png
"""
import sys
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np
import pachinko_pybind as p

# Terrain palette tuned to match obs_map_seed7.png
TERRAIN_COLORS = ["#cfe0b8", "#e6c98c", "#7c6a5a", "#b9c79a"]  # Ground Hill Mountain Slope
TERRAIN_NAMES = ["Ground", "Hill", "Mountain", "Slope"]
# Distinct colours per unit_type for the overlay
UNIT_TYPE_COLORS = ["#1f6feb", "#8957e5", "#2ea043", "#d29922", "#bf4b8a", "#0a6e6e"]


def drive(env, ticks):
    """A minimal scripted player: bootstrap one building, capture the home nodes
    for income, expand production, then push the surplus army toward the enemy.
    Just enough to populate the board with the dynamic entity layers."""
    st = env.get_state(0)
    home = st["my_buildings"][0]
    enemy_xy = (st["world_width"] - home.x, st["world_height"] - home.y)  # mirror ≈ enemy base
    military = [b for b in st["my_buildings"] if b.kind in (0, 1, 2)]
    nodes = sorted(st["resource_nodes"],
                   key=lambda n: (n.x - home.x) ** 2 + (n.y - home.y) ** 2)
    eco_nodes = nodes[:4]

    # Phase 0: only the first building produces — the 200 starting resources can't
    # feed more than one without starving before the first unit appears.
    toggled = {military[0].id}
    env.step_direct([{"type": "toggle_spawn", "building_id": military[0].id, "on": True}], None)

    assigned = {}  # unit id -> eco node index it garrisons
    for t in range(ticks):
        if t % 20 == 0:
            s = env.get_state(0)
            cmds = []

            # Expand production as income comes online (one extra building per
            # comfortable resource surplus), so we don't starve the economy.
            want_on = 1 + (s["resources"] > 120) + (s["resources"] > 220)
            for b in military[:want_on]:
                if b.id not in toggled:
                    cmds.append({"type": "toggle_spawn", "building_id": b.id, "on": True})
                    toggled.add(b.id)

            ids = [u.id for u in s["my_units"]]
            # garrison up to 8 units across the home nodes for income
            for u in s["my_units"]:
                if len(assigned) >= 8:
                    break
                if u.id not in assigned:
                    idx = len(assigned) % len(eco_nodes)
                    assigned[u.id] = idx
                    n = eco_nodes[idx]
                    cmds.append({"type": "attack_move", "unit_ids": [u.id], "x": n.x, "y": n.y})
            # the rest form the army and push toward the enemy (reveals FOW)
            army = [uid for uid in ids if uid not in assigned]
            if army:
                cmds.append({"type": "attack_move", "unit_ids": army,
                             "x": enemy_xy[0], "y": enemy_xy[1]})
            if cmds:
                env.step_direct(cmds, None)
                continue
        env.step_direct([], None)


def _unpack_bits(packed, n):
    """Unpack a little-endian bit-packed byte list (get_state's fow_grid /
    explored_grid) into a flat list of n 0/1 ints."""
    out = [0] * n
    for i in range(n):
        if packed[i >> 3] & (1 << (i & 7)):
            out[i] = 1
    return out


def render(mi, st, seed, out, visible=None, explored=None):
    gw, gh = mi["grid_width"], mi["grid_height"]
    W, H = mi["world_width"], mi["world_height"]
    terr = np.array(mi["terrain"], dtype=int).reshape(gh, gw)

    cmap = ListedColormap(TERRAIN_COLORS)
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)

    fig, ax = plt.subplots(figsize=(11, 11))
    ax.imshow(terr, cmap=cmap, norm=norm, origin="upper",
              extent=[0, W, H, 0], interpolation="nearest")

    # Fog-of-war overlay (0.5.0): env.fow() gives the live 125x125 visibility
    # grid; explored_grid is everything ever seen. Paint three tiers so the
    # POMDP boundary is literal instead of inferred:
    #   visible now      -> no veil
    #   explored, stale  -> light veil (we remember terrain, not live entities)
    #   never seen       -> heavy veil
    if visible is not None and explored is not None:
        vis = np.array(visible, dtype=float).reshape(gh, gw)
        exp = np.array(explored, dtype=float).reshape(gh, gw)
        veil = np.full((gh, gw), 0.62)          # never seen
        veil[exp > 0] = 0.30                     # explored but currently fogged
        veil[vis > 0] = 0.0                      # visible right now
        fog = np.zeros((gh, gw, 4))              # black RGBA, alpha = veil
        fog[..., 3] = veil
        ax.imshow(fog, origin="upper", extent=[0, W, H, 0],
                  interpolation="nearest", zorder=2)

    def xs(items): return [it.x for it in items]
    def ys(items): return [it.y for it in items]

    # resource nodes — ring colour by absolute owner (0.5.0 owner_player_id:
    # -1 neutral / 0 me / 1 enemy), ring *size* scaled by richness, and a
    # dashed amber halo on nodes currently being contested.
    owner_color = {-1: "#1f6feb", 0: "#2ea043", 1: "#d1242f"}
    for n in st["resource_nodes"]:
        size = 70 + 120 * n.richness  # ring area grows with richness
        ax.scatter(n.x, n.y, s=size, facecolors="none",
                   edgecolors=owner_color.get(n.owner_player_id, "#1f6feb"),
                   linewidths=2.2, zorder=3)
        if n.contested:
            ax.scatter(n.x, n.y, s=size + 140, facecolors="none",
                       edgecolors="#ff8c00", linewidths=1.6,
                       linestyle=(0, (2, 2)), zorder=3)
        ax.annotate(f"{n.richness:.2f}", (n.x, n.y), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=7, color="#0b3d91",
                    zorder=7,
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.6))

    # neutral stars + dropped items
    if st["visible_stars"]:
        ax.scatter(xs(st["visible_stars"]), ys(st["visible_stars"]), marker="*",
                   s=160, c="#f5c518", edgecolors="#7a5b00", zorder=4)
    if st["visible_items"]:
        ax.scatter(xs(st["visible_items"]), ys(st["visible_items"]), marker="P",
                   s=70, c="#d633ff", edgecolors="k", zorder=4)

    # buildings
    ax.scatter(xs(st["my_buildings"]), ys(st["my_buildings"]), marker="s",
               s=90, c="#1a7f37", edgecolors="k", linewidths=0.6, zorder=5)
    if st["enemy_buildings"]:
        ax.scatter(xs(st["enemy_buildings"]), ys(st["enemy_buildings"]), marker="s",
                   s=90, c="#d1242f", edgecolors="k", linewidths=0.6, zorder=5)

    # my units — coloured by unit_type, with a 0.5.0 facing tick (heading) and
    # a faint move-line to dest_x/dest_y when the unit has somewhere to be.
    FACE = 34.0  # world-units length of the heading tick
    for u in st["my_units"]:
        c = UNIT_TYPE_COLORS[u.unit_type % len(UNIT_TYPE_COLORS)]
        # move-order line: where this unit is heading (dest is sentinel-free
        # only when it actually has an order)
        if u.has_target and (u.dest_x, u.dest_y) != (u.x, u.y):
            ax.plot([u.x, u.dest_x], [u.y, u.dest_y], c=c, lw=0.5,
                    alpha=0.25, zorder=5)
        ax.plot([u.x, u.x + FACE * math.cos(u.facing)],
                [u.y, u.y + FACE * math.sin(u.facing)],
                c="white", lw=1.4, alpha=0.9, zorder=6, solid_capstyle="round")
        ax.scatter(u.x, u.y, marker="o", s=30, c=c,
                   edgecolors="white", linewidths=0.5, zorder=7)
    # enemy units — red x (only those inside my vision: the FOW layer)
    if st["enemy_units"]:
        ax.scatter(xs(st["enemy_units"]), ys(st["enemy_units"]), marker="X",
                   s=42, c="#d1242f", edgecolors="k", linewidths=0.4, zorder=7)

    ax.set_xlim(0, W); ax.set_ylim(H, 0)
    ax.set_xlabel("world x"); ax.set_ylabel("world y")
    ax.set_title(f"Pachinko entity layers — get_state(0) over terrain  "
                 f"(seed={seed}, tick={st['tick']})")

    terrain_legend = [Patch(facecolor=TERRAIN_COLORS[i], edgecolor="k",
                            label=TERRAIN_NAMES[i]) for i in range(4)]
    leg1 = ax.legend(handles=terrain_legend, title="terrain", loc="upper left",
                     framealpha=0.9)
    ax.add_artist(leg1)

    entity_legend = [
        Line2D([], [], marker="s", ls="", mfc="#1a7f37", mec="k", label="my building"),
        Line2D([], [], marker="s", ls="", mfc="#d1242f", mec="k", label="enemy building"),
        Line2D([], [], marker="o", ls="", mfc="#1f6feb", mec="white", label="my unit (tick = facing)"),
        Line2D([], [], marker="X", ls="", mfc="#d1242f", mec="k", label="enemy unit (in vision)"),
        Line2D([], [], marker="o", ls="", mfc="none", mec="#2ea043", label="node (mine)"),
        Line2D([], [], marker="o", ls="", mfc="none", mec="#d1242f", label="node (enemy)"),
        Line2D([], [], marker="o", ls="", mfc="none", mec="#1f6feb",
               label="node (neutral) — ring size & label = richness"),
        Line2D([], [], marker="o", ls="", mfc="none", mec="#ff8c00", label="contested node"),
        Line2D([], [], marker="*", ls="", mfc="#f5c518", mec="#7a5b00", label="star"),
        Line2D([], [], marker="P", ls="", mfc="#d633ff", mec="k", label="dropped item"),
        Line2D([], [], marker="s", ls="", mfc="black", mec="k", alpha=0.30, label="explored (stale)"),
        Line2D([], [], marker="s", ls="", mfc="black", mec="k", alpha=0.62, label="unseen (fog)"),
    ]
    ax.legend(handles=entity_legend, loc="lower right", framealpha=0.9, fontsize=8)

    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    ticks = int(sys.argv[2]) if len(sys.argv) > 2 else 700

    env = p.PachinkoEnv(num_games=1, builtin_ai=True)
    env.reset(seed=seed, return_obs=False)
    mi = env.map_info()
    drive(env, ticks)
    st = env.get_state(0)

    # Fog layers: env.fow() is the unpacked 125x125 visible grid; explored_grid
    # in get_state is bit-packed (ceil(gw*gh/8) bytes) — unpack to a flat 0/1.
    cells = mi["grid_width"] * mi["grid_height"]
    visible = env.fow(0)
    explored = _unpack_bits(st["explored_grid"], cells)

    print(f"seed={seed} tick={st['tick']} resources={st['resources']}")
    for k in ["my_units", "my_buildings", "enemy_units", "enemy_buildings",
              "visible_stars", "resource_nodes", "visible_items"]:
        print(f"  {k:18} {len(st[k])}")
    controlled = sum(1 for n in st["resource_nodes"] if n.owner_player_id == 0)
    contested = sum(1 for n in st["resource_nodes"] if n.contested)
    print(f"  nodes I control    {controlled}   contested {contested}")
    print(f"  visible cells {sum(visible)} / explored {sum(explored)} / {cells}")

    render(mi, st, seed, f"entities_overlay_seed{seed}.png", visible, explored)


if __name__ == "__main__":
    main()
