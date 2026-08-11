"""
viz_selfplay.py — visualise a SimpleAI FFA self-play game (pybind 0.7.1 LocalGame).

Runs N SimpleAI bots in self-play and produces two PNGs:
  selfplay_map_seed<S>.png      god's-eye spatial snapshots over time — every
                                player's units/buildings/nodes coloured by owner
                                on the terrain. Shows who controls what territory.
  selfplay_economy_seed<S>.png  per-player time series: units, nodes held, score.

god's-eye view = union of each player's own observe() (each sees its own units
fully); node ownership is the absolute owner_player_id, so it's true ground truth.

    ./venv/bin/python viz_selfplay.py [num_players] [seed] [ticks]
"""
import sys
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.lines import Line2D
import numpy as np
import pachinko_pybind as p
# Make sibling package folders importable when run from the project root.
import sys as _sys, pathlib as _pathlib
_ROOT = _pathlib.Path(__file__).resolve().parent.parent
for _d in ("agents", "harnesses"):
    _p = str(_ROOT / _d)
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

from mecha_slag import SimpleAI
from harness_ffa import wrap
from harness_local import to_cmds

TERRAIN_COLORS = ["#cfe0b8", "#e6c98c", "#7c6a5a", "#b9c79a"]
TERRAIN_NAMES = ["Ground", "Hill", "Mountain", "Slope"]
PLAYER_COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd",
                 "#ff7f0e", "#17becf", "#8c564b", "#e377c2"]


def capture(g, n):
    """Ground-truth snapshot: every player's own units/buildings + global nodes."""
    players = []
    for i in range(n):
        o = json.loads(g.observe(i))
        players.append({"units": [(u["x"], u["y"]) for u in o["my_units"]],
                        "buildings": [(b["x"], b["y"]) for b in o["my_buildings"]],
                        "defeated": g.is_defeated(i)})
    nodes = json.loads(g.observe(0))["resource_nodes"]
    return {"players": players, "nodes": nodes}


def render_map(mi, snapshots, n, seed, out):
    gw, gh = mi["grid_width"], mi["grid_height"]
    W, H = mi["world_width"], mi["world_height"]
    terr = np.array(mi["terrain"], dtype=int).reshape(gh, gw)
    cmap = ListedColormap(TERRAIN_COLORS)
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)

    ticks = sorted(snapshots)
    cols = len(ticks)
    fig, axes = plt.subplots(1, cols, figsize=(5.2 * cols, 5.6))
    if cols == 1:
        axes = [axes]

    for ax, t in zip(axes, ticks):
        snap = snapshots[t]
        ax.imshow(terr, cmap=cmap, norm=norm, origin="upper",
                  extent=[0, W, H, 0], interpolation="nearest")
        # nodes: ring coloured by absolute owner (grey if neutral)
        for nd in snap["nodes"]:
            owner = nd.get("controlled_by")
            owner = owner if owner is not None else -1
            ec = PLAYER_COLORS[owner] if owner >= 0 else "#888888"
            ax.scatter(nd["x"], nd["y"], s=60 + 90 * nd["richness"], facecolors="none",
                       edgecolors=ec, linewidths=2.0, zorder=3)
        # each player's buildings (squares) + units (dots)
        for i, pl in enumerate(snap["players"]):
            c = PLAYER_COLORS[i]
            if pl["buildings"]:
                bx, by = zip(*pl["buildings"])
                ax.scatter(bx, by, marker="s", s=55, c=c, edgecolors="k",
                           linewidths=0.5, zorder=5)
            if pl["units"]:
                ux, uy = zip(*pl["units"])
                ax.scatter(ux, uy, marker="o", s=14, c=c, edgecolors="white",
                           linewidths=0.3, zorder=6)
        ax.set_xlim(0, W); ax.set_ylim(H, 0)
        ax.set_xticks([]); ax.set_yticks([])
        alive = sum(1 for pl in snap["players"] if not pl["defeated"])
        ax.set_title(f"tick {t}   ({alive}/{n} alive)")

    handles = [Line2D([], [], marker="o", ls="", mfc=PLAYER_COLORS[i], mec="white",
                      label=f"player {i}") for i in range(n)]
    handles.append(Line2D([], [], marker="o", ls="", mfc="none", mec="#888888", label="neutral node"))
    fig.legend(handles=handles, loc="lower center", ncol=min(n + 1, 9), fontsize=8,
               framealpha=0.9)
    fig.suptitle(f"SimpleAI {n}-player FFA self-play — territory over time "
                 f"(seed {seed})", y=0.98)
    fig.tight_layout(rect=[0, 0.06, 1, 0.96])
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


def render_economy(series, n, seed, out):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    metrics = [("units", "army size (units)"),
               ("nodes", "resource nodes held"),
               ("score", "score")]
    for ax, (key, title) in zip(axes, metrics):
        for i in range(n):
            ax.plot(series[i]["t"], series[i][key], color=PLAYER_COLORS[i],
                    lw=1.8, label=f"p{i}")
        ax.set_title(title); ax.set_xlabel("tick"); ax.grid(alpha=0.25)
    axes[0].legend(fontsize=8, ncol=2)
    fig.suptitle(f"SimpleAI {n}-player FFA self-play — economy over time (seed {seed})")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 7
    ticks = int(sys.argv[3]) if len(sys.argv) > 3 else 5000
    snap_ticks = {int(ticks * f) for f in (0.12, 0.4, 0.7, 1.0)}

    g = p.LocalGame(num_players=n, seed=seed)
    mi = g.map_info()
    bots = [SimpleAI() for _ in range(n)]
    for b in bots:
        b.on_game_start({"world_width": mi["world_width"],
                         "world_height": mi["world_height"], "num_players": n})

    series = {i: {"t": [], "units": [], "nodes": [], "score": []} for i in range(n)}
    snapshots = {}

    for t in range(ticks + 1):
        if t % 100 == 0:
            for i in range(n):
                o = json.loads(g.observe(i))
                series[i]["t"].append(t)
                series[i]["units"].append(len(o["my_units"]))
                series[i]["nodes"].append(
                    sum(1 for nd in o["resource_nodes"] if nd.get("controlled_by") == i))
                series[i]["score"].append(o["my_score"])
        if t in snap_ticks:
            snapshots[t] = capture(g, n)
        if t == ticks or g.is_over():
            break
        for i in range(n):
            if g.is_defeated(i):
                continue
            st = wrap(json.loads(g.observe(i)))
            g.submit(i, to_cmds(bots[i].on_tick(st)))
        g.step()

    render_map(mi, snapshots, n, seed, f"selfplay_map_{n}p_seed{seed}.png")
    render_economy(series, n, seed, f"selfplay_economy_{n}p_seed{seed}.png")


if __name__ == "__main__":
    main()
