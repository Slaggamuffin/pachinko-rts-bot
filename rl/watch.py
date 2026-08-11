"""Watch a checkpoint play one game vs the built-in AI.

Produces:
  <out>.gif        animated god's-eye view (blue = our bot, red = builtin AI;
                   rings = resource nodes coloured by owner; terrain behind)
  <out>_series.png army size / nodes / military-building HP / cumulative
                   shaped reward over the game

    venv\\Scripts\\python -m rl.watch CKPT [seed] [out_base] [sample]

god's-eye = union of both players' own get_state views (ground truth), so you
see exactly how the fight unfolds — including what our fogged bot can't see.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import ListedColormap, BoundaryNorm
import numpy as np
import torch

from .config import Config
from .env_vec import VecPachinko
from .model import Policy, masked_categorical
from .ppo import to_device

TERRAIN_COLORS = ["#cfe0b8", "#e6c98c", "#7c6a5a", "#b9c79a"]
P0, P1 = "#1f77b4", "#d62728"
SNAP_EVERY = 3          # snapshot every 3 policy steps = 24 ticks


def snapshot(env):
    s0, s1 = env.get_state(0), env.get_state(1)
    return {
        "tick": s0["tick"],
        "u0": [(u.x, u.y) for u in s0["my_units"]],
        "u1": [(u.x, u.y) for u in s1["my_units"]],
        "b0": [(b.x, b.y, b.kind, b.hp / b.max_hp) for b in s0["my_buildings"]],
        "b1": [(b.x, b.y, b.kind, b.hp / b.max_hp) for b in s1["my_buildings"]],
        "nodes": [(n.x, n.y, n.richness, n.owner_player_id)
                  for n in s0["resource_nodes"]],
        "res0": s0["resources"], "res1": s1["resources"],
    }


def main():
    ckpt_path = sys.argv[1]
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
    out = sys.argv[3] if len(sys.argv) > 3 else "runs/watch"
    # 4th arg: "sample" (T=1), a float temperature (e.g. "0.5"), or absent
    # for greedy
    mode = sys.argv[4] if len(sys.argv) > 4 else ""
    deterministic = mode == ""
    temp = float(mode) if mode not in ("", "sample") else 1.0

    cfg = Config()
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    for k, v in ck.get("cfg", {}).items():
        if hasattr(cfg, k) and k not in ("num_envs", "seed", "run_dir"):
            setattr(cfg, k, v)
    for kv in sys.argv[5:]:                    # trailing key=value overrides
        if "=" not in kv:
            continue
        key, val = kv.split("=", 1)
        cur = getattr(cfg, key)
        cast = type(cur) if cur is not None else str
        setattr(cfg, key, cast(val) if cast is not bool
                else val in ("1", "true", "True"))
    cfg.num_envs = 1
    cfg.seed = seed

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    policy = Policy(cfg).to(device)
    policy.load_state_dict(ck["policy"])
    policy.eval()

    vec = VecPachinko(cfg)
    enc = vec.reset()
    env = vec.envs[0]
    mi = env.map_info()

    snaps, series = [], {"t": [], "u0": [], "u1": [], "n0": [], "n1": [],
                         "hp0": [], "hp1": [], "ret": []}
    ret = 0.0
    step = 0
    result = "timeout"
    while True:
        if step % SNAP_EVERY == 0:
            snaps.append(snapshot(env))
            s = snaps[-1]
            series["t"].append(s["tick"])
            series["u0"].append(len(s["u0"]))
            series["u1"].append(len(s["u1"]))
            series["n0"].append(sum(1 for n in s["nodes"] if n[3] == 0))
            series["n1"].append(sum(1 for n in s["nodes"] if n[3] == 1))
            series["hp0"].append(sum(h for _, _, k, h in s["b0"] if k <= 2))
            series["hp1"].append(sum(h for _, _, k, h in s["b1"] if k <= 2))
            series["ret"].append(ret)
        if temp != 1.0 and not deterministic:
            heads = policy._heads(to_device(enc, device))
            G = cfg.target_grid

            def pick(key):
                lg, mask = heads[key]
                return masked_categorical(lg / temp, mask).sample()

            with torch.no_grad():
                actions = {"unit_type": pick("type"),
                           "unit_cell": pick("cy") * G + pick("cx"),
                           "unit_ptr": pick("ptr"),
                           "bld_toggle": pick("toggle"),
                           "bld_upgrade": pick("upg")}
        else:
            actions, _, _ = policy.act(to_device(enc, device),
                                       deterministic=deterministic)
        actions_np = {k: v.cpu().numpy() for k, v in actions.items()}
        enc, reward, done, infos = vec.step(actions_np, enc)
        ret += float(reward[0])
        step += 1
        if infos:
            result = "WIN" if infos[0]["won"] else "loss"
            snaps.append(snapshot(env) if not done[0] else snaps[-1])
            break

    print(f"game over: {result}  ticks={series['t'][-1]}  return={ret:.3f}  "
          f"frames={len(snaps)}")

    # ---- animated map ----
    gw, gh = mi["grid_width"], mi["grid_height"]
    W, H = mi["world_width"], mi["world_height"]
    terr = np.array(mi["terrain"], dtype=int).reshape(gh, gw)
    cmap = ListedColormap(TERRAIN_COLORS)
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(terr, cmap=cmap, norm=norm, origin="upper",
              extent=[0, W, H, 0], interpolation="nearest")
    ax.set_xlim(0, W); ax.set_ylim(H, 0)
    ax.set_xticks([]); ax.set_yticks([])
    art = {
        "u0": ax.scatter([], [], marker="o", s=16, c=P0, edgecolors="white",
                         linewidths=0.3, zorder=6, label="RL bot"),
        "u1": ax.scatter([], [], marker="o", s=16, c=P1, edgecolors="white",
                         linewidths=0.3, zorder=6, label="builtin AI"),
        "b0": ax.scatter([], [], marker="s", s=60, c=P0, edgecolors="k",
                         linewidths=0.5, zorder=5),
        "b1": ax.scatter([], [], marker="s", s=60, c=P1, edgecolors="k",
                         linewidths=0.5, zorder=5),
    }
    node_art = [ax.scatter([], [], s=60 + 90 * r, facecolors="none",
                           edgecolors="#888888", linewidths=2.0, zorder=3)
                for _, _, r, _ in snaps[0]["nodes"]]
    title = ax.set_title("")
    ax.legend(loc="upper right", fontsize=8)

    def draw(i):
        s = snaps[i]
        for key in ("u0", "u1"):
            pts = s[key]
            art[key].set_offsets(np.array(pts) if pts else np.empty((0, 2)))
        for key in ("b0", "b1"):
            pts = [(x, y) for x, y, _, _ in s[key]]
            art[key].set_offsets(np.array(pts) if pts else np.empty((0, 2)))
        for j, (x, y, r, owner) in enumerate(s["nodes"]):
            node_art[j].set_offsets([[x, y]])
            node_art[j].set_edgecolor(P0 if owner == 0 else
                                      P1 if owner == 1 else "#888888")
        title.set_text(f"tick {s['tick']}  units {len(s['u0'])} vs {len(s['u1'])}"
                       f"  res {s['res0']}/{s['res1']}")
        return list(art.values()) + node_art + [title]

    anim = FuncAnimation(fig, draw, frames=len(snaps), blit=False)
    gif = out + ".gif"
    anim.save(gif, writer=PillowWriter(fps=15), dpi=80)
    plt.close(fig)
    print(f"wrote {gif}")

    # ---- time series ----
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.2))
    panels = [("army size", "u0", "u1"), ("nodes held", "n0", "n1"),
              ("military bld HP (sum frac)", "hp0", "hp1")]
    for ax_, (name, k0, k1) in zip(axes, panels):
        ax_.plot(series["t"], series[k0], color=P0, lw=1.8, label="RL bot")
        ax_.plot(series["t"], series[k1], color=P1, lw=1.8, label="builtin")
        ax_.set_title(name); ax_.set_xlabel("tick"); ax_.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    axes[3].plot(series["t"], series["ret"], color="#2ca02c", lw=1.8)
    axes[3].set_title("cumulative shaped reward"); axes[3].set_xlabel("tick")
    axes[3].grid(alpha=0.25)
    fig.suptitle(f"{ckpt_path}  seed {seed}  ->  {result}")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    png = out + "_series.png"
    fig.savefig(png, dpi=110)
    print(f"wrote {png}")


if __name__ == "__main__":
    main()
