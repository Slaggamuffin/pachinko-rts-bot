"""Plot training curves from a run's train_log.csv.

    venv\\Scripts\\python -m rl.plot runs/v3-bc [out.png]
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    run_dir = sys.argv[1] if len(sys.argv) > 1 else "runs/v3-bc"
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(run_dir, "curves.png")
    with open(os.path.join(run_dir, "train_log.csv")) as f:
        rows = [r for r in csv.DictReader(f) if r["win_rate"] not in ("", "nan")]
    if not rows:
        print("no completed episodes logged yet")
        return
    steps = [int(r["steps"]) for r in rows]

    def col(k):
        return [float(r[k]) for r in rows]

    panels = [("win_rate", "win rate (last 100 eps)"),
              ("ep_return", "mean episode return"),
              ("ep_ticks", "mean episode length (ticks)"),
              ("entropy", "policy entropy"),
              ("approx_kl", "PPO approx KL"),
              ("v_loss", "value loss")]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for ax, (k, title) in zip(axes.flat, panels):
        ax.plot(steps, col(k), lw=1.5, color="#1f77b4")
        ax.set_title(title)
        ax.set_xlabel("env steps")
        ax.grid(alpha=0.25)
    fig.suptitle(run_dir)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
