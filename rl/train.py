"""Train the end-to-end agent vs the built-in AI.

    venv\\Scripts\\python -m rl.train [--smoke]
"""
import argparse
import csv
import os
import time
from collections import deque

import numpy as np
import torch

from .config import Config
from .env_vec import VecPachinko
from .model import Policy
from .ppo import RolloutBuffer, ppo_update, to_device, ACTION_KEYS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="tiny run to validate the pipeline end-to-end")
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--resume", default=None, help="checkpoint to resume from")
    ap.add_argument("--total-steps", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override any Config field, e.g. --set starting_units=12")
    args = ap.parse_args()

    cfg = Config()
    if args.total_steps:
        cfg.total_steps = args.total_steps
    if args.lr:
        cfg.lr = args.lr
    for kv in args.set:
        key, val = kv.split("=", 1)
        cur = getattr(cfg, key)          # KeyError-like fail on typos
        cast = type(cur) if cur is not None else str
        setattr(cfg, key, cast(val) if cast is not bool else val in ("1", "true", "True"))
    if args.smoke:
        cfg.num_envs = 4
        cfg.rollout_len = 8
        cfg.total_steps = 4 * 8 * 2
        cfg.run_dir = "runs/smoke"
    if args.run_dir:
        cfg.run_dir = args.run_dir
    os.makedirs(cfg.run_dir, exist_ok=True)

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    vec = VecPachinko(cfg)
    policy = Policy(cfg).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    start_update = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        policy.load_state_dict(ck["policy"])
        if "optimizer" in ck:
            optimizer.load_state_dict(ck["optimizer"])
            # load_state_dict restores param_groups (incl. lr) from the
            # checkpoint — re-apply the configured lr or --lr is ignored
            for g in optimizer.param_groups:
                g["lr"] = cfg.lr
        start_update = ck.get("update", 0)
        print(f"resumed from {args.resume} at update {start_update}")

    anchor = None
    if cfg.anchor_coef > 0 and cfg.anchor_ckpt:
        anchor = Policy(cfg).to(device)
        ack = torch.load(cfg.anchor_ckpt, map_location=device,
                         weights_only=False)
        anchor.load_state_dict(ack["policy"])
        anchor.eval()
        for prm in anchor.parameters():
            prm.requires_grad_(False)
        print(f"anchor: {cfg.anchor_ckpt}  coef {cfg.anchor_coef}")

    n_params = sum(p.numel() for p in policy.parameters())
    print(f"policy params: {n_params/1e6:.2f}M   device: {device}")

    enc = vec.reset()
    steps_per_update = cfg.rollout_len * cfg.num_envs
    n_updates = cfg.total_steps // steps_per_update
    recent_eps = deque(maxlen=100)

    log_path = os.path.join(cfg.run_dir, "train_log.csv")
    log_new = not os.path.exists(log_path)
    log_f = open(log_path, "a", newline="")
    log = csv.writer(log_f)
    if log_new:
        log.writerow(["update", "steps", "win_rate", "ep_return", "ep_ticks",
                      "pi_loss", "v_loss", "entropy", "clip_frac", "approx_kl",
                      "sps"])

    t_start = time.time()
    for update in range(start_update, n_updates):
        buf = RolloutBuffer(cfg.rollout_len, cfg.num_envs)
        t0 = time.time()
        for _ in range(cfg.rollout_len):
            batch = to_device(enc, device)
            actions, logp, value = policy.act(batch)
            actions_np = {k: v.cpu().numpy() for k, v in actions.items()}
            next_enc, reward, done, infos = vec.step(actions_np, enc)
            buf.add(enc, actions_np, logp.cpu().numpy(), value.cpu().numpy(),
                    reward, done.astype(np.float32))
            recent_eps.extend(infos)
            enc = next_enc
        with torch.no_grad():
            _, _, last_value = policy.act(to_device(enc, device))
        buf.compute_gae(last_value.cpu().numpy(), cfg.gamma, cfg.gae_lambda)
        warmup = (update - start_update) < cfg.value_warmup_updates
        stats = ppo_update(policy, optimizer, buf, cfg, device, anchor,
                           value_only=warmup)
        buf.clear()

        steps = (update + 1) * steps_per_update
        sps = steps_per_update / (time.time() - t0)
        if recent_eps:
            wr = float(np.mean([e["won"] for e in recent_eps]))
            ret = float(np.mean([e["return"] for e in recent_eps]))
            ticks = float(np.mean([e["ticks"] for e in recent_eps]))
        else:
            wr = ret = ticks = float("nan")
        if update % cfg.log_every == 0:
            print(f"upd {update:4d}  steps {steps:8d}  win% {100*wr:5.1f}  "
                  f"ret {ret:7.3f}  ticks {ticks:6.0f}  ent {stats['entropy']:.3f}  "
                  f"kl {stats['approx_kl']:.4f}  akl {stats['anchor_kl']:.3f}  "
                  f"{sps:.0f} sps", flush=True)
        log.writerow([update, steps, wr, ret, ticks, stats["pi_loss"],
                      stats["v_loss"], stats["entropy"], stats["clip_frac"],
                      stats["approx_kl"], sps])
        log_f.flush()

        if (update + 1) % cfg.checkpoint_every == 0 or update == n_updates - 1:
            path = os.path.join(cfg.run_dir, f"ckpt_{update+1:06d}.pt")
            torch.save({"policy": policy.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "update": update + 1, "cfg": vars(cfg)}, path)
            print(f"saved {path}", flush=True)

    log_f.close()
    print(f"done: {n_updates} updates in {(time.time()-t_start)/60:.1f} min")


if __name__ == "__main__":
    main()
