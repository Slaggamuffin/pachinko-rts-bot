"""Behavior cloning: pretrain Policy on mecha_slag demonstrations.

Loads episodes produced by rl.imitate, minimizes cross-entropy between the
policy heads and the teacher's actions (conditional heads only where active:
cx/cy for targeted moves, pointer for attack_unit), plus MSE on the value head
against the recorded discounted returns.

    venv\\Scripts\\python -m rl.bc data/bc [epochs] [out_ckpt]

Produces a checkpoint loadable by `rl.train --resume` (fresh optimizer).
"""
import glob
import os
import sys
import time

import numpy as np
import torch

from .config import Config
from .model import Policy, masked_categorical, A_MOVE, A_ATTACK_MOVE, A_ATTACK_UNIT
from .obs import encode_batch
from .ppo import to_device


def _terrain_plane_from_flat(terrain, gw, gh, S):
    t = np.asarray(terrain, np.uint8).reshape(gh, gw)
    mountain = (t == 2).astype(np.float32)
    ys = np.arange(gh) * S // gh
    xs = np.arange(gw) * S // gw
    plane = np.zeros((S, S), np.float32)
    cnt = np.zeros((S, S), np.float32)
    np.add.at(plane, (ys[:, None], xs[None, :]), mountain)
    np.add.at(cnt, (ys[:, None], xs[None, :]), 1.0)
    return plane / np.maximum(cnt, 1.0)


OBS_KEYS = ("own_units", "enemy_units", "own_buildings", "enemy_buildings",
            "resource_nodes", "stars", "dropped_items", "globals")
TGT_KEYS = ("unit_type", "unit_cell", "unit_ptr", "bld_toggle", "bld_upgrade")


class ShardLoader:
    """Loads episode files in random order, yields shuffled step minibatches."""

    def __init__(self, files, cfg, files_per_shard=60, batch=None):
        self.files, self.cfg = files, cfg
        self.fps = files_per_shard
        self.batch = batch if batch is not None else getattr(cfg, "bc_batch", 192)

    def shards(self):
        order = np.random.permutation(len(self.files))
        for i in range(0, len(order), self.fps):
            eps = []
            for j in order[i:i + self.fps]:
                with np.load(self.files[j]) as z:
                    ep = {k: z[k] for k in z.files}
                eps.append(ep)
            yield self._batches(eps)

    def _batches(self, eps):
        cfg = self.cfg
        S = cfg.plane_size
        # flatten to step-level index
        idx = [(e, t) for e, ep in enumerate(eps) for t in range(len(ep["reward"]))]
        np.random.shuffle(idx)
        terr = [_terrain_plane_from_flat(ep["terrain"], ep["grid_wh"][0],
                                         ep["grid_wh"][1], S) for ep in eps]
        for k in range(0, len(idx) - self.batch + 1, self.batch):
            chunk = idx[k:k + self.batch]
            obs_list = [{key: eps[e][key][t].astype(np.float32) for key in OBS_KEYS}
                        for e, t in chunk]
            tplanes = np.stack([terr[e] for e, t in chunk])
            enc = encode_batch(obs_list, tplanes, S)
            tgt = {key: np.stack([eps[e][key][t] for e, t in chunk]).astype(np.int64)
                   for key in TGT_KEYS}
            tgt["value_target"] = np.asarray(
                [eps[e]["value_target"][t] for e, t in chunk], np.float32)
            yield enc, tgt


def bc_losses(policy, batch, tgt):
    heads = policy._heads(batch)
    G = policy.cfg.target_grid
    umask = batch["own_units_mask"].float()
    bmask = batch["own_buildings_mask"].float()
    at = tgt["unit_type"]
    cell_active = ((at == A_MOVE) | (at == A_ATTACK_MOVE)).float() * umask
    ptr_ok = torch.gather(batch["enemy_units_mask"], 1,
                          tgt["unit_ptr"].clamp(min=0)).float()
    ptr_active = (at == A_ATTACK_UNIT).float() * umask * ptr_ok

    # early-game emphasis: the teacher's decisive node-capture commands live
    # in the opening ~15% of each game but are swamped by late-game steps —
    # the unweighted clone never contests nodes and loses the economy race
    # (teacher holds 6.4 vs enemy 0.9 nodes late; clone 1.8 vs 4.8).
    tfrac = batch["globals"][:, 1]                       # tick / 7200
    time_w = 1.0 + 3.0 * torch.exp(-tfrac / 0.15)

    def ce(key, target, active, rare_weight=1.0):
        d = masked_categorical(*heads[key])
        w = active * time_w.unsqueeze(1)
        if rare_weight != 1.0:
            # upweight non-default classes: skip/no-op dominates ~97% of slots
            # and plain CE collapses the head to the majority class
            w = w * (1.0 + (rare_weight - 1.0) * (target > 0).float())
        return -(d.log_prob(target) * w).sum() / w.sum().clamp(min=1)

    losses = {
        "type": ce("type", at, umask, rare_weight=10.0),
        "cx": ce("cx", tgt["unit_cell"] % G, cell_active),
        "cy": ce("cy", tgt["unit_cell"] // G, cell_active),
        "ptr": ce("ptr", tgt["unit_ptr"].clamp(min=0), ptr_active),
        "toggle": ce("toggle", tgt["bld_toggle"], bmask, rare_weight=10.0),
        "upg": ce("upg", tgt["bld_upgrade"], bmask, rare_weight=10.0),
        "value": 0.5 * (heads["value"] - tgt["value_target"]).pow(2).mean(),
    }
    # accuracy diagnostics for the type head (esp. non-skip recall)
    with torch.no_grad():
        pred = heads["type"][0].argmax(-1)
        nonskip = (at > 0).float() * umask
        acc = ((pred == at).float() * umask).sum() / umask.sum().clamp(min=1)
        rec = ((pred == at).float() * nonskip).sum() / nonskip.sum().clamp(min=1)
    return losses, float(acc), float(rec)


def main():
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data/bc"
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    out = sys.argv[3] if len(sys.argv) > 3 else "runs/bc/bc_policy.pt"
    os.makedirs(os.path.dirname(out), exist_ok=True)

    cfg = Config()
    init_ckpt = None
    for kv in sys.argv[4:]:                    # trailing key=value overrides
        if "=" not in kv:
            continue
        key, val = kv.split("=", 1)
        if key == "init":                      # warm-start from a checkpoint
            init_ckpt = val
            continue
        cur = getattr(cfg, key)
        cast = type(cur) if cur is not None else str
        setattr(cfg, key, cast(val) if cast is not bool
                else val in ("1", "true", "True"))
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    files = sorted(f for d in data_dir.split(",")
                   for f in glob.glob(os.path.join(d, "*.npz")))
    print(f"{len(files)} episodes in {data_dir}")
    loader = ShardLoader(files, cfg)
    policy = Policy(cfg).to(device)
    if init_ckpt:
        ck0 = torch.load(init_ckpt, map_location=device, weights_only=False)
        policy.load_state_dict(ck0["policy"])
        print(f"warm-started from {init_ckpt}", flush=True)
    opt = torch.optim.Adam(policy.parameters(), lr=3e-4)

    use_amp = getattr(cfg, "amp", False) and device.type == "cuda"
    print(f"batch={loader.batch} amp={use_amp}", flush=True)
    step = 0
    t0 = time.time()
    for epoch in range(epochs):
        for shard in loader.shards():
            for enc, tgt in shard:
                batch = to_device(enc, device)
                tgt_t = to_device(tgt, device)
                # bf16 autocast (loss reduction stays fp32 — bf16 doesn't need a
                # GradScaler); no-op when amp is off, so the baseline is identical
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    losses, acc, rec = bc_losses(policy, batch, tgt_t)
                    loss = (losses["type"] + losses["cx"] + losses["cy"]
                            + losses["ptr"] + losses["toggle"] + losses["upg"]
                            + losses["value"])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                opt.step()
                step += 1
                if step % 100 == 0:
                    ls = {k: round(float(v), 3) for k, v in losses.items()}
                    print(f"ep{epoch} step {step:6d} loss {float(loss):.3f} "
                          f"{ls} type_acc {acc:.3f} nonskip_recall {rec:.3f} "
                          f"({time.time()-t0:.0f}s)", flush=True)
        ck = out.replace(".pt", f"_e{epoch+1}.pt")
        torch.save({"policy": policy.state_dict(), "update": 0,
                    "cfg": vars(cfg)}, ck)
        print(f"saved {ck}", flush=True)
    torch.save({"policy": policy.state_dict(), "update": 0, "cfg": vars(cfg)}, out)
    print(f"saved {out} ({step} steps, {(time.time()-t0)/60:.1f} min)")


if __name__ == "__main__":
    main()
