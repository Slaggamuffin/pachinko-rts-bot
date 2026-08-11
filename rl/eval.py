"""Evaluate a checkpoint vs the built-in AI.

    venv\\Scripts\\python -m rl.eval CKPT [num_games] [start_seed] [mode] [key=val ...]

`mode` (4th arg): omit for greedy/argmax, "sample" for T=1.0, or a float
temperature (e.g. "0.5"). GREEDY COLLAPSES THIS POLICY — for real decisions use
SAMPLED at T=0.5 on the fixed seed set 89000, 64 games (see rl-training-v1).
Trailing key=value args override Config (e.g. base_income=5 num_players=2) — note
bc_*.pt checkpoints save the DEFAULT cfg (base_income=0), so pass the eval env.
"""
import sys

import numpy as np
import torch

from .config import Config
from .env_vec import VecPachinko
from .model import Policy, masked_categorical
from .ppo import to_device


def main():
    ckpt_path = sys.argv[1]
    n_games = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    start_seed = int(sys.argv[3]) if len(sys.argv) > 3 else 10_000
    mode = sys.argv[4] if len(sys.argv) > 4 and "=" not in sys.argv[4] else ""
    deterministic = mode == ""
    temp = float(mode) if mode not in ("", "sample") else 1.0

    cfg = Config()
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    for k, v in ck.get("cfg", {}).items():
        if hasattr(cfg, k) and k not in ("num_envs", "seed", "run_dir"):
            setattr(cfg, k, v)
    for kv in sys.argv[4:]:                        # trailing key=value overrides
        if "=" not in kv:
            continue
        key, val = kv.split("=", 1)
        cur = getattr(cfg, key)
        cast = type(cur) if cur is not None else str
        setattr(cfg, key, cast(val) if cast is not bool
                else val in ("1", "true", "True"))
    cfg.num_envs = min(n_games, 16)
    cfg.seed = start_seed

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    policy = Policy(cfg).to(device)
    policy.load_state_dict(ck["policy"])
    policy.eval()

    G = cfg.target_grid

    def choose(enc):
        if deterministic or temp == 1.0:
            actions, _, _ = policy.act(to_device(enc, device),
                                       deterministic=deterministic)
            return {k: v.cpu().numpy() for k, v in actions.items()}
        with torch.no_grad():
            heads = policy._heads(to_device(enc, device))

            def pick(key):
                lg, mask = heads[key]
                return masked_categorical(lg / temp, mask).sample()
            actions = {"unit_type": pick("type"),
                       "unit_cell": pick("cy") * G + pick("cx"),
                       "unit_ptr": pick("ptr"), "bld_toggle": pick("toggle"),
                       "bld_upgrade": pick("upg")}
        return {k: v.cpu().numpy() for k, v in actions.items()}

    vec = VecPachinko(cfg)
    enc = vec.reset()
    results = []
    while len(results) < n_games:
        actions_np = choose(enc)
        enc, _, _, infos = vec.step(actions_np, enc)
        for e in infos:
            results.append(e)
            print(f"  game {len(results):3d}: {'WIN ' if e['won'] else 'loss'} "
                  f"ticks={e['ticks']} timeout={e['timeout']}", flush=True)

    results = results[:n_games]
    wins = sum(e["won"] for e in results)
    print(f"\n===== {ckpt_path} vs built-in AI =====")
    print(f"  WIN RATE: {wins}/{n_games} = {100*wins/n_games:.1f}%")
    print(f"  avg ticks: {np.mean([e['ticks'] for e in results]):.0f}   "
          f"timeouts: {sum(e['timeout'] for e in results)}")


if __name__ == "__main__":
    main()
