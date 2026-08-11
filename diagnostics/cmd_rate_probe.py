"""Measure how often the champion actually exceeds the online command budget.

Runs the policy in 8p FFA and, per policy window, records the number of GROUPED
commands it *wants* to issue (the same grouping the server bills) vs the 18-token
burst cap. Answers: does the 10-cmd/s throttle bite for THIS policy, or does it
already fit inside its budget? Prints the request distribution + drop rate.

    venv/Scripts/python -m diagnostics.cmd_rate_probe CKPT [num_games] [seed] [temp]
"""
import sys
import numpy as np
import torch

from rl.config import Config
from rl.env_vec import VecPachinko, SKIP_UA, NOOP_BA
from rl.model import Policy, masked_categorical
from rl.ppo import to_device


def main():
    ckpt = sys.argv[1]
    n_games = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 89000
    temp = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5

    cfg = Config()
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    for k, v in ck.get("cfg", {}).items():
        if hasattr(cfg, k) and k not in ("num_envs", "seed", "run_dir"):
            setattr(cfg, k, v)
    cfg.num_envs = min(n_games, 16)
    cfg.seed = seed
    # Force the throttle ON so we exercise the exact billing path, but we read
    # the REQUESTED group count before the drop (below), not the kept count.
    cfg.cmd_bucket_cap = 18.0
    cfg.cmd_refill_per_tick = 10.0 / 24.0

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    policy = Policy(cfg).to(device)
    policy.load_state_dict(ck["policy"])
    policy.eval()
    G = cfg.target_grid

    # count the grouped commands a unit-action list would bill (mirrors _throttle)
    def group_count(ua, ba):
        groups = set()
        for i, c in enumerate(ua):
            at = c[0]
            if at == 0:
                continue
            if at in (1, 2):
                groups.add((at, c[1], c[2]))
            elif at == 4:
                groups.add((4, c[3]))
            else:
                groups.add((3, i))
        n_bld = sum(1 for c in ba if c[0] != 0 or c[1] != 0)
        return len(groups) + n_bld

    vec = VecPachinko(cfg)
    enc = vec.reset()

    requested = []          # grouped-cmd count each window wants (over all envs)
    dropped_windows = 0     # windows where want > current budget
    total_windows = 0
    games = 0

    def choose(enc):
        with torch.no_grad():
            heads = policy._heads(to_device(enc, device))
            def pick(key):
                lg, mask = heads[key]
                return masked_categorical(lg / temp, mask).sample()
            return {"unit_type": pick("type").cpu().numpy(),
                    "unit_cell": (pick("cy") * G + pick("cx")).cpu().numpy(),
                    "unit_ptr": pick("ptr").cpu().numpy(),
                    "bld_toggle": pick("toggle").cpu().numpy(),
                    "bld_upgrade": pick("upg").cpu().numpy()}

    while games < n_games:
        actions = choose(enc)
        # replicate _build_cmds per env to see the REQUESTED (pre-throttle) count
        for m in range(vec.M):
            ua, ba = vec._build_cmds(m, actions,
                                     enc["own_units_mask"][m],
                                     enc["own_buildings_mask"][m])
            want = group_count(ua, ba)
            requested.append(want)
            budget = int(min(cfg.cmd_bucket_cap,
                             vec.tokens[m] + cfg.frame_skip * cfg.cmd_refill_per_tick))
            total_windows += 1
            if want > budget:
                dropped_windows += 1
        enc, _, _, infos = vec.step(actions, enc)
        games += len(infos)

    r = np.array(requested)
    print(f"\n===== command-rate probe: {ckpt} ({games} games, T={temp}) =====")
    print(f"  windows sampled: {total_windows}")
    print(f"  grouped cmds/window  mean={r.mean():.2f}  median={np.median(r):.0f}  "
          f"p90={np.percentile(r,90):.0f}  p99={np.percentile(r,99):.0f}  max={r.max()}")
    print(f"  windows over 18-burst cap: {(r>18).sum()}/{total_windows} = "
          f"{100*(r>18).mean():.1f}%")
    print(f"  windows that actually dropped (vs live token budget): "
          f"{dropped_windows}/{total_windows} = {100*dropped_windows/total_windows:.1f}%")
    print(f"  windows over 10-cmd steady rate: {(r>10).sum()}/{total_windows} = "
          f"{100*(r>10).mean():.1f}%")


if __name__ == "__main__":
    main()
