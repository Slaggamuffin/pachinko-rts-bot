"""End-to-end smoke test of the FFA-native RL stack on pachinko_pybind 0.8.1.

Exercises the whole path with no training: build a vec env, encode a live obs,
run a model forward pass + act + evaluate, and step the env a few times — at the
bc_big capacity (d192/L4) that milestone 3 will use. Asserts the new shapes
(512 own action slots, 256 collapsed enemies, 11 globals) so a shape regression
after any future pyd bump fails loudly here before wasting a training run.

    venv\\Scripts\\python -m diagnostics.smoke_081 [num_players]
"""
import sys
import numpy as np
import torch

from rl.config import Config
from rl.env_vec import VecPachinko
from rl.model import Policy
from rl.ppo import to_device
from rl.obs import MAX_UNITS, MAX_ENEMY, MAX_BLD, GLOBAL_DIM, SEQ_LEN


def main():
    num_players = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    cfg = Config()
    cfg.num_envs = 2
    cfg.num_players = num_players
    cfg.base_income = 5
    cfg.win_condition = "buildings"
    cfg.frame_skip = 8
    cfg.d_model = 192
    cfg.n_layers = 4
    cfg.seed = 89000
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}  num_players={num_players}  SEQ_LEN={SEQ_LEN}")

    vec = VecPachinko(cfg)
    enc = vec.reset()

    print("\n== encoded batch shapes ==")
    for k in ("own_units", "enemy_units", "own_buildings", "enemy_buildings",
              "resource_nodes", "globals", "planes"):
        print(f"  {k:16s} {tuple(enc[k].shape)}")
    assert enc["own_units"].shape == (2, MAX_UNITS, 7), enc["own_units"].shape
    assert enc["enemy_units"].shape == (2, MAX_ENEMY, 8), enc["enemy_units"].shape
    assert enc["enemy_buildings"].shape == (2, 64, 14), enc["enemy_buildings"].shape
    assert enc["globals"].shape == (2, GLOBAL_DIM), enc["globals"].shape
    assert enc["enemy_units_mask"].shape == (2, MAX_ENEMY)
    assert enc["own_units_mask"].shape == (2, MAX_UNITS)

    policy = Policy(cfg).to(device)
    n_params = sum(p.numel() for p in policy.parameters())
    print(f"\nPolicy d={cfg.d_model} L={cfg.n_layers}  params={n_params/1e6:.2f}M")

    b = to_device(enc, device)
    actions, logp, val = policy.act(b)
    print("\n== act() output shapes ==")
    for k, v in actions.items():
        print(f"  {k:12s} {tuple(v.shape)}")
    assert actions["unit_type"].shape == (2, MAX_UNITS)
    assert actions["unit_ptr"].shape == (2, MAX_UNITS)
    assert actions["bld_toggle"].shape == (2, MAX_BLD)
    assert int(actions["unit_ptr"].max()) < MAX_ENEMY
    assert logp.shape == (2,) and val.shape == (2,)

    # evaluate path (used by ppo/bc): joint logp + entropy + value
    lp, ent, v2 = policy.evaluate(b, {k: v for k, v in actions.items()})
    assert lp.shape == (2,) and ent.shape == (2,) and v2.shape == (2,)
    print(f"\nevaluate(): logp={lp.tolist()} ent={ent.tolist()}")

    # step the env a few times through the full collapse/id path
    print("\n== stepping env ==")
    for t in range(6):
        a = {k: v.cpu().numpy() for k, v in actions.items()}
        enc, r, d, infos = vec.step(a, enc)
        b = to_device(enc, device)
        actions, logp, val = policy.act(b)
        alive = int(enc["own_units_mask"].sum())
        en = int(enc["enemy_units_mask"].sum())
        print(f"  step {t}: reward={r.round(3).tolist()} dones={d.tolist()} "
              f"own_alive={alive} enemy_seen={en} infos={len(infos)}")

    print("\nSMOKE PASS: env + collapse + model forward/act/evaluate/step all OK")


if __name__ == "__main__":
    main()
