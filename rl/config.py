"""Hyperparameters and env options for the end-to-end RL agent."""
from dataclasses import dataclass, field


@dataclass
class Config:
    # --- environment ---
    num_envs: int = 32
    num_players: int = 2         # 1v1 vs builtin first; FFA ladder raises this
    frame_skip: int = 8          # sim ticks per policy decision
    max_ticks: int = 7200        # hard episode cap (matches globals tick norm)
    no_fow: bool = False         # fog ON: the real game, and the teacher plays
                                 # 3.5x better under fog (35% vs 10% win rate —
                                 # its threat logic misfires with full vision)
    flat_terrain: bool = False
    # The engine's gym `stars` array is NOT fog-filtered (it fogs enemy_units
    # exactly, but lists every star on the map — probed 2026-08-12), so training
    # on the raw obs feeds the policy god's-eye intel the deployed adapter can
    # never supply: the server FOW-filters stars by design. ON = rebuild `stars`
    # from get_state's visible_stars, matching serving (obs.fog_filter_stars).
    # Set False only to reproduce a checkpoint trained before this fix.
    fog_stars: bool = True
    starting_resources: int | None = None   # engine default (200)
    # curriculum knobs (symmetric — both players get them). Stage 1 gives a
    # starting army + free income so combat/production are learnable before
    # node-capture economics; anneal both to 0 in later stages.
    starting_units: int = 0
    base_income: int = 0
    win_condition: str = "buildings"  # "units" = buildings-less skirmish mode
    seed: int = 0
    # --- command-rate throttle (curriculum; matches the online token bucket in
    # agents/rl_online.py: 10 cmd/s, burst cap 18, at 24 ticks/s). Training is
    # unthrottled by default (cap 0 = OFF); enable to make train match deploy so
    # the agent learns to spend its command budget instead of over-commanding
    # (measured: the clone emits ~13/window, 18% of windows blow the 18 cap).
    # Online values: cmd_bucket_cap=18, cmd_refill_per_tick=10/24≈0.4167.
    cmd_bucket_cap: float = 0.0        # bucket size (burst); 0 disables the throttle
    cmd_refill_per_tick: float = 0.0   # tokens/tick refill (10/24 for the server rate)
    teacher_rate_limit: bool = False   # imitate/dagger: throttle mecha_slag demos too

    # --- reward shaping (potential-based; terminal money/rank is +-1) ---
    # phi mirrors the engine's display `score`: relative SHARES, not absolute
    # diffs (see rl.env_vec.potential). Weights sum to 1 so phi stays in [-1,1].
    gamma: float = 0.997
    # Tilted toward the first learning objectives: muster an army, hold nodes.
    shape_army: float = 0.40     # army HP share (score's unit component)
    shape_buildings: float = 0.25  # military-building HP share (win condition)
    shape_nodes: float = 0.35    # resource-node control share
    # Anti-passivity terms (v4-skirmish collapsed to all-skip: timeouts were
    # free, and the symmetric army share makes engaging risky but idling safe):
    timeout_loss: float = 0.0    # terminal reward at the max_ticks cap; set to
                                 # -1.0 to treat a timeout as a loss
    shape_damage: float = 0.0    # NON-potential bonus: fraction of the enemy's
                                 # starting army HP destroyed, paid as dealt.
                                 # Deliberately asymmetric (own losses not
                                 # charged here) to reward hunting; curriculum
                                 # crutch, anneal to 0 in later stages.
    shape_approach: float = 0.0  # potential term: 1 - mean own-unit distance
                                 # to nearest living enemy (ground truth).
                                 # v6 showed the agent wins trades but never
                                 # marches at survivors — this pays for
                                 # closing distance; anneal to 0 later.

    # --- model ---
    d_model: int = 128
    n_layers: int = 3
    n_heads: int = 8
    d_core: int = 256
    plane_size: int = 32         # spatial planes are (n_planes, 32, 32)
    target_grid: int = 64        # move/attack-move targets = 64x64 cells (39px)
                                 # via factored cx/cy heads — fine enough for
                                 # mecha_slag's 35-60px kiting micro

    # --- BC anchor (kickstarting) ---
    # Aux loss KL(pi || pi_BC) on rollout states: keeps PPO from washing out
    # the imitation prior before terminal wins provide gradient (v9 decayed
    # 9% -> 1% win rate in 150k steps without it).
    anchor_coef: float = 0.0
    anchor_ckpt: str = ""
    # Updates at the start of a run where ONLY the value head trains (policy
    # frozen): the BC value head is fit to TEACHER returns, so fresh-run
    # advantages are uniformly negative and PPO pushes away from every prior
    # action (v9/v10 win-rate decay). Let V learn the prior's true value first.
    value_warmup_updates: int = 0

    # --- PPO ---
    rollout_len: int = 64        # policy steps per env per update
    lr: float = 3e-4
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ppo_epochs: int = 3
    minibatches: int = 8
    value_coef: float = 0.5
    entropy_coef: float = 0.003  # 0.01 washed the BC prior back to random
    max_grad_norm: float = 0.5
    kl_stop: float = 0.04        # stop the update's epochs early past this KL
    total_steps: int = 5_000_000   # total env transitions (policy steps * envs)

    # --- throughput (opt-in; defaults reproduce the fp32/batch-192 baseline) ---
    amp: bool = False            # bf16 autocast for the forward/loss (RTX 5080
                                 # Blackwell); loss reduction stays fp32. ~1.5-2x
                                 # + halves activation mem. bc/ppo are launch-
                                 # bound at batch 192 on the 2.47M model.
    bc_batch: int = 192          # BC minibatch (bigger amortizes kernel-launch
                                 # overhead — the main GPU lever; needs amp for
                                 # memory headroom, recheck lr if raised a lot).

    # --- bookkeeping ---
    run_dir: str = "runs/dev"
    checkpoint_every: int = 50     # updates
    log_every: int = 1             # updates
    device: str = "cuda"
