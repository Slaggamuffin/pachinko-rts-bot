# Pachinko RL — FFA rebuild loop prompt

You are running an autonomous `/loop` to build and train a new end-to-end RL agent for
pachinko-rts on the **0.8.1** engine, whose observation space just changed to be
FFA-native. Your working dir is `pachinko_bots`; the venv is
`venv/Scripts/python.exe` (torch 2.11 cu128, RTX 5080). Betting/mulligan stay
scripted from mecha_slag — RL is RTS-only.

## FIRST, every fresh session: read the memory. It is the project's brain.
Read these memories before doing anything (they hold the hard-won lessons — do not
rediscover them): `pybind-081-ffa-obs` (the new schema), `rl-training-v1` (the full
v1–v19 + BC/DAgger post-mortem and the working recipes), `ffa-roadmap`,
`online-play-guardrails`, `pachinko-rl-project`. Then read `rl/obs.py`,
`rl/model.py`, `rl/env_vec.py`, `rl/imitate.py`, `rl/config.py` to see current state.
Log every run and finding back to the memory store so the ratchet survives sessions.

## Current state (2026-07-05)
- pachinko-pybind upgraded 0.7.6 → **0.8.1**. The flat gym obs is now FFA-native and
  **ALL prior checkpoints (bc_big, v1–v19) are dead** (shape mismatch — cannot load).
  `rl/obs.py`, `model.py`, `env_vec.py`, `imitate.py` are stale (256-unit, merged
  enemy) and must be **rebuilt**. `diagnostics/audit_obs_080.py` CRASHES on 0.8.1.
- 0.8.1 obs (probed): `MAX_UNITS=512`, `MAX_PLAYERS=8`; `own_units` (512,7);
  `enemy_units` **(8,512,7)** indexed by ABSOLUTE player slot; `enemy_buildings`
  (8,8,13); `resource_nodes` (32,5) where col3=control(-1/0/1 observer-relative),
  col4=absolute owner-slot (-1 unowned); `globals` (11) — first 7 as before, cols
  7–10 UNDECODED (decode before use); `stars`/`dropped_items` now in the gym obs.
  `step` is still `(ua0,ba0,ua1,ba1)`. `info` now has `rewards`/`ranks`/`bankrolls`
  as 8-lists (FFA-native terminal reward — read `info['ranks'][0]`).

## Decided plan (confirmed by user — do not relitigate)
1. **Rebuild the stack, FFA-native from day 1, but train 1v1 (`num_players=2`) first.**
   - Architecture: **collapse the (8,512,7) enemy tensor into ONE owner-tagged enemy
     table** (features 7→8, add normalized owner-slot), capped to ~256 nearest alive
     enemies. Keep `own_units` at 512 fixed action slots. Do NOT put a per-opponent
     axis in the transformer (seq len would hit ~4700 tokens → infeasible). The
     pointer head points into the single enemy table. Decode the 4 new globals cols
     or zero them if undecodable. Nodes: use owner-slot col.
   - Rewrite `diagnostics/audit_obs_080.py` as a fresh 0.8.1 obs probe / regression
     suite and run it before any training.
2. **Stage-1 env = `base_income=5` + `win_condition='buildings'`.** NEVER use
   `win_condition='units'` — it is degenerate (even mecha_slag scores 0%) AND has an
   engine reward bug that pays winner rewards to BOTH players (see
   `diagnostics/ENGINE_BUG_REPORT_units_reward.md`). It poisoned runs v4–v8.
3. **Fresh BC from mecha_slag → PPO** (no warm-start from old weights; they're dead).
   Regenerate demos on 0.8.1 in the base_income env, clone at **bc_big capacity
   (`d_model=192, n_layers=4`, ~2.4M params, 6 epochs)**, then PPO.
4. **Milestone-5 gate:** clone reaches ≈50%+ win at `base_income=5`, **T=0.5**,
   on the FIXED seed set **89000 × 64 games, SAMPLED** — reproducing the pre-0.8.1
   `bc_big` result on the new engine. That is "jump-start achieved."
5. Then PPO + DAgger ratchet + income anneal → `num_players=8` FFA-vs-7-builtin
   (rank reward from `info['ranks']`) → `LocalGame` self-play with a league
   (mecha_slag + rush_bot + historical checkpoints as fixed anchors).

## Proven recipes — reuse, don't rediscover
- **PPO-from-BC stable recipe (v12, the ONLY non-decaying one):** lr 5e-5,
  clip_eps 0.1, ppo_epochs 2, kl_stop 0.02, anchor_coef 0.5, value_warmup_updates 40.
  Aggressive lr/clip/epochs wash out the BC prior (9%→1%). The BC-anchor (KL to a
  frozen BC prior) + value-warmup (policy-frozen first ~40 updates) are what hold it.
- **Capacity is the binding constraint:** d192/L4 (~2.4M), 6 BC epochs. The 1.07M
  model underfit (nonskip_recall capped ~0.65 → ~19%; capacity jumped it to ~53%).
- **Execution temperature T=0.5 = +6.5 pts free** — use for eval, deploy, and DAgger
  rollouts.
- **Eval protocol:** SAMPLED only (greedy/argmax collapses this policy). Fixed seed
  set 89000. 64 games for decisions (32 swings ±6–7%). Watch the gif early — sampled
  train win% and shaped ep_return both LIE.
- **DAgger ratchet is the primary improvement engine** (PPO adds only ~+3%): PPO
  plateau → DAgger from current policy at T=0.5 → refit weighted BC on all data →
  re-anchor → repeat (~2h/cycle). Harvest PPO checkpoints EARLY (~200k steps; PPO
  erodes after its early peak).
- **BC losses:** early-game time-weighting + type-head rare_weight (or it collapses
  to all-skip); COMPOSE them, don't overwrite.
- **Curriculum = income anneal:** bi5 → bi3 → bi2 → … → bi0 (full game). Advance a
  stage when the current one clears the target win rate.

## Engine gotchas
- `starting_units>0` REMOVES starting buildings (mutually exclusive with buildings
  mode → game ends tick ~1). 
- `reset()` obs has ZERO units (they spawn after reset) → normalize enemy-army HP by
  a RUNNING MAX floored at 1.0, never the reset snapshot.
- `attack_unit` target = RAW ENTITY ID (row index silently no-ops). Obs rows are a
  stable slot table with gaps AND slot reuse → map id→row by POSITION MATCH, never
  list order.
- Spawning drains ~3 res/tick per toggled building (all-on stalls 200 starting res).
- Nodes always visible. `potential()` must use BOTH players' OWN obs (ground truth),
  never the fogged enemy view. Keep fog ON (`no_fow=False`): teacher 83% in the
  base_income buildings env, and mecha_slag is tuned for fog.

## Ops discipline
- Run ALL long GPU jobs via PowerShell `Start-Process` with `-RedirectStandardOutput`
  + poll files. Bash `&` and the harness background-task system do NOT reliably detach
  here. Exiting the loop session does NOT kill Start-Process children — track PIDs and
  kill stale `rl.train` before relaunch (`Get-CimInstance Win32_Process | ? CommandLine -match rl.train`).
- NEVER run `rl.bc` and `rl.train` on the GPU at once (OOM kills jobs).
- Re-run the obs audit probe after ANY future pyd bump, before training.
- Commands: train `python -m rl.train --set key=val`; eval SAMPLED on seeds 89000;
  `train.py` needs explicit `--set d_model=192 --set n_layers=4` (it ignores ckpt cfg);
  eval/watch/dagger read ckpt cfg automatically.

## Guardrails
- **NO online / live-server sessions without explicit user approval** (online-play-guardrails).
- Don't trust sampled train win% or shaped ep_return; confirm with sampled 64-game
  eval on fixed seeds + a watch gif before any curriculum/ratchet decision.

## Loop cadence
Each iteration: check running job poll files; advance the current milestone (start at
milestone 1 = rebuild `obs.py` + new audit probe + validate against a live 0.8.1 env);
at checkpoints, run the 64-game sampled eval on seeds 89000 and decide
continue/ratchet/anneal/advance; write results and the next-step decision to memory;
pace yourself (don't relaunch training that's still running — poll it). Keep going
until the 1v1 full game is beaten, then proceed up the FFA ladder.
