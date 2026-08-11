# SDK wishlist from the RL project — features that would remove real, measured friction

**Component:** `pachinko_pybind` gym API (0.7.6) · **Type:** feature requests, prioritized
**Context:** two days of RL training against this API (see companion reports:
`ENGINE_BUG_REPORT_units_reward.md`, `ENGINE_FEATURE_REPORT_multiplayer_rl.md`).
Each item below traces to a concrete workaround or measured cost in `rl/`.

## 1. Entity ids aligned with obs rows (top developer-experience ask)

The float obs tables have no id column, and `get_state()`'s compacted list order
does not follow obs row order after deaths (slots gap and get reused). The only
reliable id→row mapping is per-tick position matching with a distance threshold
(`rl/env_vec.py:_refresh_enemy_ids`) — this cost hours to discover and breaks
when units overlap. Since `attack_unit` requires raw entity ids, every consumer
must reimplement this. Ask: an `ids` int array per obs group, row-aligned
(or accept row indices in commands). This would also carry the `owner_slot`
info requested in the multiplayer report.

## 2. In-engine batched stepping (the throughput ceiling)

Training is sim-bound (~50 policy-steps/s across 32 Python-side envs at
frame_skip=24 — i.e. ~38k engine ticks/s total is the bottleneck, GPU mostly idle).
Two asks, either helps, both compose:
- `step(..., ticks=N)`: advance N ticks per call (commands on the first tick).
  Today that's 24 pybind round-trips per decision, per env.
- A true vectorized env: M independent games stepped engine-side in one call
  (today `num_games=N` is a *sequential* match, so users hold M `PachinkoEnv`
  objects and loop in Python).

## 3. Obs schema documentation

The schemas were reverse-engineered by probing (unit rows
`[x, y, type/2, hp_frac, cd, ?, alive]` — index 5 is still unidentified;
building rows; the `-1/0/1` node-control encoding; globals). A documented
schema, including the semantics of `ba` toggle (1=on / -1=off / 0=noop, NOT
flip) and the fact that upgrades apply even when toggle=0, would have saved
days. Also: the gym upgrade enum is missing `HealingAura`.

## 4. Command-budget option mirroring the online server

The online server enforces a token bucket (10 commands/s sustained, burst 20);
the local env has no limit, so trained policies overshoot it badly (teacher
labels average 10.5 commands per 24-tick window, peaks of 66). Ask: an opt-in
`command_budget` on `PachinkoEnv` implementing the same bucket (excess commands
dropped), so training can match deployment. Cheap engine-side, near-impossible
to retrofit faithfully from Python.

## 5. Betting/mulligan decision points in the gym loop

The module exposes `PyBettingState`, `ai_bet_action`, blind constants — but
inside a `PachinkoEnv` episode the betting appears to run internally (the
`[bet]` stdout), with no hook for the agent to make betting/mulligan decisions
or observe `PyBettingState`. The game is an RTS+poker hybrid; the poker half is
currently untrainable through the gym API. (`LocalGame` has `mulligan_*`
methods, so the plumbing exists.) Even just surfacing the betting state and a
bet-action callback in `PachinkoEnv` would open the whole second half of the
game to learning.

## 6. Quality-of-life

- **Log control**: a `quiet`/`log_level` kwarg — the per-tick `[bet]` stdout
  spam has to be filtered out of every training/eval log pipeline.
- **Score metric in the gym API**: the engine's 0..400 relative-standing score
  (`src/score.rs`) is in `LocalGame.observe()` but not `PachinkoEnv` obs/info;
  it's a natural dense progress signal for shaping/eval.
- **State snapshot/restore**: `save_replay`/recording exist (nice!); a
  snapshot+restore would additionally enable counterfactual rollouts from
  visited states (DAgger-style pipelines re-simulate from scratch today).
- **Argument validation**: `starting_units>0` silently removes starting
  buildings (games in `buildings` win-condition end at tick ~1); an error or
  doc note would prevent a confusing failure mode.
