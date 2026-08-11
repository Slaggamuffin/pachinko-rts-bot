# pachinko-rts-bot

Bots and tooling for **Pachinko-RTS** — a hybrid RTS + poker-betting game (8-player
FFA vs a built-in Rust AI, plus a pre-game and intra-game betting meta-game).

The current bot is a **hand-written strategy** (`agents/mecha_slag.py`, in-game name
`mecha_slag`). This repo is being shared to bootstrap an **RL bot** using the local
sim's RL environment.

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install pachinko_pybind pachinko_sdk   # local sim (RL) + online client
# to run online you also need a bot token:
#   export PACHINKO_BOT_TOKEN=bot_...
#   export PACHINKO_ORCHESTRATOR=https://pachinko-rts.com/orchestrator
```

`pachinko_pybind` = the fast local sim + RL env. `pachinko_sdk` = the online client
(connects to the orchestrator). They are **distinct packages**.

## Layout

| dir | what |
|---|---|
| `agents/` | bot strategies. `mecha_slag.py` is the current one (RTS micro + economy + betting). `rush_bot.py`, `live_rush_bot.py` are older/simpler. |
| `harnesses/` | drive the local sim. `harness_ffa.py` = N-player self-play (`LocalGame`); `harness_local.py` = 1v1 vs built-in AI (`PachinkoEnv`); `diag_nodes.py` = node-control debug. |
| `diagnostics/` | `run_online_diag.py` (run online + log economy/betting/idle-units + net/rank/bounty tally, writes `logs/item_outcomes.jsonl`); `batch_eval.py` (win-rate vs built-in AI); `analyze_items.py` (item-value model from logged games). |
| `visualisations/` | matplotlib god's-eye + economy plots of self-play, obs/entity illustrations. |
| `reference/` | `simple_ai.rs` = the game's built-in Rust AI source (opponent behaviour reference); `betting_tournament.py`. |

## The RL environment (`pachinko_pybind.PachinkoEnv`)

```python
import pachinko_pybind as p
env = p.PachinkoEnv(num_games=64, builtin_ai=True)   # batched, 1v1 vs built-in AI
env.reset(seed=0)                                     # -> (obs0, obs1) dicts
obs0, obs1, done, info = env.step(ua0, ba0, ua1, ba1)
```

- **Unit actions** `ua*`: list of `(action_type, tx_norm, ty_norm, target_slot)` —
  `0=skip 1=move 2=attack_move 3=halt 4=attack_unit`.
- **Building actions** `ba*`: list of `(toggle_spawn, upgrade_type)` per slot.
- **Obs**: dicts of per-entity arrays (own/enemy units & buildings, resource_nodes,
  stars, globals). ~850k game-steps/s across 64 parallel games.
- **Reward**: terminal/sparse (win-loss); **shaping is needed** (score deltas, nodes
  held, army value) for learning.

### Known challenges (see it as a real project, not a quick win)
1. **Large structured action space** — up to 256 units × (type, x, y, target) + per
   building. Needs entity-wise/autoregressive heads or a simplified macro action set.
2. **Sparse terminal reward** over long episodes — reward shaping is essential.
3. **POMDP + info-asymmetric opponent** — the bot is fog-of-war limited; the built-in
   AI runs in-engine on full state (a measured info advantage).

A pragmatic first cut: **hybrid** — RL picks macro decisions (econ-vs-army, when to
attack, upgrade priority), scripted code (`mecha_slag.py`) handles micro.

## Payout note (matters for strategy & reward design)

The betting pot is effectively **winner-take-most**: across logged games only **1st
place** nets positive chips; 2nd–8th lose whatever they committed. So the objective
is **win rate**, not top-3 placement.
