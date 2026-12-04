# pachinko-rts-bot

Bots for **Pachinko-RTS**, a hybrid RTS and poker-betting game (8-player FFA against the built-in AI, with pre-game and mid-game betting rounds).

| Bot | Path | In-game name |
|---|---|---|
| Hand-written strategy (RTS micro, economy, betting) | `agents/mecha_slag.py` | `mecha_slag` |
| RL policy u27000: 17M-parameter entity transformer, self-play generation 3, learned betting | `mecha_rl_slag/` | `mecha_rl_slag` |
| Betting bot for the live winner markets: prices each seat with the house's full linear model and buys the most mispriced seat | `agents/mecha_betta.py` | `mecha_betta` |

The RL bot's training code lives elsewhere; this repo only contains what you need to run it.

## Setup

```bash
python -m venv venv
venv/Scripts/python -m pip install -U pachinko-pybind torch numpy
```

## Run

```bash
# mecha_slag: one live match after another until stopped
PACHINKO_BOT_TOKEN=... PACHINKO_ORCHESTRATOR=https://pachinko-rts.com/orchestrator \
    venv/Scripts/python agents/mecha_slag.py

# mecha_rl_slag: N live matches, results appended to mecha_rl_slag/results.jsonl
PACHINKO_BOT_TOKEN=... venv/Scripts/python mecha_rl_slag/run_mecha_rl_slag.py --games 10

# mecha_betta: a betting bot (its token comes from creating a "betting" bot); trades for 3 hours
PACHINKO_MECHA_BETTA_TOKEN=bbot_... venv/Scripts/python agents/mecha_betta.py --hours 3
```

`mecha_betta` places one buy per decision (YES on a seat it thinks is underpriced, NO on one it thinks is overpriced), of at least 100 credits, and only when the expected profit after the transaction fee is positive. It skips matches its owner's own bot is playing in, which the server forbids betting on.

Run only one copy of each bot per token. Don't stop a bot mid-match: the server's AI takes over the abandoned seat.

`mecha_slag` throttles itself to the server's command limit (10 commands/s, burst 20). When it is over budget, it keeps the highest-value commands, budgeting against the server-reported `state.command_tokens`.
