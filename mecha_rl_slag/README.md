# mecha_rl_slag: run it on your own machine

RL policy **u27000** (self-play generation 3 head, 17M-parameter entity transformer) with its
learned betting. Plays on pachinko-rts.com as `mecha_rl_slag`.

## Windows (PowerShell)

```powershell
# 1. get the code (this folder of the repo)
git clone https://github.com/Slaggamuffin/pachinko-rts-bot.git
cd pachinko-rts-bot\mecha_rl_slag

# 2. Python 3.9+ (skip if `python --version` already works)
winget install Python.Python.3.12

# 3. a virtual env with the dependencies (~250 MB, CPU build of torch)
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt

# 4. your bot's token (website: My Bots): either put it in bot_token.txt next to the script
#    (git-ignored) or set it for this PowerShell session:  $env:PACHINKO_BOT_TOKEN = "<token>"

# 5. play (Ctrl+C to stop; --games N to play N matches and stop)
.venv\Scripts\python run_mecha_rl_slag.py --games 10
```

Each settled match is printed and appended to `results.jsonl`.

## Notes

- **CPU is enough.** A decision takes ~20-50 ms on CPU (p90 < 100 ms with 400 units on the map);
  the bot decides every 6 ticks (250 ms). A CUDA GPU is used automatically if torch has CUDA
  (`pip install torch --index-url https://download.pytorch.org/whl/cu128` for an RTX 40/50).
- **Run one copy only.** Never run two copies with the same token at the same time.
- **Don't stop it mid-match** if you can help it: a restarted bot is queued for a new match rather
  than given its old seat back, and the server AI plays the abandoned seat.
- macOS / Linux: same steps with `python3`, `source .venv/bin/activate`, `cp`/`unzip`.
