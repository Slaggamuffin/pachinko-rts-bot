"""Run mecha_rl_slag (RL policy u27000 + its learned betting) on pachinko-rts.com.

    python run_mecha_rl_slag.py                 # play until Ctrl+C
    python run_mecha_rl_slag.py --games 10      # play 10 matches, then stop

The bot token is read from the PACHINKO_BOT_TOKEN environment variable, or from bot_token.txt
next to this script. Each settled match is printed and appended to results.jsonl.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import torch  # noqa: E402
from pachinko_sdk import run_online  # noqa: E402

from pr.online_bot import RLBot  # noqa: E402

log = logging.getLogger("mecha_rl_slag")


class LoggingBot(RLBot):
    """RLBot that prints each match result and appends it to results.jsonl."""

    def on_match_settled(self, settlement):
        super().on_match_settled(settlement)
        rec = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), rank=settlement.my_rank,
                   net=settlement.net, pot=getattr(settlement, "pot", None))
        log.info("match settled: rank %s, net %+d chips", rec["rank"], rec["net"])
        with open(os.path.join(HERE, "results.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")


def read_token(path: str | None) -> str:
    tok = os.environ.get("PACHINKO_BOT_TOKEN", "").strip()
    if tok:
        return tok
    path = path or os.path.join(HERE, "bot_token.txt")
    try:
        with open(path) as f:
            return f.read().strip()
    except FileNotFoundError:
        sys.exit(f"no bot token: set PACHINKO_BOT_TOKEN or put it in {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=0, help="matches to play (0 = until Ctrl+C)")
    ap.add_argument("--ckpt", default=os.path.join(HERE, "mecha_rl_slag_u27000.pt"))
    ap.add_argument("--device", default="auto", help="auto | cuda | cpu")
    ap.add_argument("--token-file", default=None)
    ap.add_argument("--orchestrator", default="https://pachinko-rts.com/orchestrator")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    dev = a.device if a.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    if dev == "cpu":
        torch.set_num_threads(max(1, min(8, (os.cpu_count() or 4) - 1)))
    token = read_token(a.token_file)
    bot = LoggingBot(a.ckpt, device=dev)
    log.info("mecha_rl_slag ready on %s (betting: %s)", dev, type(bot.bet).__name__)
    if a.games <= 0:
        run_online(bot, orchestrator_url=a.orchestrator, bot_token=token, forever=True)
    else:
        for g in range(1, a.games + 1):
            log.info("match %d of %d: queueing", g, a.games)
            run_online(bot, orchestrator_url=a.orchestrator, bot_token=token, forever=False)


if __name__ == "__main__":
    main()
