"""mecha_betta: a betting bot for the pachinko-rts LMSR winner markets.

The house prices markets with five linear bettors (pachinko_sdk.linear_bettor):
one full model and four handicapped variants (features ablated, estimates
flattened by a temperature, slow 30-90 s trading). On 144 held-out offline
house matches the full model's estimate beats the market price it produces
(log loss 0.43 vs 0.69 at 10-20% of the time cap, better at every stage).

So this bot prices every live seat with the full model and, at the stream's
2 Hz, buys the most mispriced seat (YES if underpriced, NO if overpriced)
whenever the gap exceeds MIN_EDGE: one order sized to move the price halfway
toward the model, at least MIN_SPEND, sent only if its expected profit after
the transaction fee (0.10.1+) is positive. Per-trade and per-match budgets;
positions are held to settlement. Matches with a pybot seat are skipped (the server forbids
trading a match the owner's own bot plays).

    python agents/mecha_betta.py [--hours H]   # token: PACHINKO_MECHA_BETTA_TOKEN
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time

from pachinko_sdk import Bettor, Buy, run_bettor
from pachinko_sdk.linear_bettor import linear_estimate
from pachinko_sdk.lmsr import buy_no_shares, buy_yes_shares, trade_to_legs

log = logging.getLogger("mecha_betta")

MIN_EDGE = 0.06       # |model - price| needed to trade a seat
STEP = 0.5            # move the price this fraction of the way to the model
MIN_T = 0.02          # skip the first 2% of the cap (the model is weakest there)
COOLDOWN_TICKS = 240  # >= 10 game-seconds between trades in one match
MAX_TRADE = 400       # credits per trade
MAX_MATCH = 1500      # credits per match
MAX_FRAC = 0.04       # and per trade at most this fraction of the balance
MIN_SPEND = 100       # no trade smaller than this: the 10-credit fee is then at most 10%
MIN_GAIN_FRAC = 0.03  # expected profit after the fee must beat 3% of the spend


class MechaBetta(Bettor):
    def __init__(self, journal: str | None = None, skip_pybot: bool = True):
        self.spent: dict = {}
        self.last: dict = {}
        self.skip: set = set()
        self.journal = journal
        self.skip_pybot = skip_pybot

    def on_observation(self, obs):
        mk, info, mid = obs.market, obs.match, obs.match_id
        if not mk or not mk.is_open or not info or mid in self.skip or obs.phase != "running":
            return []
        if self.skip_pybot and any(p.kind == "pybot" for p in info.players):
            self.skip.add(mid)
            return []
        cap = info.rules.max_ticks or 86400
        if obs.tick < MIN_T * cap or obs.tick - self.last.get(mid, -10**9) < COOLDOWN_TICKS:
            return []
        pi = linear_estimate(obs)
        if pi is None:
            return []
        live = [k for k in mk.live_outcomes() if 0 < mk.price(k) < 1 and pi[k] > 0]
        if len(live) < 2:
            return []
        s = max(live, key=lambda k: abs(pi[k] - mk.price(k)))
        p0 = mk.price(s)
        if abs(pi[s] - p0) < MIN_EDGE:
            return []
        bal = obs.account.balance if obs.account else 0
        budget = int(min(MAX_TRADE, MAX_FRAC * bal, MAX_MATCH - self.spent.get(mid, 0)))
        if budget < MIN_SPEND:
            return []
        # One order per decision: YES on the seat when the model is above the
        # price, NO when below. Moving one seat with the others scaled
        # proportionally is exactly one LMSR trade, so it pays one fee (a
        # TradeTo over all seats sent a leg per seat, many of 1-2 credits,
        # each paying the >=10-credit fee since 0.10.1).
        side = "yes" if pi[s] > p0 else "no"
        tgt = p0 + STEP * (pi[s] - p0)
        prices = [0.0] * mk.num_outcomes
        for k in mk.live_outcomes():
            prices[k] = tgt if k == s else mk.price(k) * (1 - tgt) / (1 - p0)
        _, cost = trade_to_legs(mk.q, mk.b, prices, dead=mk.dead)
        spend = min(budget, int(cost) + mk.fee(int(cost)))
        if spend < MIN_SPEND:
            return []
        gain = self._gain(mk, s, side, spend, pi[s])
        if gain <= MIN_GAIN_FRAC * spend:
            return []
        self.spent[mid] = self.spent.get(mid, 0) + spend
        self.last[mid] = obs.tick
        rec = {"t": time.time(), "match": mid, "tick": obs.tick, "seat": s, "name": info.players[s].name,
               "side": side, "price": round(p0, 3), "model": round(pi[s], 3), "target": round(tgt, 3),
               "spend": spend, "fee": mk.fee(spend), "exp_gain": round(gain, 1), "balance": bal}
        log.info("TRADE %s", rec)
        self._write({"event": "trade", **rec})
        return [Buy(s, spend, side)]

    @staticmethod
    def _gain(mk, k: int, side: str, spend: int, p_win: float) -> float:
        """Expected profit of a `spend` buy on seat k on the model's estimate:
        the fee comes out of the spend, the rest buys shares paying 1 each."""
        net = spend - mk.fee(spend)
        if net <= 0:
            return float("-inf")
        if side == "yes":
            return p_win * buy_yes_shares(mk.q, mk.b, k, net, mk.dead) - spend
        return (1 - p_win) * buy_no_shares(mk.q, mk.b, k, net, mk.dead) - spend

    def on_fill(self, fill):
        t = fill.trade or {}
        if not fill.ok:
            log.info("rejected: %s", fill.error)
            if "self-trading" in str(fill.error):   # owner seated but not flagged pybot: stop retrying
                self.skip.add(fill.match_id)
        self._write({"event": "fill", "match": fill.match_id, "ok": fill.ok, "balance": t.get("newBalance"),
                     "error": fill.error})

    def on_match_end(self, obs, end):
        if end.match_id in self.spent:
            self._write({"event": "end", "match": end.match_id, "winner": end.winner_slot,
                         "market": end.market_status, "reason": end.end_reason})

    def _write(self, rec: dict) -> None:
        if self.journal:
            with open(self.journal, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")


def _token() -> str:
    tok = os.environ.get("PACHINKO_MECHA_BETTA_TOKEN")
    if not tok and sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
            tok = winreg.QueryValueEx(k, "PACHINKO_MECHA_BETTA_TOKEN")[0]
    return tok.strip()


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=None)
    ap.add_argument("--journal", default="mecha_betta.jsonl")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run_bettor(MechaBetta(journal=a.journal), token=_token(),
               run_for=a.hours * 3600 if a.hours else None, verbose=False)


if __name__ == "__main__":
    main()
