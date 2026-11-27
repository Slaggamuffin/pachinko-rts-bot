"""Live-server bot: the trained PachinkoNet driving the RTS through the same SeatView
featurizer and Controller used in training (so execution semantics are identical): one
decision every DECISION_TICKS ticks, online and in run_local alike.

Betting/mulligan are delegated to the teacher's scripted logic for now.

    PACHINKO_BOT_TOKEN=bot_... python -m pr.online_bot --ckpt runs/.../best.pt

Offline smoke test (no server):  python -m pr.online_bot --ckpt ... --local
"""
from __future__ import annotations

import argparse
import logging
import os
import time

from pachinko_sdk import Bot, run_online, run_local

from .common import DECISION_TICKS
from .controller import Controller
from .features import SeatView
from .policy_seat import PolicySeat
from .teacher_bot import SimpleAI

log = logging.getLogger("pr.online_bot")


class RLBot(Bot):
    def __init__(self, ckpt: str, temp: float = 1.0, device: str = "cuda",
                 min_interval: int = DECISION_TICKS, burst: float = 12.0,
                 shove: float = 0.6, learned_bet: str = "auto"):
        # Act every DECISION_TICKS ticks, as in training. Since SDK 0.8.3 the server streams a
        # state frame every tick (24/s); acting on each one made the policy decide 4-6x more
        # often than it was trained to and overran the server's command budget.
        self.min_interval = min_interval
        self.burst = burst
        self.last_tick = -10 ** 9
        self.policy = PolicySeat.load(ckpt, temp=temp, device=device)
        self.betting = SimpleAI()        # scripted mulligan/betting (mecha_slag) ...
        # ... except the pre-game raise: `shove` x stack (house AIs always fold to >= 0.6; bots
        # that call give the heads-up RTS games we train for). None: the script's pot-sized raise.
        from .live_betting import BetBot
        self.bet = BetBot(shove)
        # learned betting: the BetNet saved in the checkpoint ("auto": use it when present)
        if learned_bet != "off":
            import torch
            from .bet_policy import LearnedBetBot, bet_net_from_state_dict
            ck = torch.load(ckpt, map_location="cpu", weights_only=True)
            if "bet" in ck:
                net = bet_net_from_state_dict(ck["bet"]).eval()
                self.bet = LearnedBetBot(net, mode="greedy" if learned_bet == "greedy" else "sample")
            elif learned_bet in ("sample", "greedy"):
                raise SystemExit(f"{ckpt} has no learned betting")
        self.bet.ai = self.betting
        self.view = None
        self.ctrl = None
        self.num_players = 8
        self.cap_ticks = 21600
        self.slow = 0
        self.last_dec = None
        self.last_bld = None

    # ---- lifecycle ----
    def on_game_start(self, data):
        n = data.get("num_players")
        if n is None:
            n = len(data.get("players") or []) or 8
        self.num_players = int(n)
        # time cap: the server sends it as rules.time_limit_ticks (0.9.9+; 21600 = 15 min in
        # bot lobbies). Older payloads had no limit; then fall back to the seconds keys, then
        # to the 60-min cap observed live on 2026-10-08.
        rules = data.get("rules") or {}
        ticks = rules.get("time_limit_ticks") or rules.get("max_ticks")
        lim = data.get("time_limit_secs") or data.get("max_duration_secs")
        self.cap_ticks = int(ticks) if ticks else (int(lim) * 24 if lim else 86400)
        log.info("GameStart keys: %s", sorted(k for k in data.keys() if k != "map_info"))
        self.view = None
        self.ctrl = None
        self.last_tick = -10 ** 9
        self.policy.reset()
        try:
            self.betting.on_game_start(data)
        except Exception:
            log.exception("betting.on_game_start failed")

    def on_tick(self, state):
        if self.view is None:
            if state.map_info is None:
                return []
            self.view = SeatView(state.map_info, state.player_slot, self.num_players,
                                 cap_ticks=self.cap_ticks)
            self.ctrl = Controller(self.view, rate_limit=True, burst=self.burst)
        if state.tick - self.last_tick < self.min_interval:
            return []
        self.last_tick = state.tick
        t0 = time.monotonic()
        # keep the betting's live standing inputs fresh (same fields as offline: SeatBetting)
        from .bet_policy import standing_from_state
        b = self.betting
        st = standing_from_state(state)
        b._standing = st
        b._in_game, b._rts_units = True, st["units"]
        b._my_score, b._best_other_score = st["my_score"], st["best_other"]
        obs = self.view.observe(state)
        verbs, tgts, toggles, upgrade = self.policy.decide(state, obs)
        b._rts_value = self.policy.last_value
        self.ctrl.server_tokens = getattr(state, "command_tokens", None)
        actions, _, dropped = self.ctrl.act(obs, verbs, tgts, toggles, upgrade)
        self.last_dec = dict(changes=int((verbs > 0).sum()), wanted=len(actions) + dropped,
                             sent=len(actions), units=len(state.my_units),
                             has_order=sum(1 for u in state.my_units if u.has_target))
        self.last_bld = dict(toggles=[int(x) for x in toggles], upgrade=int(upgrade),
                             acts=[type(x).__name__ for x in actions])
        dt = time.monotonic() - t0
        if dt > 0.15:
            self.slow += 1
            if self.slow % 20 == 1:
                log.warning("on_tick took %.0f ms", dt * 1000)
        return actions

    def on_mulligan(self, obs):
        return self.betting.on_mulligan(obs)

    def on_bet_action(self, obs):
        return self.bet.on_bet_action(obs)

    def on_match_settled(self, settlement):
        log.info("match settled: rank %s net %s pot %s", getattr(settlement, "my_rank", None),
                 getattr(settlement, "net", None), getattr(settlement, "pot", None))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--local", action="store_true", help="one offline 8p game vs built-in AI")
    ap.add_argument("--orchestrator", default="https://pachinko-rts.com/orchestrator")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    bot = RLBot(a.ckpt, temp=a.temp, device=a.device)
    if a.local:
        res = run_local({0: bot}, num_players=8, seed=int(time.time()) % 100000, betting=True,
                        max_ticks=21600)
        print(res)
        return
    token = os.environ.get("PACHINKO_BOT_TOKEN")
    if not token:
        raise SystemExit("set PACHINKO_BOT_TOKEN")
    run_online(bot, orchestrator_url=a.orchestrator, bot_token=token)


if __name__ == "__main__":
    main()
