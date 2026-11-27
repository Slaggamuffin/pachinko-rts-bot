"""Scripted betting for policy seats in a LiveGame, run through the SDK's own seat driver (the
code that drives a bot online), so training and evaluation games see the same betting as online
play: our seats mulligan and bet like the online bot (pr.online_bot -> mecha_slag's script), the
built-in AIs answer with the engine's betting, folds remove armies, and the RTS is played by
whoever is left -- often heads-up, which pure-RTS training never produced.

    sb = SeatBetting(live_game, seats)     # right after creating the LiveGame (messages=True)
    sb.settle()                            # before every step: answer open decisions
    sb.update_standing(seat, state)        # each observation: scores / army for mid-game bets
"""
from __future__ import annotations

import contextlib
import io
import logging

from pachinko_sdk import Bot
from pachinko_sdk._driver import _SeatDriver
from pachinko_sdk.local import _LocalSession

_QUIET = logging.getLogger("pr.live_betting")
_QUIET.setLevel(logging.WARNING)


class BetBot(Bot):
    """Mulligan + betting only; the RTS is played by the policy pipeline."""

    def __init__(self, shove=None):
        from .teacher_bot import SimpleAI
        self.ai = SimpleAI()
        self.shove = shove        # pre-game: raise this fraction of the stack (None: the script)

    def on_game_start(self, data):
        with contextlib.redirect_stdout(io.StringIO()):
            self.ai.on_game_start(data)

    def on_tick(self, state):
        return []

    def on_mulligan(self, obs):
        return self.ai.on_mulligan(obs)

    def on_bet_action(self, obs):
        if self.shove is not None and not self.ai._in_game:
            from pachinko_sdk.betting import BetDecision
            to_call = max(0, int(getattr(obs, "to_call", 0)))
            me = getattr(obs, "me", None)
            bank = int(getattr(me, "bankroll", 0)) if me is not None else 0
            if bank <= to_call:
                return BetDecision.call()
            amt = min(int(bank * self.shove), bank - to_call)
            return BetDecision.raise_(amt) if amt > 0 else BetDecision.call()
        return self.ai.on_bet_action(obs)


class SeatBetting:
    def __init__(self, game, seats, shove=None, bots=None):
        """shove: {seat: fraction} pre-game shove sizes (other seats bet by the script);
        bots: {seat: BetBot} to use instead (e.g. pr.bet_policy.LearnedBetBot)."""
        self.game = game
        shove, bots = shove or {}, bots or {}
        self.bots = {s: bots.get(s) or BetBot(shove.get(s)) for s in seats}
        self.drivers = {}
        for s in seats:
            d = _SeatDriver(self.bots[s], lambda text, s=s: game.send(s, text),
                            lambda pid, s=s: _LocalSession(game, s), logger=_QUIET, verbose=False)
            d.on_system({"Welcome": {"player_id": s, "team_id": s, "protocol_id": 0}})
            self.drivers[s] = d

    def pump(self):
        """Deliver every queued server message to our seats; replies can queue more."""
        moved = True
        while moved:
            moved = False
            for s, d in self.drivers.items():
                for raw in self.game.messages(s):
                    moved = True
                    d.on_text(raw)

    def settle(self):
        """Answer every open decision -- ours by the script, anything left by the SDK default --
        until the RTS is running or the match is over (a step would otherwise auto-call for us)."""
        self.pump()
        for _ in range(64):
            if self.game.is_over() or self.game.phase == "running":
                return
            self.game.auto_decide()
            self.pump()

    def update_standing(self, seat, state):
        """The mid-game bets read our army size, the live leaderboard and (learned betting) the
        rest of pr.bet_policy.standing_from_state."""
        from .bet_policy import standing_from_state
        b = self.bots[seat].ai
        st = standing_from_state(state, alive=[s for s in range(self.game.num_players)
                                               if self.game.in_contention(s)])
        b._standing = st
        b._in_game, b._rts_units = True, st["units"]
        b._my_score, b._best_other_score = st["my_score"], st["best_other"]

    def set_value(self, seat, value):
        """The RTS policy's latest value estimate for `seat` (a learned-betting input)."""
        if seat in self.bots:
            self.bots[seat].ai._rts_value = float(value)
