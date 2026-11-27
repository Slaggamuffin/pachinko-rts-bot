"""Learned betting: features of a betting decision, a discrete action space, a small policy/value
MLP, and LearnedBetBot (a pr.live_betting.BetBot that bets with the network and records each
decision for training).

Betting decisions are few (pre-game + one round every 5 min) and pay off only at the end of the
match, so they are trained apart from the RTS policy: each decision's advantage is the match's
betting return R (placement reward + chip_coef * net chips / 1000) minus the value head's estimate
(pr.rl2: BC warm-up on the scripted betting, then PPO).

Actions (masked to what is legal in the current spot):
  0 fold, 1 call / check, 2 raise 0.5 x pot, 3 raise 1 x pot, 4 raise 0.6 x stack, 5 all-in
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from .live_betting import BetBot

N_BET_ACTIONS = 6
FOLD, CALL, R_HALF, R_POT, R_SHOVE, ALLIN = range(N_BET_ACTIONS)
ACTION_NAMES = ("fold", "call", "half_pot", "pot", "shove60", "all_in")
MAX_SEATS = 8
N_ITEM_KINDS = 15
STATUS_ID = {"Waiting": 0, "Called": 1, "Raised": 2, "Folded": 3, "AllIn": 4}
CHIPS = 1000.0
WORLD = 2500.0
F_BET = 12 + (MAX_SEATS - 1) * 8 + 6 + N_ITEM_KINDS + 2 + 3 + 5   # = 99 (v1)
# v2 appends in-game context: each opponent's live score and alive flag (seat order after us), the
# RTS policy's own value estimate, game time, resource nodes held and buildings left. v1 is a
# prefix of v2, so a v1 net widens to v2 with zero weights on the new inputs (same behaviour).
F_BET2 = F_BET + (MAX_SEATS - 1) * 2 + 4                           # = 117


def _status(p) -> int:
    s = getattr(p.status, "value", p.status)
    return STATUS_ID.get(s, 0)


def raise_amount(a: int, pot: int, bank: int, to_call: int, big_blind: int = 100):
    """Raise size (chips on top of the call) for raise action `a`, capped by what we can cover."""
    if a == R_HALF:
        amt = max(big_blind, int(0.5 * pot))
    elif a == R_POT:
        amt = max(big_blind, int(pot))
    elif a == R_SHOVE:
        amt = int(0.6 * bank)
    else:
        return None
    return min(amt, bank - to_call)


def legal_mask(obs) -> np.ndarray:
    to_call, bank = obs.to_call, obs.me.bankroll
    m = np.ones(N_BET_ACTIONS, bool)
    m[FOLD] = to_call > 0                 # folding into a free check is never right
    if bank <= to_call:                   # calling already puts us all-in
        m[[R_HALF, R_POT, R_SHOVE, ALLIN]] = False
    else:
        for a in (R_HALF, R_POT, R_SHOVE):
            m[a] = (raise_amount(a, obs.pot, bank, to_call) or 0) > 0
    return m


def to_decision(a: int, obs):
    from pachinko_sdk.betting import BetDecision
    if a == FOLD:
        return BetDecision.fold()
    if a == ALLIN:
        return BetDecision.all_in()
    if a == CALL:
        return BetDecision.call()
    amt = raise_amount(a, obs.pot, obs.me.bankroll, obs.to_call)
    return BetDecision.raise_(amt) if amt and amt > 0 else BetDecision.call()


def from_decision(d, obs) -> int:
    """A scripted BetDecision -> the nearest action of this space (BC labels)."""
    kind = getattr(d.kind, "value", d.kind)
    if kind == "fold":
        return FOLD
    if kind == "call":
        return CALL
    if kind == "all_in":
        return ALLIN
    bank, to_call = obs.me.bankroll, obs.to_call
    cands = [(abs((raise_amount(a, obs.pot, bank, to_call) or 0) - d.raise_amount), a)
             for a in (R_HALF, R_POT, R_SHOVE)]
    cands.append((abs((bank - to_call) - d.raise_amount), ALLIN))
    m = legal_mask(obs)
    cands = [c for c in cands if m[c[1]]] or [(0, CALL)]
    return min(cands)[1]


def spawn_features(map_info) -> list:
    """Pre-game economy of our own spawn: distance to the map centre, richness and distance of the
    three nearest resource nodes (public, pre-game map layout)."""
    sp = getattr(map_info, "my_spawn", None) if map_info is not None else None
    if not sp or sp[0] < 0:
        return [0.0, 0.0, 0.0]
    near = map_info.nodes_near(sp[0], sp[1], k=3) if map_info.resource_nodes else []
    cx, cy = map_info.world_width / 2, map_info.world_height / 2
    return [math.hypot(sp[0] - cx, sp[1] - cy) / WORLD,
            sum(n["richness"] for n, _ in near) / 6.0,
            (sum(d for _, d in near) / max(1, len(near))) / WORLD]


def features(obs, standing: dict, spawn: list) -> np.ndarray:
    """One betting decision -> F_BET floats. `standing`: our live score / best other score / army
    (mid-game; zeros pre-game), from the same fields online and offline."""
    me, pid = obs.me, obs.my_player_id
    pot, to_call = obs.pot, obs.to_call
    x = [float(obs.round > 0), min(obs.round, 4) / 4.0, pot / CHIPS, obs.current_bet / CHIPS,
         to_call / CHIPS, me.bankroll / CHIPS, me.committed / CHIPS,
         to_call / (pot + to_call) if pot + to_call > 0 else 0.0]
    st = [_status(p) for p in obs.players]
    n_in = sum(s != 3 for s in st)
    order = list(obs.action_order)
    pos = order.index(pid) if pid in order else 0
    after = [p for p in order[pos + 1:] if p < len(st) and st[p] == 0]
    x += [n_in / MAX_SEATS, sum(s == 2 for s in st) / MAX_SEATS, len(after) / MAX_SEATS,
          pos / MAX_SEATS]
    # opponents, in seat order starting after us: status one-hot, committed, bankroll, acts-after-us
    for k in range(1, MAX_SEATS):
        j = (pid + k) % MAX_SEATS
        if j < len(obs.players):
            p = obs.players[j]
            oh = [0.0] * 5
            oh[_status(p)] = 1.0
            x += oh + [p.committed / CHIPS, p.bankroll / CHIPS, float(j in after)]
        else:
            x += [0.0] * 8
    # this round's history: raises / calls / folds by others, biggest raise, our own raises
    hist = [e for e in obs.history_this_round if e.player != pid]
    act = lambda e: getattr(e.action, "value", e.action)
    x += [sum(act(e) in ("Raise", "Bet") for e in hist) / 4.0,
          sum(act(e) == "Call" for e in hist) / 4.0,
          sum(act(e) == "Fold" for e in hist) / 4.0,
          sum(act(e) == "AllIn" for e in hist) / 2.0,
          max([e.amount for e in hist] or [0]) / CHIPS,
          sum(act(e) in ("Raise", "Bet", "AllIn") for e in obs.history_this_round
              if e.player == pid) / 2.0]
    # our hand (starting items + pickups): count per kind, total rarity, number of items
    kinds = [0.0] * N_ITEM_KINDS
    rar = 0.0
    for it in obs.my_items or []:
        raw = getattr(it, "raw", None) or {}
        k = int(raw.get("kind_id", -1))
        if 0 <= k < N_ITEM_KINDS:
            kinds[k] += 1.0
        rar += float(raw.get("rarity", 0))
    x += kinds + [rar / 5.0, len(obs.my_items or []) / 5.0]
    x += spawn
    my, best = standing.get("my_score", 0), standing.get("best_other", 0)
    x += [my / 400.0, best / 400.0, (my - best) / 400.0, standing.get("units", 0) / 100.0,
          float(standing.get("in_game", False))]
    # ---- v2 ----
    scores, alive = standing.get("scores") or [], standing.get("alive")
    for k in range(1, MAX_SEATS):
        j = (pid + k) % MAX_SEATS
        sc = scores[j] if j < len(scores) else 0
        x += [sc / 400.0, float(alive is not None and j in alive)]
    x += [max(-2.0, min(2.0, standing.get("value", 0.0))), standing.get("tick", 0) / 21600.0,
          standing.get("nodes", 0) / 16.0, standing.get("buildings", 0) / 8.0]
    return np.asarray(x, np.float32)


def standing_from_state(state, alive=None) -> dict:
    """The in-game inputs of a betting decision, from our latest GameState. `alive`: slots still
    in the match (online: state.alive_players; offline the caller passes it, since offline
    observe() leaves that field empty)."""
    seat = state.player_slot
    scores = list(getattr(state, "scores", []) or [])
    return dict(in_game=True, units=len(state.my_units),
                my_score=scores[seat] if 0 <= seat < len(scores) else 0,
                best_other=max([x for i, x in enumerate(scores) if i != seat] or [0]),
                scores=scores,
                alive=set(alive if alive is not None else (getattr(state, "alive_players", None)
                                                           or [])),
                tick=int(state.tick),
                nodes=sum(1 for n in state.resource_nodes if n.control == "own"),
                buildings=len(state.my_buildings))


def bet_net_from_state_dict(sd, f: int = None) -> "BetNet":
    """A BetNet from saved weights, keeping their input width -- or widened to `f` inputs (new
    input columns get zero weights, so the widened net bets exactly like the saved one)."""
    w = sd["body.0.weight"]
    net = BetNet(f or w.shape[1])
    if f and f > w.shape[1]:
        sd = dict(sd)
        sd["body.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], f - w.shape[1], dtype=w.dtype)], 1)
    net.load_state_dict(sd)
    return net


class BetNet(nn.Module):
    def __init__(self, f: int = F_BET, h: int = 128):
        super().__init__()
        self.n_in = f
        self.body = nn.Sequential(nn.Linear(f, h), nn.GELU(), nn.Linear(h, h), nn.GELU())
        self.pi = nn.Linear(h, N_BET_ACTIONS)
        self.v = nn.Linear(h, 1)

    def forward(self, x, mask):
        h = self.body(x)
        return self.pi(h).masked_fill(~mask, -1e9), self.v(h).squeeze(-1)


class LearnedBetBot(BetBot):
    """Bets with a BetNet (mode "sample" / "greedy"), or with the script (mode "script": BC
    warm-up / no net), recording every decision: features, mask, action, log-prob, value, the
    script's own choice as a label, and the net version."""

    def __init__(self, net=None, mode: str = "sample", shove=None, version: int = 0, rng=None):
        super().__init__(shove)
        self.net, self.mode, self.version = net, mode, version
        self.rng = rng or np.random.default_rng()
        self.samples = []
        self._spawn = None

    def on_bet_action(self, obs):
        script = super().on_bet_action(obs)
        if self._spawn is None:
            self._spawn = spawn_features(getattr(obs, "map_info", None))
        b = self.ai
        standing = dict(getattr(b, "_standing", None) or {})
        standing.update(my_score=b._my_score, best_other=b._best_other_score,
                        units=b._rts_units, in_game=b._in_game,
                        value=getattr(b, "_rts_value", 0.0))
        x, m = features(obs, standing, self._spawn), legal_mask(obs)
        x = x[:self.net.n_in] if self.net is not None else x[:F_BET]
        label = from_decision(script, obs)
        a, logp, v = label, 0.0, 0.0
        if self.net is not None:
            with torch.no_grad():
                logits, val = self.net(torch.from_numpy(x)[None], torch.from_numpy(m)[None])
                lp = torch.log_softmax(logits[0], -1).numpy()
            v = float(val[0])
            if self.mode == "sample":
                p = np.exp(lp)
                a = int(self.rng.choice(N_BET_ACTIONS, p=p / p.sum()))
            elif self.mode == "greedy":
                a = int(np.argmax(lp))
            logp = float(lp[a])
        self.samples.append(dict(x=x, m=m, a=a, label=label, logp=logp, v=v,
                                 version=self.version, pre=obs.round == 0))
        return script if self.mode == "script" or self.net is None else to_decision(a, obs)
