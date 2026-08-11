"""
run_online_diag.py — run our bot online with per-tick economy diagnostics.

Same as mecha_slag.py's online entrypoint, but the bot is wrapped to log
node control / resources / production each 100 ticks, plus game_start (which
reveals the live player count) and game_over. Lets us see whether the live
behaviour matches the offline harness (esp. node-holding + resource hoarding).

    source .env && venv/bin/python run_online_diag.py
"""
import os
import sys
import json
import logging
from pachinko_sdk import run_online
# Make sibling package folders importable when run from the project root.
import sys as _sys, pathlib as _pathlib
_ROOT = _pathlib.Path(__file__).resolve().parent.parent
for _d in ("agents", "harnesses"):
    _p = str(_ROOT / _d)
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

from mecha_slag import SimpleAI

# One JSON record per game: {items: [...], rank, net, bounty} — feeds a model of
# how good each item kind/rarity is (analyze_items.py).
ITEM_DATA_FILE = _ROOT / "logs" / "item_outcomes.jsonl"


def _item_dict(it):
    def name(x):
        return getattr(x, "name", None) or (str(x).rsplit(".", 1)[-1] if x is not None else None)
    return {"kind": name(getattr(it, "kind", None)),
            "rarity": name(getattr(it, "rarity", None)),
            "unit_type": name(getattr(it, "unit_type", None)),
            "value": getattr(it, "value", None)}


class DiagAI(SimpleAI):
    def __init__(self):
        super().__init__()
        self._games = 0
        self._placements = []   # real per-match rank (1 = won)
        self._net_total = 0
        self._bounty_total = 0
        self._pos_snapshot = {}  # unit_id -> (x,y) from ~100 ticks ago (idle watch)
        self._starting_items = []  # this game's final (post-mulligan) starting hand

    def on_mulligan(self, obs):
        d = super().on_mulligan(obs)
        print(f"[diag] MULLIGAN decision={d.kind} items={len(getattr(obs,'items',None) or [])} "
              f"bankroll={getattr(obs,'bankroll',None)}", flush=True)
        return d

    def on_bet_action(self, obs):
        # my_items is the FINAL (post-mulligan) starting hand — capture it.
        items = getattr(obs, "my_items", None) or []
        if items:
            self._starting_items = [_item_dict(it) for it in items]
        d = super().on_bet_action(obs)
        weak, reason = self._position_strength(getattr(obs, "map_info", None))
        print(f"[diag] BET round={getattr(obs,'round',None)} decision={d.kind} "
              f"pos={'WEAK('+reason+')' if weak else 'ok'} "
              f"to_call={getattr(obs,'to_call',None)} pot={getattr(obs,'pot',None)}", flush=True)
        return d

    def on_match_settled(self, settlement) -> None:
        net = getattr(settlement, "net", None)
        entries = list(getattr(settlement, "entries", None) or [])
        my_id = getattr(settlement, "my_player_id", None)
        mine = next((e for e in entries if getattr(e, "player_id", None) == my_id), None)
        rank = getattr(mine, "rank", None) if mine else None
        bounty = getattr(mine, "bounty", 0) if mine else 0
        if net is None and mine is not None:
            net = getattr(mine, "net", None)
        self._games += 1
        if net is not None:
            self._net_total += net
        self._bounty_total += (bounty or 0)
        if rank:
            self._placements.append(rank)
        top3 = sum(1 for pl in self._placements if pl <= 3)
        n = len(self._placements) or 1
        print(f"[diag] ===== MATCH SETTLED  net={net} rank={rank}/{len(entries)} bounty={bounty}  "
              f"|| CUMULATIVE games={self._games} net_total={self._net_total} "
              f"bounty_total={self._bounty_total} top3={top3}/{len(self._placements)} "
              f"({100*top3/n:.0f}%) ranks={self._placements}", flush=True)

        # Persist (starting hand -> outcome) for the item-value model.
        try:
            rec = {"game": self._games, "rank": rank, "net": net, "bounty": bounty,
                   "players": len(entries), "items": self._starting_items}
            ITEM_DATA_FILE.parent.mkdir(exist_ok=True)
            with open(ITEM_DATA_FILE, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
        except Exception as exc:  # never let logging kill the bot
            print(f"[diag] item-log write failed: {exc}", flush=True)

    def on_game_start(self, data: dict) -> None:
        super().on_game_start(data)
        self._starting_items = []
        print(f"[diag] ===== GAME START  num_players={data.get('num_players')}  "
              f"keys={list(data.keys())}", flush=True)

    def on_tick(self, state):
        actions = super().on_tick(state)
        if state.tick % 100 == 0 and state.my_buildings:
            mb = state.my_buildings
            bx = sum(b.x for b in mb) / len(mb)
            by = sum(b.y for b in mb) / len(mb)
            nodes = list(state.resource_nodes)
            home = min(nodes, key=lambda n: (n.x - bx) ** 2 + (n.y - by) ** 2) if nodes else None
            mine = sum(1 for n in nodes if n.control == "own")
            spawning = sum(1 for b in mb if getattr(b, "spawn_toggle", False))
            hema = next((b for b in mb if b.kind == "hematite"), None)
            mining = hema.upgrades.get("mining_rate", 0) if hema else 0
            nunits = len(state.my_units)
            phase = "ATTACK" if nunits >= 100 else "defend"
            print(f"[diag] t={state.tick:5} res={state.resources:5} units={nunits:3} "
                  f"nodes={mine:2} home={home.control if home else '?':7} "
                  f"spawn={spawning} mine_lv={mining} "
                  f"stars={len(getattr(state, 'stars', []) or []):2} "
                  f"items={getattr(state, 'items_collected', 0)} "
                  f"enemyU={len(state.enemy_units):3} [{phase}]",
                  flush=True)

            # Idle-unit watch: units stationary for the last ~100 ticks. Flag the
            # ones that HAVE a live command — "commanded but not moving" is the
            # engine-bug signature (units ignoring valid orders). Include their
            # order + distance to target so the engine team gets a concrete repro.
            units = list(state.my_units)
            still = [u for u in units
                     if u.id in self._pos_snapshot
                     and (u.x - self._pos_snapshot[u.id][0]) ** 2
                       + (u.y - self._pos_snapshot[u.id][1]) ** 2 < 12 * 12]

            def _cmd(uid):
                for k in ("atk", "move", "attack_unit"):
                    if (uid, k) in self._last_target:
                        return k, self._last_target[(uid, k)]
                return None, None

            stuck = [u for u in still if _cmd(u.id)[0] is not None]
            if stuck:
                sample = []
                for u in stuck[:3]:
                    k, tgt = _cmd(u.id)
                    d = (round(((u.x - tgt[0]) ** 2 + (u.y - tgt[1]) ** 2) ** 0.5)
                         if k in ("atk", "move") else "n/a")
                    sample.append(f"u{u.id}@({u.x:.0f},{u.y:.0f}) cmd={k} dist2tgt={d}")
                print(f"[idle] t={state.tick} units={len(units)} stationary100t={len(still)} "
                      f"COMMANDED-BUT-STUCK={len(stuck)} | {' ; '.join(sample)}", flush=True)
            self._pos_snapshot = {u.id: (u.x, u.y) for u in units}
        return actions

    def on_game_over(self, data: dict) -> None:
        super().on_game_over(data)
        print(f"[diag] ===== GAME OVER  {data}", flush=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    token = os.environ.get("PACHINKO_BOT_TOKEN")
    orch = os.environ.get("PACHINKO_ORCHESTRATOR")
    if not token or not orch:
        sys.exit("set PACHINKO_BOT_TOKEN and PACHINKO_ORCHESTRATOR (source .env)")
    run_online(DiagAI(), orchestrator_url=orch, bot_token=token)


if __name__ == "__main__":
    main()
