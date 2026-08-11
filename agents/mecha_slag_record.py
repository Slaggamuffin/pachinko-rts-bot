"""
mecha_slag_record.py -- recording wrapper around mecha_slag for live-server play.

Delegates EVERY decision to SimpleAI (mecha_slag), so the bot's winning behaviour
and chip earnings are unchanged. On top of that it captures, per game, the full
(state, action, outcome) trajectory it sees on the live server -- real 8-player
FFA against the deployed opponent field, which cannot be reproduced locally.

Output: one gzipped JSON-Lines file per game in $PACHINKO_RECORD_DIR
(default data/live_ffa/). First line is a `meta` record (game_start players/seed,
terrain map_info, final settlement); each subsequent line is one observed frame:
    {tick, res, slot, scores, mu, eu, mb, eb, nodes, act}
  mu/eu (units): [id, x, y, unit_type, hp, owner, has_target, attack_moving]
  mb/eb (bldgs): [id, x, y, kind, hp, owner, spawn_toggle, upgrades_dict]
  nodes        : [x, y, richness, control, owner_slot]
  act          : list of canonical ClientMessage dicts (the wire action)

ALL recording is wrapped in try/except: a serialization error logs and is
swallowed, never propagating into on_tick and never disrupting live play.

Setup (same as mecha_slag):
    export PACHINKO_BOT_TOKEN=bot_...
    export PACHINKO_ORCHESTRATOR=https://pachinko-rts.com/orchestrator
    export PACHINKO_RECORD_DIR=data/live_ffa      # optional
    venv/Scripts/python agents/mecha_slag_record.py
"""
from __future__ import annotations
import gzip
import json
import logging
import os
import sys
import time

# make mecha_slag importable regardless of cwd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pachinko_sdk import run_online          # noqa: E402
from mecha_slag import SimpleAI              # noqa: E402

try:
    from pachinko_sdk.actions import encode_action as _encode_action
except Exception:  # pragma: no cover
    _encode_action = None

log = logging.getLogger("record")
OUT_DIR = os.environ.get("PACHINKO_RECORD_DIR", "data/live_ffa")


def _u(u):
    return [getattr(u, "id", -1), round(getattr(u, "x", 0.0), 1),
            round(getattr(u, "y", 0.0), 1), getattr(u, "unit_type", "?"),
            getattr(u, "hp", 0), getattr(u, "owner", -1),
            int(bool(getattr(u, "has_target", False))),
            int(bool(getattr(u, "attack_moving", False)))]


def _b(b):
    return [getattr(b, "id", -1), round(getattr(b, "x", 0.0), 1),
            round(getattr(b, "y", 0.0), 1), getattr(b, "kind", "?"),
            getattr(b, "hp", 0), getattr(b, "owner", -1),
            int(bool(getattr(b, "spawn_toggle", False))),
            dict(getattr(b, "upgrades", {}) or {})]


def _n(n):
    return [round(getattr(n, "x", 0.0), 1), round(getattr(n, "y", 0.0), 1),
            round(float(getattr(n, "richness", 0.0)), 3),
            getattr(n, "control", None),
            getattr(n, "owner_slot", getattr(n, "controlled_by", -1))]


def _act(a):
    if _encode_action is not None:
        try:
            return _encode_action(a)
        except Exception:
            pass
    return {"t": type(a).__name__}


class RecordingSlag(SimpleAI):
    def __init__(self):
        super().__init__()
        self._frames: list = []
        self._meta: dict = {}
        try:
            os.makedirs(OUT_DIR, exist_ok=True)
        except Exception:
            log.exception("could not create %s", OUT_DIR)

    def on_game_start(self, data: dict) -> None:
        super().on_game_start(data)
        try:
            self._frames = []
            self._meta = {"t_start": time.time(),
                          "start": {k: v for k, v in data.items() if k != "map_info"}}
            if data.get("map_info") is not None:
                self._meta["map_info"] = data["map_info"]   # terrain, once per game
        except Exception:
            log.exception("record on_game_start")

    def on_tick(self, state):
        actions = super().on_tick(state)
        try:
            self._frames.append({
                "tick": getattr(state, "tick", None),
                "res": getattr(state, "resources", None),
                "slot": getattr(state, "player_slot", None),
                "scores": list(getattr(state, "scores", []) or []),
                "mu": [_u(u) for u in state.my_units],
                "eu": [_u(u) for u in state.enemy_units],
                "mb": [_b(b) for b in state.my_buildings],
                "eb": [_b(b) for b in state.enemy_buildings],
                "nodes": [_n(n) for n in getattr(state, "resource_nodes", []) or []],
                "act": [_act(a) for a in (actions or [])],
            })
        except Exception:
            log.exception("record on_tick")
        return actions

    def on_match_settled(self, settlement) -> None:
        try:
            super().on_match_settled(settlement)
        except Exception:
            log.exception("super on_match_settled")
        try:
            self._meta["settled"] = {
                "won": getattr(settlement, "won", None),
                "net": getattr(settlement, "net", None),
                "rank": getattr(settlement, "my_rank", None),
                "pot": getattr(settlement, "pot", None),
            }
        except Exception:
            log.exception("record settle")

    def on_game_over(self, data: dict) -> None:
        try:
            super().on_game_over(data)
        except Exception:
            log.exception("super on_game_over")
        self._flush(data)

    def _flush(self, game_over: dict) -> None:
        try:
            if not self._frames:
                return
            ts = time.strftime("%Y%m%d_%H%M%S")
            slot = self._meta.get("start", {}).get("player_id")
            if slot is None and self._frames:
                slot = self._frames[-1].get("slot")
            won = (self._meta.get("settled") or {}).get("won")
            tag = "W" if won else ("L" if won is False else "X")
            path = os.path.join(
                OUT_DIR, f"{ts}_slot{slot}_{tag}_{len(self._frames)}f.jsonl.gz")
            with gzip.open(path, "wt", encoding="utf-8") as f:
                f.write(json.dumps({"type": "meta", **self._meta,
                                    "game_over": game_over}) + "\n")
                for fr in self._frames:
                    f.write(json.dumps(fr) + "\n")
            log.info("saved %d frames (%s) -> %s", len(self._frames), tag, path)
        except Exception:
            log.exception("record flush")
        finally:
            self._frames = []


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    token = os.environ.get("PACHINKO_BOT_TOKEN")
    orch = os.environ.get("PACHINKO_ORCHESTRATOR")
    if not token or not orch:
        sys.exit("set PACHINKO_BOT_TOKEN and PACHINKO_ORCHESTRATOR env vars first")

    bot = RecordingSlag()
    bot.rate_limit = True   # mirror the server's 10/s budget, same as mecha_slag
    log.info("recording live FFA trajectories to %s/", OUT_DIR)
    run_online(bot, orchestrator_url=orch, bot_token=token)


if __name__ == "__main__":
    main()
