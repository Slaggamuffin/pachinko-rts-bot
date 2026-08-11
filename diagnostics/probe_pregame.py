"""
probe_pregame.py — determine what the bot knows at PRE-GAME decision time.

Logs the exact order of on_game_start / on_mulligan / on_bet_action / first
on_tick, and at each betting/mulligan decision records whether:
  - the map has arrived yet (spawn_positions available -> starting location)
  - the map payload carries node locations/richness
  - any RTS state frame (which is the ONLY source of nodes) has arrived yet

Passive decisions (accept / call) so it doesn't disrupt play.

    source .env && venv/bin/python probe_pregame.py
"""
import os
import sys
import logging
from pachinko_sdk import run_online, Bot, MulliganDecision, BetDecision


class ProbeBot(Bot):
    def __init__(self):
        self.seq = 0
        self.map_info = None
        self.first_tick_seen = False
        self.node_count_at_first_tick = None

    def _n(self):
        self.seq += 1
        return self.seq

    def on_game_start(self, data: dict) -> None:
        self.map_info = data.get("map_info") or {}
        mk = list(self.map_info.keys())
        has_nodes = any("node" in k.lower() for k in mk)
        has_spawns = "spawn_positions" in self.map_info
        print(f"[probe #{self._n()}] GAME_START  map_info_keys={mk}", flush=True)
        print(f"[probe]            -> starting_location(spawn_positions)={has_spawns}  "
              f"node_data_in_map={has_nodes}  num_players={data.get('num_players')}", flush=True)

    def on_mulligan(self, obs):
        print(f"[probe #{self._n()}] MULLIGAN     map_known={self.map_info is not None}  "
              f"rts_state_seen={self.first_tick_seen}  items={len(getattr(obs,'items',[]) or [])}  "
              f"bankroll={getattr(obs,'bankroll',None)}", flush=True)
        return MulliganDecision.accept()

    def on_bet_action(self, obs):
        rnd = getattr(obs, "round", None)
        items = getattr(obs, "my_items", None) or []
        # LEAK CHECK: what spawn data does the pre-game betting obs actually carry?
        mi = getattr(obs, "map_info", None)
        sp = getattr(mi, "spawn_positions", None) if mi else None
        my = getattr(mi, "my_spawn", None) if mi else None
        nodes = getattr(mi, "resource_nodes", None) if mi else None
        print(f"[probe #{self._n()}] BET round={rnd}  my_seat={getattr(obs,'my_seat',None)}  "
              f"my_items={len(items)}", flush=True)
        print(f"[probe]  LEAK-CHECK: my_spawn={my}  "
              f"spawn_positions_len={len(sp) if sp is not None else None} "
              f"spawn_positions={sp}  nodes_in_obs={len(nodes) if nodes is not None else None}",
              flush=True)
        return BetDecision.call()

    def on_tick(self, state):
        if not self.first_tick_seen:
            self.first_tick_seen = True
            self.node_count_at_first_tick = len(list(state.resource_nodes))
            print(f"[probe #{self._n()}] FIRST_TICK   tick={state.tick}  "
                  f"nodes_in_state={self.node_count_at_first_tick}  "
                  f"(this is the FIRST time node locations/richness are available)", flush=True)
        return []

    def on_match_settled(self, settlement) -> None:
        print(f"[probe #{self._n()}] MATCH_SETTLED net={getattr(settlement,'net',None)}", flush=True)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    token = os.environ.get("PACHINKO_BOT_TOKEN")
    orch = os.environ.get("PACHINKO_ORCHESTRATOR")
    if not token or not orch:
        sys.exit("set env (source .env)")
    run_online(ProbeBot(), orchestrator_url=orch, bot_token=token)


if __name__ == "__main__":
    main()
