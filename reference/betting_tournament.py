"""
betting_tournament.py — sketch of how 0.5.0's PyBettingState wraps a series of
RTS games into a bankroll (poker) tournament.

The product loop is: players ante/bet on each hand → an RTS game is played →
the RTS finish order settles the pot. PyBettingState models the *betting* round
(blinds, fold/call/raise/all-in, side pots); the RTS engine decides who wins the
chips. This file stitches the two together with a stubbed RTS result so you can
see the bankroll dynamics without running full games.

    ./venv/bin/python betting_tournament.py [hands] [seed]

Nothing here talks to the orchestrator — it's a local illustration built only on
pachinko_pybind (PyBettingState) plus a placeholder `play_rts_game`.
"""
import sys
import pachinko_pybind as p

NUM_PLAYERS = 2


def play_rts_game(seed: int, bankrolls: list[int]) -> list[int]:
    """STUB for the real RTS match. Returns a finish order: seat indices from
    1st place to last. Replace this with an actual PachinkoEnv game (drive both
    sides, read winner_slot from get_state) — here we just make it deterministic
    in `seed` and lightly favour the shorter stack so the tournament doesn't
    instantly snowball, purely so the demo shows lead changes.
    """
    # deterministic pseudo-result from the seed; no Math.random needed
    underdog = min(range(len(bankrolls)), key=lambda i: bankrolls[i])
    winner = underdog if (seed * 2654435761) % 3 == 0 else (seed % len(bankrolls))
    rest = [s for s in range(len(bankrolls)) if s != winner]
    return [winner] + rest


def decide_bet(bs, seat: int) -> tuple[str, int]:
    """Trivial wager policy for the demo: call when cheap, fold when the call is
    a big chunk of the stack, never bluff. A real bot would weight this by its
    expected RTS edge (e.g. starting-item strength). Returns (action, amount)."""
    players = {pl["player_index"]: pl for pl in bs.players()}
    me = players[seat]
    to_call = max(0, bs.current_bet - me["chips_committed"])
    if to_call == 0:
        return "call", 0                      # check
    if to_call > me["bankroll"] * 0.4:
        return "fold", 0
    return "call", 0


def play_betting_round(bs) -> None:
    """Drive fold/call/raise until the round resolves."""
    guard = 0
    while not bs.round_complete and guard < 64:
        guard += 1
        seat = bs.action_index
        if not bs.is_player_turn(seat):
            break
        action, amount = decide_bet(bs, seat)
        bs.process_action(action, amount)


def main() -> None:
    hands = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    seed0 = int(sys.argv[2]) if len(sys.argv) > 2 else 7

    specs = p.game_specs()["economy"]
    bankrolls = [specs["starting_bankroll"]] * NUM_PLAYERS
    print(f"tournament: {NUM_PLAYERS} players, {hands} hands, "
          f"start bankroll {bankrolls}  (SB={specs['small_blind']} BB={specs['big_blind']})\n")

    for hand in range(hands):
        live = [i for i, b in enumerate(bankrolls) if b > 0]
        if len(live) < 2:
            print(f"hand {hand}: only one solvent player left — tournament over")
            break

        # One PyBettingState per hand, seeded with the current bankrolls.
        bs = p.PyBettingState(bankrolls, num_players=NUM_PLAYERS, seed=seed0 + hand)
        bs.start_new_round(seed=seed0 + hand)

        # 1. wager round
        play_betting_round(bs)
        pot = bs.total_pot()

        # 2. the RTS game decides who takes the pot
        finish_order = play_rts_game(seed0 + hand, bankrolls)

        # 3. settle: distribute_winnings returns the zero-sum net delta per seat
        #    (e.g. [+pot/2, -pot/2]); side pots for all-ins/uneven stacks are
        #    handled internally. Apply the deltas to carry bankrolls forward.
        net = bs.distribute_winnings(finish_order)
        bankrolls = [bankrolls[i] + net[i] for i in range(NUM_PLAYERS)]

        print(f"hand {hand}: pot={pot:4d}  winner=seat {finish_order[0]}  "
              f"net={net}  -> bankrolls {bankrolls}  (Σ={sum(bankrolls)})")

    print(f"\nfinal standings: {bankrolls}")


if __name__ == "__main__":
    main()
