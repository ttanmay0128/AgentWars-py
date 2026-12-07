"""AgentWars entry point: connects the official client to IsolationBot.
Keep isolation_bot.py and isolation_sim.py in the same folder."""
from __future__ import annotations

from client import (DIR_DELTAS, Action, EndInfo, StartInfo, TurnState, move,
                    place_bomb, run_agent)
from isolation_bot import IsolationBot
from isolation_sim import BIT, VIEW, Obs

tournament_state: dict = {"matches": 0, "wins": 0, "draws": 0, "losses": 0}


def sq(coord):
    return coord[0] * 9 + coord[1]


def setup_match(start: StartInfo, tournament_state: dict) -> dict:
    # use half the server's limit, leaving room for network delay
    bot = IsolationBot(limit=start.turn_timeout_ms / 1000, safety=0.5,
                       particles=150, worlds=100)
    obst = 0
    for c in start.obstacles:
        obst |= BIT[sq(c)]
    me = 0 if start.you == "A" else 1
    bot.reset(me, obst, sq(start.pos), sq(start.opp_start))
    print(f"[bot] turn limit {start.turn_timeout_ms} ms")
    return {"bot": bot, "me": me, "offset": None}


def to_obs(state: TurnState, m: dict) -> Obs:
    if m["offset"] is None:
        # the bot counts turns from 1; handle a server that starts at 0
        m["offset"] = 1 if state.t == 0 else 0
    ob = Obs()
    ob.t = state.t + m["offset"]
    ob.me = m["me"]
    ob.pos = sq(state.pos)
    ob.opp = sq(state.opp) if state.opp is not None else None
    seen = 0
    for c in state.trails:
        seen |= BIT[sq(c)]
    ob.seen = seen & VIEW[ob.pos]
    ob.pickup = state.pickup
    ob.placed = ((sq(state.placed.pos), state.placed.pt + m["offset"])
                 if state.placed else None)
    ob.owns = ob.can_bomb = state.has_bomb
    return ob


def on_turn(state: TurnState, match_state: dict, tournament_state: dict) -> Action:
    legal = {}  # target square -> direction
    for d in state.board.legal_moves():
        target = state.board.simulate_move(d)
        if state.placed is None or target != state.placed.pos:
            legal[sq(target)] = d
    try:
        a = match_state["bot"].act(to_obs(state, match_state))
        if a is not None and a < 0 and state.has_bomb:
            return place_bomb(-a)
        if a in legal:
            return move(legal[a])
        print(f"[bot] t={state.t} fallback used")
    except Exception as e:
        print(f"[bot] t={state.t} error: {e!r}")
    if legal:
        # most open neighbouring square
        best = max(legal.values(), key=lambda d: len(
            state.board.legal_moves(state.board.simulate_move(d))))
        return move(best)
    return place_bomb(5) if state.has_bomb else move("N")


def on_match_end(end: EndInfo, match_state: dict, tournament_state: dict) -> None:
    tournament_state["matches"] += 1
    key = "draws" if end.is_draw else "wins" if end.is_win else "losses"
    tournament_state[key] += 1
    print(f"[bot] {tournament_state}")


if __name__ == "__main__":
    run_agent(setup_match, on_turn, on_match_end, tournament_state)