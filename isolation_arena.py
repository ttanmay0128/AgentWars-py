"""Run:  py isolation_arena.py [games_per_matchup] [time_limit_seconds]"""
import random
import sys
import time

from isolation_sim import play, RandomBot, FloodBot
from isolation_bot import IsolationBot


def match(make_a, make_b, games, limit, seed0=1000):
    """A vs B, alternating seats. Returns (A wins, B wins, draws, illegal_A, worst_time_A)."""
    aw = bw = dr = ill = 0
    worst = 0.0
    turns = 0
    for g in range(games):
        a, b = make_a(g), make_b(g)
        rng = random.Random(seed0 + g)
        if g % 2 == 0:
            r = play(a, b, rng, limit=limit)
            w = {0: "A", 1: "B", -1: "D"}[r["winner"]]
            ill += r["illegal"][0]
            worst = max(worst, r["max_time"][0])
        else:
            r = play(b, a, rng, limit=limit)
            w = {0: "B", 1: "A", -1: "D"}[r["winner"]]
            ill += r["illegal"][1]
            worst = max(worst, r["max_time"][1])
        turns += r["turns"]
        aw += w == "A"
        bw += w == "B"
        dr += w == "D"
    return aw, bw, dr, ill, worst, turns / games


if __name__ == "__main__":
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    limit = float(sys.argv[2]) if len(sys.argv) > 2 else 0.3
    mk_bot = lambda g: IsolationBot(limit=limit, seed=g)
    for name, mk in (("random", lambda g: RandomBot(g)), ("flood", lambda g: FloodBot(g))):
        t = time.time()
        aw, bw, dr, ill, worst, avg_t = match(mk_bot, mk, games, limit)
        print(f"pimc vs {name:<7} W{aw}-L{bw}-D{dr}  illegal={ill}  "
              f"worst move={worst*1000:.0f}ms (limit {limit*1000:.0f})  avg turns={avg_t:.0f}  "
              f"[{time.time()-t:.0f}s]")
