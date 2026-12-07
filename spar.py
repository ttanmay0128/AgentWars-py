"""Test both bots against tough opponents.  Run:  py spar.py 100"""
import random
import sys
import time
from multiprocessing import Pool
import os

from isolation_bot import IsolationBot, escape_dist
from isolation_sim import (BIT, ZONE, FloodBot, make_obs, new_game, step)
from smart_bot import SmartBot, style_probs


class Hunter:
    """Cuts off your space, takes the bomb and uses it when you are close."""
    def reset(self, me, *_):
        self.me = me

    def act(self, ob, s):
        moves, probs = style_probs(s, self.me, "hunter")
        p, o = s.pos[self.me], s.pos[1 - self.me]
        if ob.can_bomb and BIT[o] & ZONE[p]:
            blocked = s.obst | s.trail | BIT[p] | BIT[o]
            if escape_dist(p, blocked, ZONE[p]) <= 2:
                return -2
        return max(zip(probs, moves))[1]


class Cheater(IsolationBot):
    """Sees the whole board (impossible in the real game): a very hard test."""
    def act(self, ob, s):
        self.parts = [s.copy()]
        a = self._decide(ob, time.perf_counter() + 0.2)
        return a if a is not None else self._legal(ob)[0]


def game(job):
    mine, foe, g = job
    seat = g % 2
    s = new_game(random.Random(g // 2))
    me = {"old": IsolationBot, "smart": SmartBot}[mine](limit=0.2, seed=g)
    other = {"flood": lambda: FloodBot(g), "hunter": Hunter,
             "cheater": lambda: Cheater(seed=g), "old": lambda: IsolationBot(limit=0.2, seed=g + 1)}[foe]()
    bots = [other, other]
    bots[seat] = me
    for i, b in enumerate(bots):
        b.reset(i, s.obst, s.pos[i], s.pos[1 - i])
    while not s.done and s.t < 200:
        acts = []
        for i, b in enumerate(bots):
            ob = make_obs(s, i)
            acts.append(b.act(ob, s) if isinstance(b, (Hunter, Cheater)) else b.act(ob))
        step(s, *acts)
    return 0.5 if s.winner < 0 else float(s.winner == seat)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        for foe in ("flood", "hunter", "old", "cheater"):
            for mine in ("old", "smart"):
                r = sum(pool.map(game, [(mine, foe, g) for g in range(n)])) / n
                print(f"{mine:>5} vs {foe:<8} {r:.0%}", flush=True)
