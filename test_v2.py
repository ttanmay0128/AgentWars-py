"""Run:  py test_v2.py 100"""
import sys
from isolation_arena import match
from isolation_bot import IsolationBot
from isolation_sim import RandomBot, FloodBot
from v2_bot import UpgradedBot

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    old = lambda g: IsolationBot(limit=0.2, seed=g)
    new = lambda g: UpgradedBot(limit=0.2, seed=g)
    foes = {"random": RandomBot, "flood": FloodBot,
            "previous": lambda g: IsolationBot(limit=0.2, seed=g + 999)}
    for foe, make in foes.items():
        for name, bot in (("old", old), ("v2", new)):
            w, l, d, bad, worst, _ = match(bot, make, n, 0.2)
            print(f"{name:>3} vs {foe:<8} W{w} L{l} D{d} score {(w + d / 2) / n:.0%} "
                  f"illegal {bad} worst {worst * 1000:.0f}ms", flush=True)