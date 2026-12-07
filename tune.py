"""Self-play tuning. Run:  py tune.py 35   (minutes)
Edits the four weights in isolation_bot.py only if the new ones prove better.
A copy of the old file is kept as isolation_bot_backup.py."""
import os
import random
import re
import shutil
import sys
import time
from multiprocessing import Pool

import isolation_bot as B
from isolation_sim import play

NAMES = ["W_TERR", "W_MOB", "W_BOMB_OWN", "W_PICK"]


class Tuned(B.IsolationBot):
    def __init__(self, weights, seed):
        super().__init__(limit=0.2, seed=seed)
        self.weights = weights

    def act(self, ob):
        for name, value in zip(NAMES, self.weights):
            setattr(B, name, value)
        return super().act(ob)


def one_game(job):
    new, old, g = job
    seat = g % 2
    bots = [Tuned(old, g), Tuned(old, g + 1)]
    bots[seat] = Tuned(new, g + 2)
    winner = play(bots[0], bots[1], random.Random(g // 2))["winner"]
    return 0.5 if winner < 0 else float(winner == seat)


def score(pool, new, old, games):
    base = random.randrange(10**6) * 2
    jobs = [(new, old, base + i) for i in range(games)]
    return sum(pool.map(one_game, jobs)) / games


if __name__ == "__main__":
    minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 35
    original = [getattr(B, n) for n in NAMES]
    best = original[:]
    end = time.time() + minutes * 60
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        tries = 0
        while time.time() < end:
            tries += 1
            cand = [round(w * random.choice([0.5, 0.7, 1, 1.4, 2]), 4) for w in best]
            if cand == best:
                continue
            s = score(pool, cand, best, 100)
            if s > 0.55:
                s = score(pool, cand, best, 300)   # confirm, to filter out luck
                if s > 0.53:
                    best = cand
                    print("improved:", dict(zip(NAMES, best)))
            print(f"try {tries}: {s:.0%}")
        if best == original:
            print("No better weights found. Nothing changed.")
        else:
            final = score(pool, best, original, 600)
            print(f"new vs original: {final:.1%}")
            if final > 0.53:
                shutil.copy("isolation_bot.py", "isolation_bot_backup.py")
                text = open("isolation_bot.py", encoding="utf-8").read()
                for n, v in zip(NAMES, best):
                    text = re.sub(rf"(?m)^{n} = [0-9.]+", f"{n} = {v}", text)
                open("isolation_bot.py", "w", encoding="utf-8").write(text)
                print("Saved to isolation_bot.py")
            else:
                print("Not clearly better. Nothing changed.")
