import random, time
from isolation_sim import *
from isolation_bot import IsolationBot

s = new_game(random.Random())
bots = [IsolationBot(limit=1), FloodBot()]
for i, b in enumerate(bots):
    b.reset(i, s.obst, s.pos[i], s.pos[1 - i])

def show():
    print(f"\nTurn {s.t}")
    for r in range(9):
        row = ""
        for c in range(9):
            i = r * 9 + c
            if i == s.pos[0]: row += "A "
            elif i == s.pos[1]: row += "B "
            elif s.bstate == B_PLACED and i == s.bsq: row += "X "
            elif s.bstate == B_PRESENT and i == CENTRE: row += "* "
            elif s.obst & BIT[i]: row += "# "
            elif s.trail & BIT[i]: row += "+ "
            else: row += ". "
        print(row)

while not s.done:
    show()
    time.sleep(0.7)
    step(s, *[bots[i].act(make_obs(s, i)) for i in (0, 1)])

show()
print("Draw" if s.winner < 0 else ["Your bot wins", "Opponent wins"][s.winner])