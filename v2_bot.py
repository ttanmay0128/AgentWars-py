"""SmartBot (opponent profiling) + safety guards + better losing/bomb scoring."""
import smart_bot
from isolation_bot import IsolationBot, bomb_outcome, escape_dist, evaluate, flood, path_est
from isolation_sim import BIT, FULL, NEIGH, ZONE, B_PLACED, B_GONE


def score(s, me):
    if not s.done and s.bstate == B_PLACED and bomb_outcome(s, me) is None:
        after = s.copy()                      # judge the board the blast will leave
        after.trail &= ~ZONE[s.bsq]
        after.bstate = B_GONE
        return evaluate(after, me)
    v = evaluate(s, me)
    if not s.done and v <= -0.97:             # losing anyway: survive as long as possible
        free = FULL & ~(s.obst | s.trail | BIT[s.pos[0]] | BIT[s.pos[1]])
        p = s.pos[me]
        v = -1 + 0.002 * path_est(p, flood(NEIGH[p] & free, free))[0]
    return v


class UpgradedBot(smart_bot.SmartBot):
    def _decide(self, ob, deadline):
        old, smart_bot.evaluate = smart_bot.evaluate, score
        try:
            return super()._decide(ob, deadline)
        finally:
            smart_bot.evaluate = old

    def _legal(self, ob):
        legal = IsolationBot._legal(self, ob)
        blocked = self.obst | ob.seen
        if ob.opp is not None:
            blocked |= BIT[ob.opp]
        safe = list(legal)
        if ob.placed:                          # blast guard: assume the earliest blast
            sq, placed_t = ob.placed
            mine = self.placer == self.me and self.my_cd
            blast = placed_t + self.my_cd if mine else max(ob.t, placed_t + 2)
            zone, wall = ZONE[sq], blocked | BIT[sq]
            safe = [a for a in safe if not BIT[a] & zone or
                    (blast > ob.t and escape_dist(a, wall, zone) <= blast - ob.t)]
        else:                                  # never place a bomb you cannot leave
            safe = [a for a in safe if a >= 0 or
                    escape_dist(ob.pos, blocked | BIT[ob.pos], ZONE[ob.pos]) <= -a]
        safe = safe or legal
        moves = [a for a in safe if a >= 0]    # dead-end guard
        if moves:
            free = FULL & ~blocked & ~BIT[ob.pos]
            room = {a: path_est(a, flood(NEIGH[a] & free & ~BIT[a], free & ~BIT[a]))[0]
                    for a in moves}
            need = min(5, max(room.values()))
            safe = [a for a in safe if a < 0 or room[a] >= need]
        return safe