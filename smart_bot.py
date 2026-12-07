"""IsolationBot that learns the opponent's habits during a match."""
import time

from isolation_bot import IsolationBot, evaluate, solve_matrix, voronoi, flood
from isolation_sim import (BIT, CENTRE, FULL, NEIGH, B_PRESENT, blocked_mask,
                           legal_actions, legal_moves, step)

STYLES = ("open", "area", "hunter", "bomber", "random")


def style_probs(s, i, style):
    """How a player with this habit would choose among its moves."""
    moves = legal_moves(s, i)
    free = FULL & ~blocked_mask(s)
    scores = []
    for q in moves:
        if style == "open":
            v = (1 + (NEIGH[q] & free).bit_count()) ** 2
        elif style == "area":
            f = free & ~BIT[s.pos[i]]
            v = (1 + flood(BIT[q], f).bit_count() + (NEIGH[q] & f).bit_count()) ** 6
        elif style == "hunter":
            a, b = voronoi(q, s.pos[1 - i], free & ~BIT[q] & ~BIT[s.pos[1 - i]])
            v = (1 + a / (b + 1)) ** 4
        elif style == "bomber":
            d = max(abs(q // 9 - 4), abs(q % 9 - 4))
            v = (5 - d) ** 4 * (5 if q == CENTRE and s.bstate == B_PRESENT else 1)
        else:
            v = 1
        scores.append(v)
    total = sum(scores)
    return moves, [v / total for v in scores] if total else []


class SmartBot(IsolationBot):
    name = "smart"

    def reset(self, *args):
        super().reset(*args)
        self.belief = {k: 1 / len(STYLES) for k in STYLES}
        self.seen_moves = 0

    def act(self, ob):
        try:
            self._learn(ob)
        except Exception:
            pass
        return super().act(ob)

    def _learn(self, ob):
        if self.prev is None or ob.opp is None:
            return
        before = self.prev[0].opp
        if before is None or before == ob.opp:
            return
        worlds = [p for p in self.parts if p.pos[self.opp] == before][:5]
        if not worlds:
            return
        for k in STYLES:
            like = 0.0
            for w in worlds:
                moves, probs = style_probs(w, self.opp, k)
                like += dict(zip(moves, probs)).get(ob.opp, 0)
            self.belief[k] *= like / len(worlds) + 0.03
        total = sum(self.belief.values())
        self.belief = {k: v / total for k, v in self.belief.items()}
        self.seen_moves += 1

    def _predict(self, s):
        out = {}
        for k in STYLES:
            for m, p in zip(*style_probs(s, self.opp, k)):
                out[m] = out.get(m, 0) + self.belief[k] * p
        return out

    def _decide(self, ob, deadline):
        legal = self._legal(ob)
        if len(legal) <= 1:
            return legal[0] if legal else None
        trust = min(0.5, 0.05 * self.seen_moves)   # exploit more as evidence grows
        worlds = list(self.parts)
        self.rng.shuffle(worlds)
        total = {a: 0.0 for a in legal}
        mix = {a: 0.0 for a in legal}
        count = 0
        for W in worlds[: self.nw]:
            if count >= 3 and time.perf_counter() > deadline:
                break
            theirs = legal_actions(W, self.opp)
            mine = legal_actions(W, self.me)
            if not theirs or any(a not in mine for a in legal):
                continue
            M = []
            for a in legal:
                row = []
                for b in theirs:
                    ns = W.copy()
                    step(ns, *((a, b) if self.me == 0 else (b, a)))
                    row.append(evaluate(ns, self.me))
                M.append(row)
            x, y = solve_matrix(M)
            guess = self._predict(W)
            y = [(1 - trust) * p + trust * guess.get(b, 0) for p, b in zip(y, theirs)]
            for i, a in enumerate(legal):
                total[a] += sum(v * w for v, w in zip(M[i], y))
                mix[a] += x[i]
            count += 1
        if not count:
            return None
        best = max(total.values())
        cands = [a for a in legal if total[a] >= best - 0.02 * count]
        return self.rng.choices(cands, [mix[a] / count + 0.02 for a in cands])[0]
