"""
isolation_bot.py - AgentWars "Isolation Arena" bot.

WHY THIS DESIGN (the game is simultaneous-move + hidden information + one bomb):

 1. BELIEF  - a particle filter. Each particle is a COMPLETE hypothetical game state
    (opponent position, trails you never saw, bomb timing). Every turn each particle is
    advanced with the exact rules engine and kept only if the result matches what the bot
    actually observed. Impossible worlds die automatically; nothing is hand-coded.
 2. DECISION - for several sampled worlds, build the payoff matrix
    (my action x opponent action), resolve every pair with the exact rules, score the
    outcome, and solve the matrix game (mixed strategy). Moves are NOT assumed to alternate,
    so collisions and "same square" outcomes are handled correctly.
 3. EVALUATION - Voronoi territory when the players are still connected; longest-path
    survival (exact DFS when small) once the board splits; and an exact "can each player
    escape the blast zone in time" check whenever a bomb is placed. The hidden countdown is
    handled by sampling it per world, so the risk emerges as a probability.

USAGE
    bot = IsolationBot(limit=<their per-move limit in seconds>)
    bot.reset(me, obstacle_mask, my_start_square, opp_start_square)
    action = bot.act(obs)          # obs: see isolation_sim.Obs  (adapt their format to it)
Actions: 0..80 = move to that square index; -2..-5 = place bomb with that countdown.
"""
import math
import random
import time

from isolation_sim import (BIT, CENTRE, FULL, NEIGH, SQ, VIEW, ZONE, B_GONE, B_OWNED,
                           B_PENDING, B_PLACED, B_PRESENT, State, bits, blocked_mask,
                           can_place, legal_actions, legal_moves, make_obs, nbr_mask, step)

# ------------------------------------------------------------------ tunable weights
W_TERR = 2.0          # slope of the territory term
W_MOB = 0.03          # mobility difference
W_BOMB_OWN = 0.10     # value of holding an unused bomb
W_PICK = 0.04         # value of being closer to the pickup
CLAMP = 0.97          # heuristic scores stay strictly below a real win/loss (+-1)


# ------------------------------------------------------------------ board helpers
def flood(seed, free):
    m = seed & free
    while True:
        n = (m | nbr_mask(m)) & free
        if n == m:
            return m
        m = n


_PATH = {}


def path_est(start, region, cap=700):
    """Longest walk (in moves) from `start` through squares of `region`.
    Returns (length, exact). Warnsdorff-ordered DFS; exact when the node cap is not hit."""
    if not region:
        return 0, True
    key = (start, region)
    hit = _PATH.get(key)
    if hit is not None:
        return hit
    total = region.bit_count()
    best = 0
    nodes = 0

    def rec(p, avail, d):
        nonlocal best, nodes
        nodes += 1
        if d > best:
            best = d
        if best == total or nodes > cap:
            return
        if d + avail.bit_count() <= best:
            return
        nxt = NEIGH[p] & avail
        if not nxt:
            return
        cand = sorted(((NEIGH[q] & avail & ~BIT[q]).bit_count(), q) for q in bits(nxt))
        for _, q in cand:
            rec(q, avail & ~BIT[q], d + 1)
            if best == total or nodes > cap:
                return

    rec(start, region, 0)
    res = (best, nodes <= cap)
    if len(_PATH) > 60000:
        _PATH.clear()
    _PATH[key] = res
    return res


def escape_dist(p, blocked, zone, limit=6):
    """Moves needed to get from p to a square outside `zone` (99 if impossible)."""
    seen = front = BIT[p]
    d = 0
    while front and d < limit:
        d += 1
        nxt = nbr_mask(front) & ~blocked & ~seen
        if nxt & ~zone:
            return d
        seen |= nxt
        front = nxt
    return 99


def bomb_outcome(s, me):
    """Placed bomb: can each player leave the 3x3 zone before the blast (countdown is exact
    inside a sampled world)? Returns +1/-1/0 if someone dies, else None."""
    z = ZONE[s.bsq]
    avail = s.btime + s.bcd - s.t + 1            # movements left before the blast resolves
    if avail <= 0:
        return None
    base = s.obst | s.trail | BIT[s.bsq]
    die = [False, False]
    for i in (0, 1):
        p = s.pos[i]
        if BIT[p] & z:
            die[i] = escape_dist(p, base | BIT[s.pos[1 - i]], z) > avail
    opp = 1 - me
    if die[me] and die[opp]:
        return 0.0
    if die[me]:
        return -1.0
    if die[opp]:
        return 1.0
    return None


def voronoi(pm, po, free):
    """Squares each player reaches strictly first (ties are contested = neither)."""
    fa, fb = BIT[pm], BIT[po]
    va = vb = ca = cb = 0
    while fa or fb:
        na = nbr_mask(fa) & free & ~va & ~vb
        nb = nbr_mask(fb) & free & ~vb & ~va
        both = na & nb
        ca |= na & ~both
        cb |= nb & ~both
        va |= na
        vb |= nb
        fa, fb = na, nb
    return ca.bit_count(), cb.bit_count()


def cheb(a, b):
    return max(abs(a // 9 - b // 9), abs(a % 9 - b % 9))


def evaluate(s, me):
    """Score of state s (start of a turn) for player `me`, in [-1, 1]."""
    opp = 1 - me
    if s.done:
        return 0.0 if s.winner < 0 else (1.0 if s.winner == me else -1.0)
    if s.bstate == B_PLACED:
        o = bomb_outcome(s, me)
        if o is not None:
            return o
    pm, po = s.pos[me], s.pos[opp]
    free = FULL & ~blocked_mask(s) & ~BIT[pm] & ~BIT[po]
    rm = flood(NEIGH[pm] & free, free)
    ro = flood(NEIGH[po] & free, free)
    my_bomb = s.bstate == B_OWNED and s.owner == me
    op_bomb = s.bstate == B_OWNED and s.owner == opp
    if not (rm & ro):                                   # board is split: pure survival race
        lm, em = path_est(pm, rm)
        lo, eo = path_est(po, ro)
        margin = lm - lo
        if em and eo:
            v = 0.0 if margin == 0 else (1.0 if margin > 0 else -1.0)
        else:
            v = 0.9 * math.tanh(0.7 * margin)
        loser_has_bomb = (margin < 0 and my_bomb) or (margin > 0 and op_bomb)
        if loser_has_bomb:                              # a bomb can reopen the walls
            v = 0.25 if margin > 0 else -0.25
        return max(-1.0, min(1.0, v))
    ca, cb = voronoi(pm, po, free)
    v = 0.9 * math.tanh(W_TERR * (ca - cb) / (ca + cb + 1))
    v += W_MOB * ((NEIGH[pm] & free).bit_count() - (NEIGH[po] & free).bit_count()) / 8.0
    if s.bstate == B_OWNED:
        v += W_BOMB_OWN if s.owner == me else -W_BOMB_OWN
    elif s.bstate == B_PRESENT:
        v += W_PICK * (cheb(po, CENTRE) - cheb(pm, CENTRE)) / 4.0
    return max(-CLAMP, min(CLAMP, v))


# ------------------------------------------------------------------ matrix game
def solve_matrix(M, iters=140):
    """Zero-sum matrix game (row player maximises). Returns (row_mix, col_mix)."""
    n, m = len(M), len(M[0])
    row_min = [min(r) for r in M]
    col_max = [max(M[i][j] for i in range(n)) for j in range(m)]
    lo, hi = max(row_min), min(col_max)
    if lo >= hi - 1e-9:                                 # saddle point: pure strategies
        x, y = [0.0] * n, [0.0] * m
        x[row_min.index(lo)] = 1.0
        y[col_max.index(hi)] = 1.0
        return x, y
    MT = [[M[i][j] for i in range(n)] for j in range(m)]
    rx, ry = [0.0] * n, [0.0] * m
    sx, sy = [0.0] * n, [0.0] * m
    for _ in range(iters):
        px = [r if r > 0 else 0.0 for r in rx]
        py = [r if r > 0 else 0.0 for r in ry]
        tx, ty = sum(px), sum(py)
        x = [p / tx for p in px] if tx > 0 else [1.0 / n] * n
        y = [p / ty for p in py] if ty > 0 else [1.0 / m] * m
        for i in range(n):
            sx[i] += x[i]
        for j in range(m):
            sy[j] += y[j]
        ux = [sum(a * b for a, b in zip(M[i], y)) for i in range(n)]
        uy = [-sum(a * b for a, b in zip(MT[j], x)) for j in range(m)]
        vx = sum(a * b for a, b in zip(x, ux))
        vy = sum(a * b for a, b in zip(y, uy))
        for i in range(n):
            rx[i] += ux[i] - vx
        for j in range(m):
            ry[j] += uy[j] - vy
    tx, ty = sum(sx), sum(sy)
    return [v / tx for v in sx], [v / ty for v in sy]


# ------------------------------------------------------------------ the bot
class IsolationBot:
    name = "pimc"

    def __init__(self, limit=1.0, safety=0.7, overhead=0.0, particles=36, worlds=18,
                 seed=None, debug=False):
        self.limit, self.safety, self.overhead = limit, safety, overhead
        self.np, self.nw = particles, worlds
        self.rng = random.Random(seed)
        self.debug = debug
        self.errors = 0
        self.info = {}

    # ---- lifecycle
    def reset(self, me, obst, my_start, opp_start):
        self.me, self.opp = me, 1 - me
        self.obst = obst
        self.starts = (my_start, opp_start)
        self.parts = []
        self.prev = None                  # (obs, action) of the previous turn
        self.life = "pending"             # pending | present | me | opp | placed | gone
        self.opp_got = -1
        self.my_cd = 0
        self.placer = -1
        self.cert = 0                     # trails certain in every particle
        self.last_opp = opp_start
        self.last_opp_t = 1
        self.errors = 0
        _PATH.clear()

    def act(self, ob):
        t0 = time.perf_counter()
        deadline = t0 + max(0.0, self.limit * self.safety - self.overhead)
        action = None
        try:
            self._track(ob)
            if self.prev is None:
                self.parts = self._initial(ob) if ob.t == 1 else self._rebuild(ob)
            else:
                self._update(ob, deadline)
            if ob.opp is not None:
                self.last_opp, self.last_opp_t = ob.opp, ob.t
            action = self._decide(ob, deadline)
        except Exception:
            self.errors += 1
            if self.debug:
                raise
        legal = self._legal(ob)
        if action not in legal:
            action = self._fallback(ob, legal)
        if action is not None and action < 0:
            self.my_cd = -action
        self.prev = (ob, action)
        return action

    # ---- what I can legally do (fully determined by what I see)
    def _legal(self, ob):
        blocked = self.obst | ob.seen
        if ob.placed:
            blocked |= BIT[ob.placed[0]]
        if ob.opp is not None:
            blocked |= BIT[ob.opp]
        acts = list(bits(NEIGH[ob.pos] & ~blocked))
        if ob.can_bomb:
            acts += [-2, -3, -4, -5]
        return acts

    # ---- bookkeeping about the bomb's life cycle
    def _track(self, ob):
        if self.prev is not None:
            pob, pa = self.prev
            if self.life == "present" and not ob.pickup and not ob.owns and not ob.placed:
                if pa == CENTRE and ob.pos == pob.pos:
                    self.life = "gone"                      # both chose it: destroyed
                else:
                    self.life, self.opp_got = "opp", ob.t - 1   # opponent collected it
            elif self.life == "placed" and not ob.placed:
                self.life = "gone"                          # exploded
            if ob.placed and self.life != "placed":
                self.placer = self.me if (pa is not None and pa < 0) else self.opp
        if ob.placed:
            self.life = "placed"
        elif ob.pickup:
            self.life = "present"
        elif ob.owns:
            self.life = "me"
        if self.life == "pending" and ob.t > 12:
            self.life = "gone"

    # ---- belief: creation
    def _initial(self, ob):
        out = []
        for _ in range(self.np):
            s = State()
            s.t = ob.t
            s.pos[self.me], s.pos[self.opp] = self.starts
            s.obst = self.obst
            s.appear = self.rng.randint(3, 12)
            out.append(s)
        return out

    def _rebuild(self, ob):
        """Fresh belief from the current observation (start of game late, or belief collapse)."""
        me, opp = self.me, self.opp
        view = VIEW[ob.pos]
        base = State()
        base.t, base.obst = ob.t, self.obst
        base.pos[me] = ob.pos
        base.trail = (self.cert & ~view) | ob.seen
        life = self.life
        if life == "placed":
            base.bstate = B_PLACED
            base.bsq, base.btime = ob.placed
        elif life == "present":
            base.bstate = B_PRESENT
        elif life == "me":
            base.bstate, base.owner = B_OWNED, me
            base.got = ob.t - 1 if ob.can_bomb else ob.t
        elif life == "opp":
            base.bstate, base.owner, base.got = B_OWNED, opp, self.opp_got
        elif life == "gone":
            base.bstate = B_GONE
        blk = base.trail | self.obst | (BIT[base.bsq] if life == "placed" else 0)
        if ob.opp is not None:
            cand = [ob.opp]
        else:
            cand = [i for i in range(SQ) if not (BIT[i] & (view | blk))]
            r = (ob.t - self.last_opp_t) + 1
            near = [i for i in cand if cheb(i, self.last_opp) <= r]
            cand = near or cand or [i for i in range(SQ) if not BIT[i] & blk and i != ob.pos]
        out = []
        for _ in range(self.np):
            s = base.copy()
            s.pos[opp] = self.rng.choice(cand)
            if life == "pending":
                s.appear = self.rng.randint(max(ob.t, 3), 12)
            if life == "placed":
                if self.placer == me and self.my_cd:
                    s.bcd = self.my_cd
                else:
                    s.bcd = self.rng.randint(max(2, ob.t - s.btime), 5)
            out.append(s)
        return out

    # ---- belief: one turn of filtering (exact enumeration with the real rules)
    def _opp_dist(self, s):
        """Prior over the opponent's actions in world s: (actions, probabilities)."""
        opp = self.opp
        moves = legal_moves(s, opp)
        acts, w = list(moves), []
        free = FULL & ~blocked_mask(s)
        for q in moves:
            wt = 1.0 + (NEIGH[q] & free).bit_count()      # people prefer open squares
            if q == CENTRE and s.bstate == B_PRESENT:
                wt *= 3.0                                  # ...and go for the bomb
            w.append(wt)
        if can_place(s, opp):
            for c in (2, 3, 4, 5):
                acts.append(-c)
                w.append(0.15)
        tot = sum(w)
        return acts, [x / tot for x in w] if tot else []

    def _update(self, ob, deadline):
        """For every particle try EVERY opponent action, simulate the turn with the exact rules,
        keep the outcomes that match what I actually observed, weight by action likelihood."""
        pa = self.prev[1]
        key = ob.key()
        cand, wts = [], []
        for p in self.parts:
            acts, probs = self._opp_dist(p)
            for a, pr in zip(acts, probs):
                ns = p.copy()
                if self.me == 0:
                    step(ns, pa, a)
                else:
                    step(ns, a, pa)
                if not ns.done and make_obs(ns, self.me).key() == key:
                    cand.append(ns)
                    wts.append(pr)
        if not cand:
            self.info["rebuilds"] = self.info.get("rebuilds", 0) + 1
            new = self._rebuild(ob)
        else:
            new = self.rng.choices(cand, weights=wts, k=self.np)
        self.parts = new
        c = FULL
        for p in new:
            c &= p.trail
        self.cert = c

    # ---- decision: matrix game per sampled world
    def _decide(self, ob, deadline):
        me, opp = self.me, self.opp
        legal = self._legal(ob)
        if len(legal) <= 1:
            return legal[0] if legal else None
        worlds = list(self.parts)
        self.rng.shuffle(worlds)
        U = {a: 0.0 for a in legal}
        X = {a: 0.0 for a in legal}
        count = 0
        for W in worlds[: self.nw]:
            if count >= 3 and time.perf_counter() > deadline:
                break
            oacts = legal_actions(W, opp)
            if not oacts or any(a not in legal_actions(W, me) for a in legal):
                continue
            M = []
            for a in legal:
                row = []
                for b in oacts:
                    ns = W.copy()
                    if me == 0:
                        step(ns, a, b)
                    else:
                        step(ns, b, a)
                    row.append(evaluate(ns, me))
                M.append(row)
            x, y = solve_matrix(M)
            for i, a in enumerate(legal):
                U[a] += sum(v * w for v, w in zip(M[i], y))
                X[a] += x[i]
            count += 1
        self.info["worlds"] = count
        if count == 0:
            return None
        best = max(U.values())
        cands = [a for a in legal if U[a] >= best - 0.02 * count]
        weights = [X[a] / count + 0.02 for a in cands]
        return self.rng.choices(cands, weights=weights, k=1)[0]

    # ---- last resort: biggest reachable area
    def _fallback(self, ob, legal):
        moves = [a for a in legal if a >= 0]
        if not moves:
            return legal[0] if legal else 0
        view = VIEW[ob.pos]
        known = (self.cert & ~view) | ob.seen | self.obst
        free = ~known & FULL & ~BIT[ob.pos]
        if ob.opp is not None:
            free &= ~BIT[ob.opp]
        best, bs = moves[0], -1
        for m in moves:
            sc = flood(BIT[m], free | BIT[m]).bit_count()
            if sc > bs:
                best, bs = m, sc
        return best
