"""
isolation_sim.py - exact rules engine for AgentWars "Isolation Arena" (from the PDF).

Board 9x9 stored as bitboards (bit i = row*9 + col). Both players move simultaneously.

ACTIONS (ints)
    0..80    move to that square index
    -2..-5   place the bomb here with that countdown (only when you own a usable bomb)

ORDER OF EVENTS (PDF page 6), implemented by begin_turn() + step():
    Start  : bomb appears if due and centre unoccupied; players with no normal move lose
    Choose / Move : same target square -> nobody moves, square becomes a trail
    Place  : placing player stays, countdown starts
    Blast  : if due, 3x3 area cleared of trails, players inside are eliminated
"""
import random
import time

N = 9
SQ = N * N
FULL = (1 << SQ) - 1


def idx(r, c):
    return r * N + c


BIT = [1 << i for i in range(SQ)]
CENTRE = idx(4, 4)
_c0 = _c8 = 0
for _r in range(N):
    _c0 |= BIT[idx(_r, 0)]
    _c8 |= BIT[idx(_r, N - 1)]
NOT_C0 = FULL & ~_c0
NOT_C8 = FULL & ~_c8


def nbr_mask(m):
    """All squares adjacent (8 directions) to any square set in m."""
    w = m & NOT_C0
    e = m & NOT_C8
    return ((w >> 1) | (e << 1) | (m >> 9) | (m << 9) |
            (w >> 10) | (e >> 8) | (w << 8) | (e << 10)) & FULL


def bits(m):
    while m:
        lb = m & -m
        yield lb.bit_length() - 1
        m ^= lb


NEIGH = [nbr_mask(BIT[i]) for i in range(SQ)]
ZONE = [NEIGH[i] | BIT[i] for i in range(SQ)]      # blast area: square + 8 neighbours


def _view(i):
    r, c = divmod(i, N)
    m = 0
    for rr in range(max(0, r - 2), min(N, r + 3)):
        for cc in range(max(0, c - 2), min(N, c + 3)):
            m |= BIT[idx(rr, cc)]
    return m


VIEW = [_view(i) for i in range(SQ)]                # 5x5 window, clipped to the board

B_PENDING, B_PRESENT, B_OWNED, B_PLACED, B_GONE = range(5)


class State:
    """Complete true state at the START of turn t (after begin_turn)."""
    __slots__ = ("t", "pos", "obst", "trail", "bstate", "appear", "owner", "got",
                 "bsq", "btime", "bcd", "done", "winner")

    def __init__(self):
        self.t = 1
        self.pos = [0, 0]
        self.obst = 0
        self.trail = 0
        self.bstate = B_PENDING
        self.appear = 99
        self.owner = -1
        self.got = -1
        self.bsq = -1
        self.btime = -1
        self.bcd = 0
        self.done = False
        self.winner = -1          # 0 / 1, or -1 for a draw (valid when done)

    def copy(self):
        s = State.__new__(State)
        s.t = self.t
        s.pos = [self.pos[0], self.pos[1]]
        s.obst = self.obst
        s.trail = self.trail
        s.bstate = self.bstate
        s.appear = self.appear
        s.owner = self.owner
        s.got = self.got
        s.bsq = self.bsq
        s.btime = self.btime
        s.bcd = self.bcd
        s.done = self.done
        s.winner = self.winner
        return s


def blocked_mask(s):
    m = s.obst | s.trail
    if s.bstate == B_PLACED:
        m |= BIT[s.bsq]
    return m


def legal_moves(s, i):
    """Squares player i may move to (the PDF's movement rules)."""
    free = NEIGH[s.pos[i]] & ~blocked_mask(s) & ~BIT[s.pos[1 - i]]
    return list(bits(free))


def can_place(s, i):
    return s.bstate == B_OWNED and s.owner == i and s.got < s.t


def legal_actions(s, i):
    acts = legal_moves(s, i)
    if can_place(s, i):
        acts += [-2, -3, -4, -5]
    return acts


def begin_turn(s):
    """START phase of a turn: bomb appearance, then the 'no normal move' check."""
    if s.bstate == B_PENDING:
        if s.t > 12:
            s.bstate = B_GONE
        elif s.t >= s.appear and CENTRE != s.pos[0] and CENTRE != s.pos[1]:
            s.trail &= ~BIT[CENTRE]
            s.bstate = B_PRESENT
    m0 = bool(legal_moves(s, 0))
    m1 = bool(legal_moves(s, 1))
    if not m0 or not m1:
        s.done = True
        s.winner = -1 if (not m0 and not m1) else (1 if not m0 else 0)


def step(s, a0, a1):
    """Resolve one turn in place (Move -> Place -> Blast), then start the next turn."""
    acts = (a0, a1)
    pos = s.pos
    tgt = [a if a >= 0 else None for a in acts]
    if tgt[0] is not None and tgt[0] == tgt[1]:             # same empty square: nobody moves
        s.trail |= BIT[tgt[0]]
        if tgt[0] == CENTRE and s.bstate == B_PRESENT:
            s.bstate = B_GONE                               # pickup destroyed
    else:
        old = (pos[0], pos[1])
        for i in (0, 1):
            if tgt[i] is not None:
                s.trail |= BIT[old[i]]                      # square you leave becomes a trail
                pos[i] = tgt[i]
        for i in (0, 1):
            if tgt[i] == CENTRE and s.bstate == B_PRESENT:  # collect the bomb pickup
                s.bstate = B_OWNED
                s.owner = i
                s.got = s.t
    for i in (0, 1):                                        # place the bomb (stay put)
        if acts[i] < 0:
            s.bstate = B_PLACED
            s.bsq = pos[i]
            s.btime = s.t
            s.bcd = -acts[i]
    if s.bstate == B_PLACED and s.t == s.btime + s.bcd:     # blast after movement
        z = ZONE[s.bsq]
        s.trail &= ~z
        d0 = bool(BIT[pos[0]] & z)
        d1 = bool(BIT[pos[1]] & z)
        s.bstate = B_GONE
        s.bsq = -1
        if d0 or d1:
            s.done = True
            s.winner = -1 if (d0 and d1) else (1 if d0 else 0)
    s.t += 1
    if not s.done:
        begin_turn(s)


# ---------------------------------------------------------------- observations
class Obs:
    """What one agent sees at the start of a turn (PDF page 3)."""
    __slots__ = ("t", "me", "pos", "opp", "seen", "pickup", "placed", "owns", "can_bomb")

    def key(self):
        return (self.t, self.pos, self.opp, self.seen, self.pickup, self.placed,
                self.owns, self.can_bomb)


def make_obs(s, me):
    p, o = s.pos[me], s.pos[1 - me]
    view = VIEW[p]
    ob = Obs()
    ob.t = s.t
    ob.me = me
    ob.pos = p
    ob.opp = o if BIT[o] & view else None                   # opponent only if inside 5x5
    ob.seen = s.trail & view                                # trails only inside 5x5
    ob.pickup = s.bstate == B_PRESENT                       # visible everywhere
    ob.placed = (s.bsq, s.btime) if s.bstate == B_PLACED else None
    ob.owns = s.bstate == B_OWNED and s.owner == me
    ob.can_bomb = ob.owns and s.got < s.t
    return ob


# ---------------------------------------------------------------- setup + match runner
def new_game(rng, pairs=None):
    """Symmetric layout: starts two squares apart around the centre, 1-3 mirrored obstacle pairs."""
    s = State()
    s.pos = [idx(4, 3), idx(4, 5)]
    forbidden = {CENTRE, s.pos[0], s.pos[1]}
    pairs = pairs if pairs is not None else rng.choice([1, 2, 3])
    obst, done = 0, 0
    while done < pairs:
        i = rng.randrange(SQ)
        j = SQ - 1 - i
        if i in forbidden or j in forbidden or BIT[i] & obst:
            continue
        obst |= BIT[i] | BIT[j]
        done += 1
    s.obst = obst
    s.appear = rng.randint(3, 12)
    begin_turn(s)
    return s


def is_legal(s, i, a):
    if a >= 0:
        return a in legal_moves(s, i)
    return can_place(s, i) and a in (-2, -3, -4, -5)


def play(bot0, bot1, rng, max_turns=300, limit=None):
    """Run one game. Returns dict(winner=0|1|-1, turns, illegal=[..], max_time=[..], state)."""
    s = new_game(rng)
    bots = (bot0, bot1)
    for i, b in enumerate(bots):
        b.reset(i, s.obst, s.pos[i], s.pos[1 - i])
    illegal = [False, False]
    worst = [0.0, 0.0]
    over = [0, 0]
    while not s.done and s.t <= max_turns:
        acts = []
        for i in (0, 1):
            t0 = time.perf_counter()
            a = bots[i].act(make_obs(s, i))
            dt = time.perf_counter() - t0
            worst[i] = max(worst[i], dt)
            if limit is not None and dt > limit:
                over[i] += 1
            acts.append(a)
        bad = [not is_legal(s, i, acts[i]) for i in (0, 1)]
        if any(bad):
            illegal = bad
            s.done = True
            s.winner = -1 if all(bad) else (1 if bad[0] else 0)
            break
        step(s, acts[0], acts[1])
    return {"winner": s.winner if s.done else -1, "turns": s.t, "illegal": illegal,
            "max_time": worst, "over": over, "state": s}


# ---------------------------------------------------------------- baseline bots
def flood(seed, free):
    m = seed & free
    while True:
        n = (m | nbr_mask(m)) & free
        if n == m:
            return m
        m = n


class RandomBot:
    name = "random"

    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    def reset(self, me, obst, my_start, opp_start):
        self.obst = obst

    def act(self, ob):
        known = self.obst | ob.seen
        if ob.placed:
            known |= BIT[ob.placed[0]]
        opp = BIT[ob.opp] if ob.opp is not None else 0
        moves = list(bits(NEIGH[ob.pos] & ~known & ~opp))
        return self.rng.choice(moves) if moves else 0


class FloodBot:
    """Typical 'good' hand-written bot: remembers trails it saw, picks the move that leaves
    the biggest reachable area, never uses the bomb."""
    name = "flood"

    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    def reset(self, me, obst, my_start, opp_start):
        self.obst = obst
        self.known = 0

    def act(self, ob):
        view = VIEW[ob.pos]
        self.known = (self.known & ~view) | ob.seen
        blocked = self.obst | self.known
        if ob.placed:
            blocked |= BIT[ob.placed[0]]
        opp = BIT[ob.opp] if ob.opp is not None else 0
        moves = list(bits(NEIGH[ob.pos] & ~blocked & ~opp))
        if not moves:
            return 0
        free = ~blocked & ~BIT[ob.pos] & ~opp & FULL
        best, bs = [], -1
        for m in moves:
            area = flood(BIT[m], free & ~BIT[m] | BIT[m]).bit_count()
            sc = area * 10 + (NEIGH[m] & free).bit_count()
            if sc > bs:
                best, bs = [m], sc
            elif sc == bs:
                best.append(m)
        return self.rng.choice(best)
