"""Simulator v2 as a Monte Carlo game: the rules of model2.py, sampled for thousands of games at once.

The DQN learns from this. tests/test_sim2.py checks every action's average result against the exact
solver. A step goes from one decision of the agent to the next (or to the end of the game).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from clutch.sim.model import M
from clutch.sim.model2 import (
    DEF2,
    DMAX,
    FORCED,
    HUNTS,
    MASKS,
    OFF2,
    PUTBACK,
    RUN_OUT,
    TIMEOUT,
    WAIT,
    ZONE_OF,
    Params2,
    compile_offense,
    shot_phase,
)

N_ACTIONS = len(OFF2) + len(DEF2)
DEFEND, FOUL, FOUL_WORST = (len(OFF2) + i for i in range(3))
STATE = ("t", "m", "p", "k", "fs", "fo", "ts", "to")


@dataclass
class States:
    """One array per state variable, plus the matchup each game belongs to."""
    mu: np.ndarray
    t: np.ndarray
    m: np.ndarray
    p: np.ndarray
    k: np.ndarray
    fs: np.ndarray
    fo: np.ndarray
    ts: np.ndarray
    to: np.ndarray

    def copy(self) -> States:
        return States(**{f: getattr(self, f).copy() for f in self.__dataclass_fields__})

    def take(self, i) -> States:
        return States(**{f: getattr(self, f)[i] for f in self.__dataclass_fields__})

    def put(self, i, other: States) -> None:
        for f in self.__dataclass_fields__:
            getattr(self, f)[i] = getattr(other, f)

    def __len__(self) -> int:
        return len(self.t)


def action_mask(s: States) -> np.ndarray:
    """[n, N_ACTIONS] legal actions."""
    ok = np.zeros((len(s), N_ACTIONS), bool)
    off = s.p == 0
    ok[:, : RUN_OUT] = off[:, None]
    ok[:, RUN_OUT] = off & (s.t < 24)
    ok[:, TIMEOUT] = off & (s.k == 0) & (s.ts > 0)
    ok[:, DEFEND] = ok[:, FOUL] = ~off
    ok[:, FOUL_WORST] = ~off & (s.fs == 0)
    return ok


class VecGame:
    """Batch simulator over a fixed set of matchups: self_sides[i] against opp_sides[i]."""

    def __init__(self, params: Params2, self_sides: np.ndarray, opp_sides: np.ndarray, seed: int = 0):
        self.p = params
        a, b = np.atleast_2d(self_sides), np.atleast_2d(opp_sides)
        self.n_matchups = len(a)
        x, y = compile_offense(params, a, b), compile_offense(params, b, a)
        # tables indexed [team with the ball, matchup, ...]
        for f in ("make", "foul", "oreb", "share", "late", "putback", "ft", "ft_fouled", "ft_worst",
                  "catch_worst", "tov"):
            setattr(self, f, np.stack([getattr(x, f), getattr(y, f)]).astype(np.float32))
        self.rng = np.random.default_rng(seed)
        c = lambda pmf: np.cumsum(pmf, -1) / np.sum(pmf, -1, keepdims=True)          # noqa: E731
        self.c_foul, self.c_inc, self.c_to = c(params.dur_foul), c(params.dur_inc), c(params.dur_to)
        self.c_hold, self.c_pb, self.c_dur = c(params.dur_hold_on), c(params.dur_putback), c(params.dur)
        self.c_policy = c(params.policy_off)

    # -- helpers ------------------------------------------------------------------------------
    def _draw(self, cum: np.ndarray, n: int) -> np.ndarray:
        return np.minimum(np.searchsorted(cum, self.rng.random(n), side="right"), len(cum) - 1)

    def _draw_rows(self, cum: np.ndarray) -> np.ndarray:
        """One draw per row of [n, options] cumulative weights (rows need not sum to 1)."""
        u = self.rng.random(len(cum))[:, None] * cum[:, -1:]
        return np.minimum((cum <= u).sum(1), cum.shape[1] - 1)

    @staticmethod
    def _score(s: States, i, pts) -> None:
        s.m[i] = np.clip(s.m[i] + np.where(s.p[i] == 0, pts, -pts), -M, M)

    @staticmethod
    def _flip(s: States, i) -> None:
        s.p[i], s.k[i] = 1 - s.p[i], 0

    @staticmethod
    def _use_foul(s: States, i) -> None:
        d = s.p[i]                                      # the defense uses its foul to give
        s.fo[i] = np.where(d == 0, 0, s.fo[i])
        s.fs[i] = np.where(d == 1, 0, s.fs[i])

    def _free_throws(self, s: States, i, n, pct) -> np.ndarray:
        """n free throws each for games i. Returns the games where the offense rebounded a last miss."""
        hit = self.rng.random((len(i), 3)) < pct[:, None]
        hit &= np.arange(3)[None] < n[:, None]
        self._score(s, i, hit.sum(1))
        last = hit[np.arange(len(i)), n - 1]
        self._flip(s, i[last])
        miss = i[~last]
        s.t[miss] = np.maximum(s.t[miss] - 1, 0)
        reb = self.rng.random(len(miss)) < self.p.oreb_ft
        self._flip(s, miss[~reb])
        s.k[miss[reb]] = 0
        return miss[reb]

    def _shots(self, s: States, i, j, phase, k) -> np.ndarray:
        """A shot of type j by the team with the ball, at the current clock. Returns the offensive
        rebounds."""
        mu, p = s.mu[i], s.p[i]
        m_off = np.where(p == 0, s.m[i], -s.m[i])
        need = ((m_off == -3) & (s.t[i] <= 24)).astype(int)
        z, who, v = ZONE_OF[j], j % 2, np.where(j < 4, 2, 3)
        ft = self.ft[p, mu, who]
        r = self.rng.random((len(i), 3))
        fouled = r[:, 0] < self.foul[p, mu, phase, k, need, j]
        a = i[fouled]
        self._use_foul(s, a)
        reb = [self._free_throws(s, a, v[fouled], ft[fouled])]
        made = ~fouled & (r[:, 1] < self.make[p, mu, phase, k, need, j])
        self._score(s, i[made], v[made])
        bonus = made & (r[:, 2] < self.p.and1[z])
        self._flip(s, i[made & ~bonus])
        a = i[bonus]
        self._use_foul(s, a)
        reb.append(self._free_throws(s, a, np.ones(len(a), int), ft[bonus]))
        miss = ~fouled & ~made
        a = i[miss]
        s.t[a] = np.maximum(s.t[a] - 1, 0)
        got = r[miss, 2] < self.oreb[p[miss], mu[miss], z[miss]]
        self._flip(s, a[~got])
        s.k[a[got]] = 0
        reb.append(a[got])
        return np.concatenate(reb)

    def _resolve(self, s: States, i, j, phase, k) -> None:
        """Shots, then putbacks until a possession ends or the offense resets."""
        reb = self._shots(s, i, j, phase, k)
        while len(reb):
            reb = reb[s.t[reb] > 0]
            m_off = np.where(s.p[reb] == 0, s.m[reb], -s.m[reb])
            i = reb[self.rng.random(len(reb)) < self.p.p_putback[np.sign(m_off) + 1]]
            if not len(i):
                break
            s.t[i] = np.maximum(s.t[i] - self._draw(self.c_pb, len(i)), 0)
            j = self._draw_rows(self.putback[s.p[i], s.mu[i]].cumsum(1))
            reb = self._shots(s, i, j, np.full(len(i), PUTBACK), np.zeros(len(i), int))

    def _take_foul(self, s: States, i, worst) -> None:
        """An intentional (or incidental) foul before a shot, at the current clock."""
        fd = np.where(s.p[i] == 0, s.fo[i], s.fs[i])
        a = i[fd == 1]                                  # a foul to give: the offense keeps the ball
        self._use_foul(s, a)
        s.k[a] = 0
        a, w = i[fd == 0], worst[fd == 0]
        pct = np.where(w, self.ft_worst[s.p[a], s.mu[a]], self.ft_fouled[s.p[a], s.mu[a]])
        reb = self._free_throws(s, a, np.full(len(a), 2), pct)
        self._putbacks(s, reb)

    def _putbacks(self, s: States, reb) -> None:
        reb = reb[s.t[reb] > 0]
        m_off = np.where(s.p[reb] == 0, s.m[reb], -s.m[reb])
        i = reb[self.rng.random(len(reb)) < self.p.p_putback[np.sign(m_off) + 1]]
        if len(i):
            s.t[i] = np.maximum(s.t[i] - self._draw(self.c_pb, len(i)), 0)
            j = self._draw_rows(self.putback[s.p[i], s.mu[i]].cumsum(1))
            self._resolve(s, i, j, np.full(len(i), PUTBACK), np.zeros(len(i), int))

    # -- one decision ----------------------------------------------------------------------------
    def coach_action(self, s: States) -> np.ndarray:
        """What a typical coach would do in the agent's seat (including calling timeouts)."""
        n = len(s)
        off = s.p == 0
        a = self._draw_rows(self.c_policy[s.t, s.m + M])
        act = np.array([OFF2.index(x) for x in ("shoot2", "shoot3", "hold2", "hold3", "run_out")])[a]
        call = (s.k == 0) & (self.rng.random(n) < self.p.p_timeout[s.t, np.sign(s.m) + 1, s.ts])
        act = np.where(call, TIMEOUT, act)
        foul = self.rng.random(n) < self.p.policy_def[s.t, M - s.m, s.fs]
        return np.where(off, act, np.where(foul, FOUL, DEFEND))

    def step(self, s: States, action: np.ndarray, coach_clock: np.ndarray | None = None):
        """Play one decision in every game. Returns (next states, done, reward). coach_clock marks games
        whose agent plays the coaches' own possessions (shoot2 / shoot3 with observed timing)."""
        s, prm, rng = s.copy(), self.p, self.rng
        n = len(s)
        coach_clock = np.zeros(n, bool) if coach_clock is None else coach_clock
        live = np.ones(n, bool)

        def pop(mask) -> np.ndarray:
            i = np.flatnonzero(live & mask)
            live[i] = False
            return i

        # timeouts cost no time
        i = pop((s.p == 0) & (action == TIMEOUT))
        s.k[i], s.ts[i] = 1, s.ts[i] - 1
        i = pop((s.p == 1) & (s.k == 0)
                & (rng.random(n) < prm.p_timeout[s.t, np.sign(-s.m) + 1, s.to]))
        s.k[i], s.to[i] = 1, s.to[i] - 1

        # fouls on purpose
        m_off = np.where(s.p == 0, s.m, -s.m)
        opp_fouls = rng.random(n) < prm.policy_def[s.t, m_off + M, s.fo]
        i = pop(np.where(s.p == 0, opp_fouls, action == FOUL))
        s.t[i] = np.maximum(s.t[i] - self._draw(self.c_foul, len(i)), 0)
        self._take_foul(s, i, np.zeros(len(i), bool))
        self._foul_worst(s, pop((s.p == 1) & (action == FOUL_WORST)))

        # a foul nobody planned, when the defense has none to give
        fd = np.where(s.p == 0, s.fo, s.fs)
        i = pop((fd == 0) & (rng.random(n) < prm.p_inc[s.t, m_off + M]))
        s.t[i] = np.maximum(s.t[i] - self._draw(self.c_inc, len(i)), 0)
        self._take_foul(s, i, np.zeros(len(i), bool))

        # the opponent's choice follows the coach policy
        act = np.where(s.p == 1, 0, action)
        i = np.flatnonzero(live & (s.p == 1))
        names = np.array([1, 2, 9, 10, RUN_OUT])        # shoot2, shoot3, hold2, hold3, run_out
        act[i] = names[self._draw_rows(self.c_policy[s.t[i], m_off[i] + M])]
        own_clock = (s.p == 1) | coach_clock
        s.t[pop(act == RUN_OUT)] = 0
        i = pop((act >= len(HUNTS)) | (own_clock & np.isin(act, (1, 2))))
        self._coach_like(s, i, act[i])
        i = pop(np.ones(n, bool))
        self._hunt(s, i, act[i])

        done = s.t <= 0
        reward = np.where(done, np.where(s.m > 0, 1.0, np.where(s.m < 0, 0.0, prm.ot_win)), 0.0)
        return s, done, reward.astype(np.float32)

    def _coach_like(self, s: States, i, act) -> None:
        """shoot2 / shoot3 with the coaches' timing, and all holds."""
        if not len(i):
            return
        prm, rng = self.p, self.rng
        t, p, mu, k = s.t[i], s.p[i], s.mu[i], s.k[i]
        off = t < 24
        m_off = np.where(p == 0, s.m[i], -s.m[i])
        pt = 1 / (1 + np.exp(-(prm.p_to[off.astype(int), m_off + M] + self.tov[p, mu])))
        turn = rng.random(len(i)) < pt
        a = i[turn]
        s.t[a] = np.maximum(s.t[a] - self._draw(self.c_to, len(a)), 0)
        self._flip(s, a)
        none = ~turn & (rng.random(len(i)) < prm.noshot[k, t])
        s.t[i[none]] = 0
        go = ~turn & ~none
        i, act, t, p, mu, k, off = (x[go] for x in (i, act, t, p, mu, k, off))
        hold = act >= len(HUNTS)
        three = np.isin(act, (2, 10, 12)).astype(int)
        d = self._draw_rows(self.c_dur[three, off.astype(int), k])
        d = np.where(hold & ~off, self._draw(self.c_hold, len(i)), d)
        u = np.arange(len(prm.hold_off_u))
        late = (prm.hold_off_u * (u < t[:, None])).cumsum(1)
        d = np.where(hold & off, t - self._draw_rows(late), d)
        d = np.minimum(d, t)
        w = np.where(hold[:, None], self.late[p, mu], self.share[p, mu]) * MASKS[
            np.where(hold, act, 1 + three)]
        j = self._draw_rows(w.cumsum(1))
        s.t[i] = t - d
        self._resolve(s, i, j, shot_phase(t, d, k), k)

    def _hunt(self, s: States, i, act) -> None:
        """The agent's hunts: looks arrive second by second."""
        if not len(i):
            return
        prm, rng = self.p, self.rng
        t, mu, k = s.t[i], s.mu[i], s.k[i]
        share = self.share[0, mu] * MASKS[act]
        two, three = share[:, :4].sum(1), share[:, 4:].sum(1)
        h = np.where((act == 0)[:, None, None], prm.look[k], prm.hunt[k, (t >= 14).astype(int)])
        r2, r3 = h[:, 0] * two[:, None], h[:, 1] * three[:, None]            # [n, d]
        rt = h[:, 2] * np.exp(self.tov[0, mu])[:, None]
        alive = np.cumprod(1 - r2 - r3 - rt, axis=1)
        u = rng.random(len(i))
        d = (alive > u[:, None]).sum(1)                                      # first second something happens
        limit = np.minimum(t, DMAX)
        forced = d >= limit
        d = np.where(forced, limit, d)
        # what happened in that second
        row = np.arange(len(i))
        a, b, c = r2[row, d], r3[row, d], rt[row, d]
        x = rng.random(len(i)) * (a + b + c)
        turn = ~forced & (x >= a + b)
        take3 = ~forced & (x >= a) & (x < a + b)
        lost = np.minimum(prm.noshot[k, t] / np.maximum(alive[row, limit - 1], 1e-9), 1.0)
        none = forced & (t < 24) & (rng.random(len(i)) < lost)
        s.t[i] = t - d
        s.t[i[none]] = 0
        self._flip(s, i[turn])
        w = np.where(forced[:, None], self.late[0, mu] * FORCED[act],
                     share * np.where(take3[:, None], np.arange(8) >= 4, np.arange(8) < 4))
        j = self._draw_rows(w.cumsum(1))
        go = ~turn & ~none
        self._resolve(s, i[go], j[go], shot_phase(t, d, k)[go], k[go])

    def _foul_worst(self, s: States, i) -> None:
        """Wait up to WAIT seconds for the worst free-throw shooter to touch it; the offense may shoot."""
        if not len(i):
            return
        prm, rng = self.p, self.rng
        t, mu, k = s.t[i], s.mu[i], s.k[i]
        attack = s.m[i] >= 0
        c = self.catch_worst[1, mu]
        share = self.share[1, mu]                                            # sums to 1 within 2s and 3s
        r = (prm.look[k, 0, 1: WAIT + 1] + prm.look[k, 1, 1: WAIT + 1]) * attack[:, None] * (1 - c)[:, None]
        alive = np.cumprod(1 - c[:, None] - r, axis=1)
        d = (alive > rng.random(len(i))[:, None]).sum(1) + 1
        never = d > WAIT
        d = np.minimum(d, WAIT)
        row = np.arange(len(i))
        catch = ~never & (rng.random(len(i)) * (c + r[row, d - 1]) < c)
        shoot = ~never & ~catch
        late = shoot & (d > t)                                               # the clock ran out first
        s.t[i] = np.maximum(t - d, 0)
        a = i[catch | never]
        self._take_foul(s, a, catch[catch | never])
        go = shoot & ~late
        w3 = prm.look[k, 1, d] / np.maximum(prm.look[k, 0, d] + prm.look[k, 1, d], 1e-9)
        w = share * np.where(np.arange(8) >= 4, w3[:, None], 1 - w3[:, None])
        j = self._draw_rows(w.cumsum(1))
        self._resolve(s, i[go], j[go], shot_phase(t, np.minimum(d, t), k)[go], k[go])

    # -- starting states --------------------------------------------------------------------------
    def random_states(self, n: int) -> States:
        """Exploring starts: every part of the state space, late and close games more often."""
        r = self.rng
        t = np.where(r.random(n) < 0.5, r.integers(1, 31, n), r.integers(1, 121, n))
        m = np.clip(np.round(r.normal(0, 4.0, n)), -M, M).astype(int)
        p = r.integers(0, 2, n)
        k = (r.random(n) < 0.12).astype(int)
        return States(mu=r.integers(0, self.n_matchups, n), t=t, m=m, p=p, k=k, fs=r.integers(0, 2, n),
                      fo=r.integers(0, 2, n), ts=r.integers(0, 3, n), to=r.integers(0, 3, n))
