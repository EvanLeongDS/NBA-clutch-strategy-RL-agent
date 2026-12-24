"""Simulator v2 as a Monte Carlo game: the rules of model2.py, sampled for thousands of games at once.

The DQN learns from this. tests/test_sim2.py checks every action's average result against the exact
solver. A step goes from one decision of the agent to the next (or to the end of the game).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from clutch.sim.model import _CELL, CHASE_OFF, CHASE_T, FOUL_T, HOLD_T, PACE_T, M
from clutch.sim.model2 import (
    B5_24,
    CHASE,
    COACH_ACTIONS,
    DEF2,
    DMAX,
    FORCED,
    GT24,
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
    score_shift,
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
        self.c_shot = c(params.policy_off[..., :4] + 1e-12)        # the shot a team that is not ahead wants
        self.c_reb, self.c_reset = c(params.dur_reb), c(params.dur_reset)
        self.c_reset_event = np.cumsum(params.reset, -1)

    # -- helpers ------------------------------------------------------------------------------
    def _draw(self, cum: np.ndarray, n: int) -> np.ndarray:
        return np.minimum(np.searchsorted(cum, self.rng.random(n), side="right"), len(cum) - 1)

    def _draw_rows(self, cum: np.ndarray) -> np.ndarray:
        """One draw per row of [n, options] cumulative weights (rows need not sum to 1)."""
        u = self.rng.random(len(cum))[:, None] * cum[:, -1:]
        return np.minimum((cum <= u).sum(1), cum.shape[1] - 1)

    @staticmethod
    def _off_margin(s: States, i) -> np.ndarray:
        return np.where(s.p[i] == 0, s.m[i], -s.m[i])

    @staticmethod
    def _pick(p: np.ndarray, u: np.ndarray) -> np.ndarray:
        """First option whose running total passes u ([n, options] probabilities; past the end = none)."""
        return (p.cumsum(1) <= u[:, None]).sum(1)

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
        mu, p, m_off, t = s.mu[i], s.p[i], self._off_margin(s, i), s.t[i]
        z, who, v = ZONE_OF[j], j % 2, np.where(j < 4, 2, 3)
        ft = self.ft[p, mu, who]
        r = self.rng.random((len(i), 3))
        chance = lambda x: 1 / (1 + np.exp(-(                                          # noqa: E731
            getattr(self, x)[p, mu, phase, k, j] + score_shift(self.p, m_off, t, phase, j >= 4, x))))
        fouled = r[:, 0] < chance("foul")
        a = i[fouled]
        self._use_foul(s, a)
        reb = [self._free_throws(s, a, v[fouled], ft[fouled])]
        made = ~fouled & (r[:, 1] < chance("make"))
        self._score(s, i[made], v[made])
        bonus = made & (r[:, 2] < self.p.and1[z])
        self._flip(s, i[made & ~bonus])
        a = i[bonus]
        self._use_foul(s, a)
        reb.append(self._free_throws(s, a, np.ones(len(a), int), ft[bonus]))
        miss = ~fouled & ~made
        a = i[miss]
        got = r[miss, 2] < self.oreb[p[miss], mu[miss], z[miss]]
        s.t[a] = np.maximum(s.t[a] - self._draw_rows(self.c_reb[1 - got.astype(int)]), 0)
        self._flip(s, a[~got])
        s.k[a[got]] = 0
        reb.append(a[got])
        return np.concatenate(reb)

    def _resolve(self, s: States, i, j, phase, k) -> None:
        """A shot, then whatever follows offensive rebounds."""
        self._second_chances(s, self._shots(s, i, j, phase, k))

    def _second_chances(self, s: States, reb) -> None:
        """After offensive rebounds: a putback, a quick reset (24+ s left), or a new choice, until every
        possession is over or the offense has to choose again."""
        while len(reb):
            reb = reb[s.t[reb] > 0]
            side = np.sign(self._off_margin(s, reb)) + 1
            tip = self.rng.random(len(reb)) < self.p.p_putback[side]
            i, more = reb[tip], []
            if len(i):
                s.t[i] = np.maximum(s.t[i] - self._draw(self.c_pb, len(i)), 0)
                j = self._draw_rows(self.putback[s.p[i], s.mu[i]].cumsum(1))
                more.append(self._shots(s, i, j, np.full(len(i), PUTBACK), np.zeros(len(i), int)))
            again = ~tip & (s.t[reb] >= CHASE_OFF)
            i, side = reb[again], side[again]
            if len(i):
                s.t[i] -= self._draw_rows(self.c_reset[side])
                event = self._draw_rows(self.c_reset_event[side])              # 2, 3, turnover, foul
                self._flip(s, i[event == 2])
                more.append(self._take_foul(s, i[event == 3], np.zeros((event == 3).sum(), bool)))
                shot = event < 2
                i, three = i[shot], event[shot] == 1
                cell = _CELL[self._off_margin(s, i) + M]
                w = self.share[s.p[i], s.mu[i], cell] * ((np.arange(8) >= 4) == three[:, None])
                phase = np.where(s.t[i] > 24, GT24, B5_24)
                more.append(self._shots(s, i, self._draw_rows(w.cumsum(1)), phase, np.zeros(len(i), int)))
            reb = np.concatenate(more) if more else reb[:0]

    def _take_foul(self, s: States, i, worst) -> np.ndarray:
        """A foul before a shot, at the current clock. Returns the games where the offense rebounded the
        last free throw."""
        fd = np.where(s.p[i] == 0, s.fo[i], s.fs[i])
        a = i[fd == 1]                                  # a foul to give: the offense keeps the ball
        self._use_foul(s, a)
        s.k[a] = 0
        a, w = i[fd == 0], worst[fd == 0]
        pct = np.where(w, self.ft_worst[s.p[a], s.mu[a]], self.ft_fouled[s.p[a], s.mu[a]])
        return self._free_throws(s, a, np.full(len(a), 2), pct)

    def _foul(self, s: States, i, worst) -> None:
        self._second_chances(s, self._take_foul(s, i, worst))

    def _layup(self, s: States, i) -> None:
        """A chased leader's layup, at the current clock."""
        w = self.share[s.p[i], s.mu[i], 4] * (np.arange(8) < 2)
        self._resolve(s, i, self._draw_rows(w.cumsum(1)), np.full(len(i), CHASE), np.zeros(len(i), int))

    def _go_after(self, s: States, i) -> None:
        """The defense fouls on purpose. Against a leader that is a chase: a foul, a steal or a layup."""
        lead = self._off_margin(s, i) > 0
        self._foul_first(s, i[~lead])
        i = i[lead]
        t = s.t[i]
        h = self.p.chase[np.searchsorted(CHASE_T, t), (self._off_margin(s, i) >= 4).astype(int)]
        d, event = self._race(h, t, always=True)
        s.t[i] = np.maximum(t - d, 0)
        self._foul(s, i[event == 0], np.zeros((event == 0).sum(), bool))
        self._flip(s, i[event == 1])
        self._layup(s, i[event == 2])

    def _foul_first(self, s: States, i) -> None:
        """A deliberate foul against a team that is tied or behind has to come before its shot."""
        if not len(i):
            return
        t, k = s.t[i], s.k[i]
        foul = np.minimum(self._draw_rows(self.c_foul[np.searchsorted(FOUL_T, t)]), t)
        act = COACH_ACTIONS[self._draw_rows(self.c_shot[t, self._off_margin(s, i) + M])]
        d, j = self._shot_plan(s, i, act)
        u = self.rng.random((len(i), 2))
        shoots = (u[:, 0] >= self.p.noshot[k, t]) & ((d < foul) | (d == foul) & (u[:, 1] < 0.5))
        s.t[i] = t - np.where(shoots, d, foul)
        a = i[~shoots]
        self._foul(s, a, np.zeros(len(a), bool))
        self._resolve(s, i[shoots], j[shoots], shot_phase(t, d, k)[shoots], k[shoots])

    def _race(self, h: np.ndarray, t: np.ndarray, always: bool):
        """h [n, event, d] chances per second: when the first event comes and which (3 = none by the buzzer).
        always: whatever outlasts the table is event 0."""
        u = self.rng.random((len(h), 2))
        total = h.sum(1)
        total[:, 0] = 0.0
        alive = np.cumprod(1 - total, axis=1)
        d = (alive > u[:, :1]).sum(1)                                          # first second it happens
        last = h.shape[2] - 1
        late = d > last
        d = np.where(late, last, d)
        now = h[np.arange(len(h)), :, d]
        event = self._pick(now / np.maximum(now.sum(1, keepdims=True), 1e-12), u[:, 1])
        event = np.minimum(event, h.shape[1] - 1)
        event = np.where(late, 0 if always else 3, event)
        over = d > t
        return np.where(over, t, d), np.where(over | (late & (t < last)), 3, event)

    # -- one decision ----------------------------------------------------------------------------
    def coach_action(self, s: States) -> np.ndarray:
        """What a typical coach would do in the agent's seat (including calling timeouts)."""
        n = len(s)
        off = s.p == 0
        a = self._draw_rows(self.c_policy[s.t, s.m + M])
        act = COACH_ACTIONS[a]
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
        self._go_after(s, pop(np.where(s.p == 0, opp_fouls, action == FOUL)))
        self._foul_worst(s, pop((s.p == 1) & (action == FOUL_WORST)))

        # a foul nobody planned, when the defense has none to give
        fd = np.where(s.p == 0, s.fo, s.fs)
        i = pop((fd == 0) & (rng.random(n) < prm.p_inc[s.t, m_off + M]))
        s.t[i] = np.maximum(s.t[i] - self._draw(self.c_inc, len(i)), 0)
        self._foul(s, i, np.zeros(len(i), bool))

        # the opponent's choice follows the coach policy
        act = np.where(s.p == 1, 0, action)
        i = np.flatnonzero(live & (s.p == 1))
        act[i] = COACH_ACTIONS[self._draw_rows(self.c_policy[s.t[i], m_off[i] + M])]
        own_clock = (s.p == 1) | coach_clock
        i = pop(act == RUN_OUT)                         # a leader may still lose the ball
        d = rng.geometric(prm.stay_to, len(i))
        lost = (m_off[i] > 0) & (d <= s.t[i])
        s.t[i] = np.where(lost, s.t[i] - d, 0)
        self._flip(s, i[lost])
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
        off = t < CHASE_OFF
        m_off = self._off_margin(s, i)
        pt = 1 / (1 + np.exp(-(prm.p_to[off.astype(int), m_off + M] + self.tov[p, mu])))
        turn = rng.random(len(i)) < pt
        a = i[turn]
        s.t[a] = np.maximum(s.t[a] - self._draw_rows(self.c_to[off[turn].astype(int)]), 0)
        self._flip(s, a)
        none = ~turn & (rng.random(len(i)) < prm.noshot[k, t])
        s.t[i[none]] = 0
        go = ~turn & ~none
        i, act, t, k = (x[go] for x in (i, act, t, k))
        d, j = self._shot_plan(s, i, act)
        s.t[i] = t - d
        self._resolve(s, i, j, shot_phase(t, d, k), k)

    def _shot_plan(self, s: States, i, act) -> tuple[np.ndarray, np.ndarray]:
        """When (seconds from now) and what the coaches' own possessions shoot."""
        prm = self.p
        t, p, mu, k = s.t[i], s.p[i], s.mu[i], s.k[i]
        off, cell = t < CHASE_OFF, _CELL[self._off_margin(s, i) + M]
        hold = act >= len(HUNTS)
        three = np.isin(act, (2, 10, 12)).astype(int)
        d = self._draw_rows(self.c_dur[three, k, np.searchsorted(PACE_T, t), cell])
        kind = np.where(t > HOLD_T, 0, np.where(cell > 3, 2, 1))
        d = np.where(hold & ~off, self._draw_rows(self.c_hold[kind]), d)
        u = np.arange(len(prm.hold_off_u))
        late = (prm.hold_off_u * (u < t[:, None])).cumsum(1)
        d = np.where(hold & off, t - self._draw_rows(late), d)
        d = np.minimum(d, t)
        w = np.where(hold[:, None], self.late[p, mu, cell], self.share[p, mu, cell]) * MASKS[
            np.where(hold, act, 1 + three)]
        return d, self._draw_rows(w.cumsum(1))

    def _hunt(self, s: States, i, act) -> None:
        """The agent's hunts: looks arrive second by second."""
        if not len(i):
            return
        prm, rng = self.p, self.rng
        t, mu, k = s.t[i], s.mu[i], s.k[i]
        cell = _CELL[s.m[i] + M]
        share = self.share[0, mu, cell] * MASKS[act]
        two, three = share[:, :4].sum(1), share[:, 4:].sum(1)
        h = np.where((act == 0)[:, None, None], prm.look[(cell > 1).astype(int), k],
                     prm.hunt[k, (t >= 14).astype(int)])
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
        w = np.where(forced[:, None], self.late[0, mu, cell] * FORCED[act],
                     share * np.where(take3[:, None], np.arange(8) >= 4, np.arange(8) < 4))
        j = self._draw_rows(w.cumsum(1))
        go = ~turn & ~none
        self._resolve(s, i[go], j[go], shot_phase(t, d, k)[go], k[go])

    def _foul_worst(self, s: States, i) -> None:
        """Wait up to WAIT seconds for the worst free-throw shooter to touch it; the offense may shoot."""
        if not len(i):
            return
        lead = s.m[i] < 0
        self._wait_for_him(s, i[~lead])
        i = i[lead]
        if not len(i):
            return
        prm = self.p
        t, mu, k, lead = s.t[i], s.mu[i], s.k[i], s.m[i] < 0
        h = prm.chase[np.searchsorted(CHASE_T, t), (s.m[i] <= -4).astype(int)][:, :, : WAIT + 1].copy()
        look = prm.look[1, k][:, :, : WAIT + 1]
        h[~lead, 1], h[~lead, 2] = 0.0, look[~lead, 0] + look[~lead, 1]
        c = self.catch_worst[1, mu][:, None]
        h[:, 1:] *= (1 - c)[:, :, None]
        h[:, 0] = c
        d, event = self._race(h, np.full(len(i), WAIT), always=False)                   # 3: not in time
        late = (d > t) & (event != 0) & (event != 3)                                    # the buzzer first
        s.t[i] = np.maximum(t - d, 0)
        a = i[(event == 0) | (event == 3)]
        self._foul(s, a, (event == 0)[(event == 0) | (event == 3)])
        self._flip(s, i[(event == 1) & ~late])
        self._layup(s, i[(event == 2) & ~late & lead])
        go = (event == 2) & ~late & ~lead
        row = np.arange(len(i))
        three = self.rng.random(len(i)) * h[row, 2, d] < look[row, 1, d] * (1 - c[:, 0])
        w = self.share[1, mu, 2] * ((np.arange(8) >= 4) == three[:, None])
        j = self._draw_rows(w.cumsum(1))
        self._resolve(s, i[go], j[go], shot_phase(t, np.minimum(d, t), k)[go], k[go])

    def _wait_for_him(self, s: States, i) -> None:
        """Against a team that is tied or behind, the wait is a foul like any other: it has to come before
        the shot. The foul comes when he touches it, or after WAIT seconds on whoever has it, and by the
        buzzer at the latest."""
        if not len(i):
            return
        t, k = s.t[i], s.k[i]
        touch = self.rng.geometric(self.catch_worst[1, s.mu[i]])          # second he touches it
        him = (touch <= WAIT) & (touch <= t)
        foul = np.minimum(np.minimum(touch, WAIT), t)
        act = COACH_ACTIONS[self._draw_rows(self.c_shot[t, self._off_margin(s, i) + M])]
        d, j = self._shot_plan(s, i, act)
        u = self.rng.random((len(i), 2))
        shoots = (u[:, 0] >= self.p.noshot[k, t]) & ((d < foul) | (d == foul) & (u[:, 1] < 0.5))
        s.t[i] = t - np.where(shoots, d, foul)
        self._foul(s, i[~shoots], him[~shoots])
        self._resolve(s, i[shoots], j[shoots], shot_phase(t, d, k)[shoots], k[shoots])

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
