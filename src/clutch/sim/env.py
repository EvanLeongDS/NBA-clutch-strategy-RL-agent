"""Monte Carlo version of the end-game model in model.py: same rules, sampled.

Used by Q-learning (which must learn from experience, not from the equations)
and to cross-check the exact solver. A step goes from the start of one
possession to the start of the next (or the end of the game).
"""

from __future__ import annotations

import random
from bisect import bisect_left, bisect_right
from itertools import accumulate

from clutch.sim.model import (
    CHASE_OFF,
    CHASE_T,
    DEF_ACTIONS,
    FOUL_T,
    HOLD_T,
    OFF_ACTIONS,
    PACE_M,
    PACE_T,
    RUSH,
    SHOT_BUCKETS,
    M,
    Params,
    shifted,
    shot_bucket,
)

RUN_OUT = OFF_ACTIONS.index("run_out")
FOUL = DEF_ACTIONS.index("foul")


def _cum(pmf) -> list[float]:
    c = list(accumulate(float(x) for x in pmf))
    return [x / c[-1] for x in c]


class Env:
    def __init__(self, params: Params, seed: int | None = None):
        self.p = params
        self.rng = random.Random(seed)
        self.c_to = [_cum(x) for x in params.dur_to]
        self.c_foul = [_cum(x) for x in params.dur_foul]
        self.chase = params.chase.tolist()
        quality = lambda rates, by_margin: {                                          # noqa: E731
            (v, tempo, b): (shifted(r, by_margin[v - 2, SHOT_BUCKETS.index(b)]).tolist()
                            if tempo not in ("chase", "putback") else [r] * by_margin.shape[-1])
            for v, x in rates.items() for tempo, y in x.items() for b, r in y.items()}
        self.fg = quality(params.fg, params.margin_fg)
        self.shooting_foul = quality(params.shooting_foul, params.margin_foul)
        self.c_inc = _cum(params.dur_inc)
        self.p_inc = params.p_inc.tolist()
        self.c_hold_on = [_cum(x) for x in params.dur_hold_on]
        self.c_reb = [_cum(x) for x in params.dur_reb]
        self.c_putback, self.c_reset = _cum(params.dur_putback), [_cum(x) for x in params.dur_reset]
        self.c_reset_event = [_cum(x) for x in params.reset]
        self.c_norm = [[[_cum(x) for x in cell] for cell in v] for v in params.dur_norm]
        self.pace_t, self.pace_m, self.foul_t = PACE_T.tolist(), PACE_M.tolist(), FOUL_T.tolist()
        self.chase_t = CHASE_T.tolist()
        self.pol_off = params.policy_off.tolist()
        self.pol_def = params.policy_def.tolist()

    # -- sampling helpers ----------------------------------------------------------
    def _draw(self, cum: list[float]) -> int:
        return bisect_right(cum, self.rng.random())

    def legal_actions(self, state) -> list[int]:
        t, _, p, _, _ = state
        if p == 1:
            return [0, 1]
        return list(range(len(OFF_ACTIONS))) if t <= 23 else list(range(RUN_OUT))

    def coach_offense(self, t: int, m_off: int) -> int:
        probs = self.pol_off[t][max(-M, min(M, m_off)) + M]
        return self.rng.choices(range(len(OFF_ACTIONS)), weights=probs)[0]

    def coach_fouls(self, t: int, m_off: int, fd: int) -> bool:
        return self.rng.random() < self.pol_def[t][max(-M, min(M, m_off)) + M][fd]

    def coach_action(self, state) -> int:
        """What a typical coach would do in the agent's seat."""
        t, m, p, fs, fo = state
        if p == 0:
            return self.coach_offense(t, m)
        return FOUL if self.coach_fouls(t, -m, fs) else 0

    def terminal_reward(self, m: int) -> float:
        return 1.0 if m > 0 else (0.0 if m < 0 else self.p.ot_win)

    # -- dynamics ----------------------------------------------------------------------
    def step(self, state, action: int):
        """Returns (next_state or None, reward). Reward is only non-zero at the end."""
        t, m, p, fs, fo = state
        if p == 0:   # agent has the ball; the opponent decides whether to foul first
            if self.coach_fouls(t, m, fo):
                nxt = self._foul(t, m, p, fs, fo)
            else:
                nxt = self._offense(t, m, p, fs, fo, action)
        else:        # opponent has the ball; the agent decided whether to foul
            if action == FOUL:
                nxt = self._foul(t, m, p, fs, fo)
            else:
                nxt = self._offense(t, m, p, fs, fo, self.coach_offense(t, -m))
        if nxt[0] <= 0:
            return None, self.terminal_reward(nxt[1])
        return nxt, 0.0

    def _sign(self, p: int) -> int:
        return 1 if p == 0 else -1

    def _zero_def_ftg(self, p, fs, fo):
        return (fs, 0) if p == 0 else (0, fo)

    def _ft_trip(self, n, pct, t, m, p, fs, fo):
        makes, last = 0, False
        for _ in range(n):
            last = self.rng.random() < pct
            makes += last
        m += self._sign(p) * makes
        if last:
            return (t, m, 1 - p, fs, fo)
        tr = max(t - 1, 0)
        if self.rng.random() < self.p.oreb[1]:
            return self._second_chance(tr, m, p, fs, fo)
        return (tr, m, 1 - p, fs, fo)

    def _second_chance(self, t, m, p, fs, fo):
        """After an offensive rebound: a shot at once, a quick reset, or (late) a new choice."""
        if t <= 0:
            return (0, m, p, fs, fo)
        P, s = self.p, self._sign(p) * m
        side = (s > 0) - (s < 0) + 1
        if self.rng.random() < P.p_putback[side]:
            v = 3 if self.rng.random() < P.putback_3s else 2
            return self._shot(max(t - self._draw(self.c_putback), 0), m, p, fs, fo, v, "putback")
        if t < CHASE_OFF:
            return (t, m, p, fs, fo)
        t2, event = max(t - self._draw(self.c_reset[side]), 0), self._draw(self.c_reset_event[side])
        if event == 2:
            return (t2, m, 1 - p, fs, fo)
        if event == 3:
            return self._fouled(t2, m, p, fs, fo)
        return self._shot(t2, m, p, fs, fo, 2 + event, "normal")

    def _foul(self, t, m, p, fs, fo):
        m_off = m if p == 0 else -m
        if m_off > 0:
            return self._chase(t, m, p, fs, fo, m_off)
        foul = max(t - self._draw(self.c_foul[bisect_left(self.foul_t, t)]), 0)
        if self.rng.random() >= self.p.p_noshot[t]:                      # it has to come before the shot
            a = self.rng.choices(range(4), weights=self.pol_off[t][max(-M, min(M, m_off)) + M][:4])[0]
            shot = self._when(t, m_off, a)
            if shot > foul or shot == foul and self.rng.random() < 0.5:
                return self._shot(shot, m, p, fs, fo, 2 + a % 2, self._tempo(t, a))
        return self._fouled(foul, m, p, fs, fo)

    def _when(self, t, m_off, a) -> int:
        """Seconds left when the shot of choice a goes up."""
        if a in (0, 1):                      # normal pace
            return max(t - self._draw(self.c_norm[a][bisect_left(self.pace_t, t)][
                bisect_left(self.pace_m, m_off)]), 0)
        if t < CHASE_OFF:                    # hold for the last shot: shoot with u < t left
            probs = list(self.p.hold_off_u[: min(len(self.p.hold_off_u), t)])
            return self.rng.choices(range(len(probs)), weights=probs)[0] if sum(probs) > 0 else t - 1
        return max(t - self._draw(self.c_hold_on[0 if t > HOLD_T else 2 if m_off > 0 else 1]), 0)

    @staticmethod
    def _tempo(t, a) -> str:
        return f"rush{t}" if t <= RUSH else "normal" if a in (0, 1) else "late"

    def _chase(self, t, m, p, fs, fo, m_off):
        """The defense goes after a leader: a foul, a steal or a layup, whichever comes first."""
        foul, steal, shot = self.chase[bisect_left(self.chase_t, t)][int(m_off >= 4)]
        for d in range(1, t + 1):
            x = self.rng.random()
            if x < foul[d] or d == len(foul) - 1 < t and x >= steal[d] + shot[d]:
                return self._fouled(t - d, m, p, fs, fo)
            if x < foul[d] + steal[d]:
                return (t - d, m, 1 - p, fs, fo)
            if x < foul[d] + steal[d] + shot[d]:
                return self._shot(t - d, m, p, fs, fo, 2, "chase")
        return (0, m, p, fs, fo)

    def _fouled(self, t2, m, p, fs, fo):
        fd = fo if p == 0 else fs
        if fd == 1:   # foul to give: no free throws, offense keeps the ball
            fs, fo = self._zero_def_ftg(p, fs, fo)
            return (t2, m, p, fs, fo)
        return self._ft_trip(2, self.p.ft_pct_int, t2, m, p, fs, fo)

    def _offense(self, t, m, p, fs, fo, a):
        P = self.p
        sc_off = t < CHASE_OFF
        fd = fo if p == 0 else fs
        m_off = m if p == 0 else -m
        if fd == 0 and self.rng.random() < self.p_inc[t][max(-M, min(M, m_off)) + M]:
            t2 = max(t - self._draw(self.c_inc), 0)      # incidental foul before any shot
            return self._ft_trip(2, P.ft_pct_int, t2, m, p, fs, fo)
        if a == RUN_OUT:
            if m_off > 0:
                for d in range(1, t + 1):
                    if self.rng.random() < P.stay_to:
                        return (t - d, m, 1 - p, fs, fo)
            return (0, m, p, fs, fo)
        if self.rng.random() < P.p_to[sc_off][max(-M, min(M, m_off)) + M]:
            return (max(t - self._draw(self.c_to[sc_off]), 0), m, 1 - p, fs, fo)
        if self.rng.random() < P.p_noshot[t]:   # no shot gets off before the buzzer
            return (0, m, p, fs, fo)
        return self._shot(self._when(t, m_off, a), m, p, fs, fo, 2 + a % 2, self._tempo(t, a))

    def _shot(self, ts, m, p, fs, fo, v, tempo):
        P, s = self.p, self._sign(p)
        kind, cell = (v, tempo, shot_bucket(ts)), bisect_left(self.pace_m, s * m)
        if self.rng.random() < self.shooting_foul[kind][cell]:
            fs, fo = self._zero_def_ftg(p, fs, fo)
            return self._ft_trip(v, P.ft_pct, ts, m, p, fs, fo)
        if self.rng.random() < self.fg[kind][cell]:
            m += s * v
            if self.rng.random() < P.and1[v]:
                fs, fo = self._zero_def_ftg(p, fs, fo)
                m += s * (self.rng.random() < P.ft_pct)
            return (ts, m, 1 - p, fs, fo)
        if self.rng.random() < P.oreb[v]:
            return self._second_chance(max(ts - self._draw(self.c_reb[0]), 0), m, p, fs, fo)
        return (max(ts - self._draw(self.c_reb[1]), 0), m, 1 - p, fs, fo)

    def play(self, state, policy) -> float:
        """Play to the end; policy(state) -> action for the agent's decisions."""
        reward = 0.0
        while state is not None:
            state, reward = self.step(state, policy(state))
        return reward
