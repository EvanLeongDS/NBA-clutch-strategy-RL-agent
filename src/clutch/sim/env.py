"""Monte Carlo version of the end-game model in model.py: same rules, sampled.

Used by Q-learning (which must learn from experience, not from the equations)
and to cross-check the exact solver. A step goes from the start of one
possession to the start of the next (or the end of the game).
"""

from __future__ import annotations

import random
from bisect import bisect_right
from itertools import accumulate

from clutch.sim.model import DEF_ACTIONS, OFF_ACTIONS, M, Params, shot_bucket

RUN_OUT = OFF_ACTIONS.index("run_out")
FOUL = DEF_ACTIONS.index("foul")


def _cum(pmf) -> list[float]:
    c = list(accumulate(float(x) for x in pmf))
    return [x / c[-1] for x in c]


class Env:
    def __init__(self, params: Params, seed: int | None = None):
        self.p = params
        self.rng = random.Random(seed)
        self.c_to = _cum(params.dur_to)
        self.c_foul = _cum(params.dur_foul)
        self.c_inc = _cum(params.dur_inc)
        self.p_inc = params.p_inc.tolist()
        self.c_hold_on = _cum(params.dur_hold_on)
        self.c_norm = {(v, sc): _cum(params.dur_norm[v][sc]) for v in (2, 3) for sc in (False, True)}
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
        keep = self.rng.random() < self.p.oreb[1]
        return (tr, m, p if keep else 1 - p, fs, fo)

    def _foul(self, t, m, p, fs, fo):
        t2 = max(t - self._draw(self.c_foul), 0)
        fd = fo if p == 0 else fs
        if fd == 1:   # foul to give: no free throws, offense keeps the ball
            fs, fo = self._zero_def_ftg(p, fs, fo)
            return (t2, m, p, fs, fo)
        return self._ft_trip(2, self.p.ft_pct_int, t2, m, p, fs, fo)

    def _offense(self, t, m, p, fs, fo, a):
        P = self.p
        sc_off = t <= 23
        fd = fo if p == 0 else fs
        m_off = m if p == 0 else -m
        if fd == 0 and self.rng.random() < self.p_inc[t][max(-M, min(M, m_off)) + M]:
            t2 = max(t - self._draw(self.c_inc), 0)      # incidental foul before any shot
            return self._ft_trip(2, P.ft_pct_int, t2, m, p, fs, fo)
        if a == RUN_OUT:
            return (0, m, p, fs, fo)
        if self.rng.random() < P.p_to[sc_off][max(-M, min(M, m_off)) + M]:
            return (max(t - self._draw(self.c_to), 0), m, 1 - p, fs, fo)
        if self.rng.random() < P.p_noshot[t]:   # no shot gets off before the buzzer
            return (0, m, p, fs, fo)
        v = 2 if a in (0, 2) else 3
        if a in (0, 1):                      # normal pace
            ts = max(t - self._draw(self.c_norm[(v, sc_off)]), 0)
        elif sc_off:                         # hold for the last shot: shoot with u < t left
            probs = list(P.hold_off_u[: min(len(P.hold_off_u), t)])
            ts = self.rng.choices(range(len(probs)), weights=probs)[0] if sum(probs) > 0 else t - 1
        else:                                # hold with the shot clock on
            ts = max(t - self._draw(self.c_hold_on), 0)
        return self._shot(ts, m, p, fs, fo, v, "normal" if a in (0, 1) else "late")

    def _shot(self, ts, m, p, fs, fo, v, tempo):
        P, b, s = self.p, shot_bucket(ts), self._sign(p)
        if self.rng.random() < P.shooting_foul[v][tempo][b]:
            fs, fo = self._zero_def_ftg(p, fs, fo)
            return self._ft_trip(v, P.ft_pct, ts, m, p, fs, fo)
        if self.rng.random() < P.fg[v][tempo][b]:
            m += s * v
            if self.rng.random() < P.and1[v]:
                fs, fo = self._zero_def_ftg(p, fs, fo)
                m += s * (self.rng.random() < P.ft_pct)
            return (ts, m, 1 - p, fs, fo)
        tr = max(ts - 1, 0)
        keep = self.rng.random() < P.oreb[v]
        return (tr, m, p if keep else 1 - p, fs, fo)

    def play(self, state, policy) -> float:
        """Play to the end; policy(state) -> action for the agent's decisions."""
        reward = 0.0
        while state is not None:
            state, reward = self.step(state, policy(state))
        return reward
