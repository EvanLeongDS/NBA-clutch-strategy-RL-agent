"""Exact end-of-game model, solved by backward induction.

State  (t, m, p, fs, fo)
  t   whole seconds left, 0..120
  m   score margin from the agent's ("self") perspective, clipped to -15..15
  p   who has the ball: 0 = self, 1 = opponent
  fs  self has a foul to give (0/1); fo = opponent has a foul to give

At the start of each possession the defense chooses first (intentional foul or
defend); if it defends, the offense chooses one of:
  shoot2 / shoot3   shoot at a normal pace
  hold2 / hold3     run the clock first (shot clock off: shoot in the last
                    seconds; shot clock on: use ~18-24s), then shoot. Held
                    shots come late in the clock and use their own (lower)
                    make and foul rates
  run_out           dribble out the clock (only when the shot clock is off)

When the defense is behind, "foul" means going after the ball: second by second that ends in a foul, a
turnover or a layup, at the rates measured on every possession where a trailing team did so. With the
shot clock off (t <= 23) "defend" then means staying home: the leader dribbles out the clock, apart from
the odd turnover.

Against a team that is tied or behind, a deliberate foul has to come before the shot: the seconds to the
foul race the seconds to the shot that team would usually take (foul_race).

When the defense defends without a foul to give, it may still commit a
non-shooting foul before any shot (reaching, a late foul by a trailing team).
That happens at an empirical rate p_inc(t, margin), for coaches and the agent
alike, and sends the offense to the line.

Every event takes at least one second, so t strictly decreases and one pass
from t = 1 up to t = 120 is exact. The opponent always follows the empirical
coach policy; the agent follows `off_rule` / `def_rule`:
  offense: optimal | coach | shoot2 | shoot3 | random
  defense: optimal | coach | never | foul_trailing | random
With `self_params`, the agent's own shooting, free-throw and rebounding rates
apply when it has the ball and the league rates (`params`) when the opponent
does; everything else (timing, turnovers, policies) stays league-wide.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

T, M = 120, 15
NM = 2 * M + 1
MARGINS = np.arange(-M, M + 1)
OFF_ACTIONS = ("shoot2", "shoot3", "hold2", "hold3", "run_out")
DEF_ACTIONS = ("defend", "foul")
SHOT_BUCKETS = ("gt24", "5_24", "le5")
# late = the shot ending a hold; chase = a leader's layup while the defense is trying to foul; putback = right
# after an offensive rebound; rush1-4 = by a team that got the ball with under 2, 2, 3, 4 seconds left
RUSH = 4
TEMPOS = ("normal", "late", "chase", "putback", *(f"rush{i + 1}" for i in range(RUSH)))
SIDE_IDX = np.sign(MARGINS) + 1   # 0 trailing, 1 tied, 2 leading (offense's margin)

# pace and chase cells (upper edges), as fitted in params.py
PACE_T, PACE_M = np.array([1, 2, 3, 7, 13, 23, 34, 49, 69]), np.array([-7, -4, -1, 0, 3])
FOUL_T, CHASE_T = np.array([4, 9, 23]), np.array([4, 9])
_CELL = np.searchsorted(PACE_M, MARGINS)
HOLD_T = 34
CHASE_OFF = 24                 # the shot clock is off below this many seconds

# shift tables: _IDX[k + 6][i] = index of margin m_i + k (clipped)
_IDX = {k: np.clip(np.arange(NM) + k, 0, NM - 1) for k in range(-6, 7)}

# next-state index arrays over the (p, fs, fo) axes, for each current (p, fs, fo)
_P, _FS, _FO = np.meshgrid([0, 1], [0, 1], [0, 1], indexing="ij")
_FLIP = (1 - _P, _FS, _FO)
_SAME = (_P, _FS, _FO)
# "z": the current defense has just used its foul to give (shooting foul etc.)
_FS_Z = np.where(_P == 1, 0, _FS)
_FO_Z = np.where(_P == 0, 0, _FO)
_SAME_Z = (_P, _FS_Z, _FO_Z)
_FLIP_Z = (1 - _P, _FS_Z, _FO_Z)
_FD = np.where(_P == 0, _FO, _FS)  # defense's foul-to-give, per state


def shot_bucket(t: int) -> str:
    return "gt24" if t > 24 else ("5_24" if t > 5 else "le5")


def by_offense_margin(x: np.ndarray) -> np.ndarray:
    """Map a per-offense-margin array [NM] onto state shape (NM, 2, 2, 2)."""
    out = np.empty((NM, 2, 2, 2))
    out[:, 0] = x[:, None, None]          # self on offense: m_off = m
    out[:, 1] = x[::-1][:, None, None]    # opponent on offense: m_off = -m
    return out


def _per_margin(x) -> np.ndarray:
    """A rate given as a scalar, by side [trailing, tied, leading], or per margin -> array[NM]."""
    x = np.atleast_1d(np.asarray(x, float))
    if x.size == 1:
        return np.full(NM, x[0])
    if x.size == 3:
        return x[SIDE_IDX]
    assert x.size == NM, x.size
    return x


def _tempo_rates(d: dict) -> dict:
    """{v: {tempo: {bucket: rate}}}; tempos a file does not list use the rate of a late shot."""
    out = {}
    for v, b in d.items():
        b = b if "normal" in b else {"normal": b}
        late = b.get("late", b["normal"])
        out[int(v)] = {tempo: b.get(tempo, b["normal"] if tempo in ("chase", "putback") else late)
                       for tempo in TEMPOS}
    return out


def pace_cell(t, m) -> tuple:
    """Row and column of a possession in Params.dur_norm: seconds left at the start, offense margin."""
    return np.searchsorted(PACE_T, t), np.searchsorted(PACE_M, m)


def shifted(p: float, x: np.ndarray) -> np.ndarray:
    """Probability p moved by x in log-odds."""
    return 1 / (1 + (1 - p) / p * np.exp(-np.asarray(x, float)))


def chase_weights(hazard: np.ndarray, t: int) -> tuple[np.ndarray, float]:
    """[event, d] P(foul / turnover / shot in second d), and P(the clock runs out first), for a chase that
    begins with t seconds left. hazard: [event, d], per second. A chase that outlasts the table is a foul."""
    h = hazard[:, : t + 1].copy()
    h[:, 0] = 0.0
    if t >= hazard.shape[1]:
        h[0, -1] = 1 - h[1:, -1].sum()
    alive = np.cumprod(1 - h.sum(0))
    return h * np.r_[1.0, alive[:-1]], float(alive[-1])


def shot_seconds(norm: np.ndarray, hold_on: np.ndarray, hold_off_u: np.ndarray, t: int) -> np.ndarray:
    """[shoot2 / shoot3 / hold2 / hold3, margin cell, d] P(the shot comes in second d) with t seconds left.
    norm: [2 or 3, margin cell, d]."""
    out = np.zeros((4, *norm.shape[1:]))
    out[:2] = norm
    if t < CHASE_OFF:
        u = np.arange(min(len(hold_off_u), t))
        pu = hold_off_u[u]
        out[2:, :, t - u] = pu / pu.sum() if pu.sum() > 0 else np.eye(len(u))[-1]
    else:
        out[2:] = hold_on[0] if t > HOLD_T else np.where((np.arange(norm.shape[1]) > 3)[:, None], hold_on[2],
                                                         hold_on[1])
    return _by_buzzer(out, t)


def _by_buzzer(pmf: np.ndarray, t: int) -> np.ndarray:
    """What would take longer than t seconds happens in the last one."""
    if t >= pmf.shape[-1] - 1:
        return pmf
    out = pmf.copy()
    out[..., t] += out[..., t + 1:].sum(-1)
    out[..., t + 1:] = 0.0
    return out


def not_yet(pmf: np.ndarray, never: float = 0.0) -> np.ndarray:
    """[..., d] P(it has not happened before second d; that very second counts half)."""
    x = (1 - never) * pmf
    return x[..., ::-1].cumsum(-1)[..., ::-1] - x / 2 + never


def foul_race(foul: np.ndarray, shots: np.ndarray, noshot: float, t: int) -> tuple[np.ndarray, np.ndarray]:
    """A deliberate foul against the shot, each in its own second (a tie is a coin flip). foul: [d]; shots:
    [..., d]. Returns P(foul in second d, before the shot) and P(shot in second d, before the foul)."""
    n = shots.shape[-1]
    f = _by_buzzer(np.r_[foul, np.zeros(max(n - len(foul), 0))], t)[:n]
    return f * not_yet(shots, noshot), (1 - noshot) * shots * not_yet(f)


@dataclass
class Params:
    fg: dict             # {v: {tempo: {bucket: make rate of an unfouled shot}}}
    shooting_foul: dict  # {v: {tempo: {bucket: P(shooting foul on the attempt)}}}
    and1: dict
    ft_pct: float
    ft_pct_int: float
    oreb: dict
    p_to: dict           # {sc_off: array[NM] turnover rate by offense margin}
    dur_norm: np.ndarray  # [2 or 3, pace time cell, pace margin cell, d=0..24] pmf of seconds to a shot
    dur_hold_on: np.ndarray  # [35+ s left, 24-34 s tied or behind, 24-34 s ahead; d]
    hold_off_u: np.ndarray
    dur_to: np.ndarray      # [shot clock off, d]
    dur_foul: np.ndarray    # [time cell, d] seconds to a deliberate foul if no shot comes first (not a chase)
    chase: np.ndarray       # [time cell, up 1-3 / 4+, (foul, turnover, shot), d] chance per second
    stay_to: float          # chance per second that a leader nobody chases loses the ball
    policy_off: np.ndarray  # [t, m_off index, action]
    policy_def: np.ndarray  # [t, m_off index, fd]
    ot_win: float
    p_inc: np.ndarray       # [t, m_off index] incidental pre-shot foul rate (defense has no ftg)
    dur_inc: np.ndarray     # pmf of seconds to that foul
    dur_reb: np.ndarray     # [offensive / defensive, d] seconds from a miss to the rebound
    p_putback: np.ndarray   # P(a shot within 3 s of an offensive rebound), by trailing / tied / leading
    putback_3s: float
    dur_putback: np.ndarray
    reset: np.ndarray       # [trailing / tied / leading, (2, 3, turnover, foul)] otherwise, with 24+ s left
    dur_reset: np.ndarray   # ... and [side, d] how long that takes
    margin_fg: np.ndarray   # [2 or 3, clock at the shot, margin cell] log-odds shift of the make rate
    margin_foul: np.ndarray  # ... and of the shooting-foul rate
    p_noshot: np.ndarray    # [t] P(no shot gets off before the buzzer | the offense tries to score)

    @classmethod
    def from_dict(cls, d: dict) -> Params:
        return cls(
            fg=_tempo_rates(d["fg"]),
            shooting_foul=_tempo_rates(d["shooting_foul"]),
            and1={int(v): x for v, x in d["and1"].items()},
            ft_pct=d["ft_pct"], ft_pct_int=d["ft_pct_intentional"],
            oreb={int(v): x for v, x in d["oreb"].items()},
            p_to={k == "True": _per_margin(x) for k, x in d["p_turnover"].items()},
            dur_norm=np.array(d["dur_norm"]),
            dur_hold_on=np.array(d["dur_hold_on"]), hold_off_u=np.array(d["hold_off_u"]),
            dur_to=np.array(d["dur_turnover"]), dur_foul=np.array(d["dur_foul"]),
            policy_off=np.array(d["policy_off"]), policy_def=np.array(d["policy_def"]),
            chase=np.array(d["chase"]["hazard"]), stay_to=d["chase"]["stay_turnover"],
            ot_win=d.get("ot_win", 0.5),
            p_inc=np.array(d["p_inc_foul"]) if "p_inc_foul" in d else np.zeros((T + 1, NM)),
            dur_inc=np.array(d["dur_inc_foul"]) if "dur_inc_foul" in d else np.array([0.0, 1.0]),
            dur_reb=np.array([d["dur_rebound"][k] for k in ("off", "def")]),
            p_putback=np.array(d["second_chance"]["p_putback"]),
            putback_3s=d["second_chance"]["putback_3s"],
            dur_putback=np.array(d["second_chance"]["dur_putback"]),
            reset=np.array(d["second_chance"]["reset"]),
            dur_reset=np.array(d["second_chance"]["dur_reset"]),
            margin_fg=np.array(d["margin_fg"]), margin_foul=np.array(d["margin_foul"]),
            p_noshot=np.array(d["p_noshot"]) if "p_noshot" in d else np.zeros(T + 1),
        )


_M_OFF = by_offense_margin(MARGINS)        # the offense's margin, per state


def _shift(arr: np.ndarray, k: int) -> np.ndarray:
    """Value after the *offense* scores k: margin +k when self has the ball (p=0),
    -k when the opponent does (p=1). arr has shape (NM, 2, 2, 2)."""
    out = np.empty_like(arr)
    out[:, 0] = arr[_IDX[k], 0]
    out[:, 1] = arr[_IDX[-k], 1]
    return out


def _ft_sequences(n: int, pct: float):
    """(probability, makes, last_made) for every make/miss sequence of n FTs."""
    for seq in product([True, False], repeat=n):
        prob = np.prod([pct if s else 1 - pct for s in seq])
        yield prob, sum(seq), seq[-1]


class Solver:
    def __init__(self, params: Params, off_rule: str = "optimal", def_rule: str = "optimal",
                 self_params: Params | None = None):
        self.p = params
        self.ps = self_params
        self.off_rule, self.def_rule = off_rule, def_rule
        self.V = np.zeros((T + 1, NM, 2, 2, 2))
        self.R = np.zeros((T + 1, len(TEMPOS), 2, NM, 2, 2, 2))  # value right after a shot at t [tempo, v]
        self.RF = np.zeros((T + 1, NM, 2, 2, 2))     # value right after an intentional foul at t
        self.Q_off = np.full((T + 1, len(OFF_ACTIONS), NM, 2, 2, 2), np.nan)
        self.Q_foul = np.full((T + 1, NM, 2, 2, 2), np.nan)
        self.Q_defend = np.full((T + 1, NM, 2, 2, 2), np.nan)  # value if the defense defends
        self.pi_foul = np.zeros((T + 1, NM, 2, 2, 2))          # opponent/coach foul prob used
        w = np.where(MARGINS > 0, 1.0, np.where(MARGINS < 0, 0.0, params.ot_win))
        self.V[0] = w[:, None, None, None]
        self.W = np.zeros_like(self.V)               # value right after an offensive rebound at t
        self.W[0] = self.V[0]

    # -- building blocks ---------------------------------------------------------
    @staticmethod
    def _ft_trip(n, pct, flip_now, reb_same, reb_flip, oft):
        val = np.zeros_like(flip_now)
        for prob, k, last_made in _ft_sequences(n, pct):
            if last_made:
                val += prob * _shift(flip_now, k)
            else:
                val += prob * (oft * _shift(reb_same, k) + (1 - oft) * _shift(reb_flip, k))
        return val

    def _after_events(self, t: int) -> None:
        """Fill R[t] and RF[t] once V[t] and V[t-1] are known."""
        self._fill_events(t, self.p)
        if self.ps is not None:   # the agent's own rates when it has the ball (p = 0)
            R_league, RF_league = self.R[t].copy(), self.RF[t].copy()
            self._fill_events(t, self.ps)
            R_league[:, :, :, 0], RF_league[:, 0] = self.R[t][:, :, :, 0], self.RF[t][:, 0]
            self.R[t], self.RF[t] = R_league, RF_league
        if t:
            self.W[t] = self._second_chance(t)

    def _second_chance(self, t: int) -> np.ndarray:
        """After an offensive rebound: a shot at once, or (24+ seconds left) a quick reset, or (less) a new
        choice."""
        p, side = self.p, np.sign(_M_OFF).astype(int) + 1
        pb = self.R[np.maximum(t - np.arange(len(p.dur_putback)), 0), 3]
        pb = np.tensordot(p.dur_putback, (1 - p.putback_3s) * pb[:, 0] + p.putback_3s * pb[:, 1], axes=(0, 0))
        again = self.V[t]
        if t >= CHASE_OFF:
            left = np.maximum(t - np.arange(p.dur_reset.shape[1]), 0)
            flip = self.V[left][:, :, _FLIP[0], _FLIP[1], _FLIP[2]]
            events = np.stack([self.R[left, 0, 0], self.R[left, 0, 1], flip, self.RF[left]])
            by_side = np.einsum("se,sd,ed...->s...", p.reset, p.dur_reset, events)
            again = np.take_along_axis(by_side, side[None], axis=0)[0]
        pq = p.p_putback[side]
        return pq * pb + (1 - pq) * again

    def _fill_events(self, t: int, p: Params) -> None:
        vt, vr, wr = self.V[t], self.V[max(t - 1, 0)], self.W[max(t - 1, 0)]
        flip_now, flip_now_z = vt[:, _FLIP[0], _FLIP[1], _FLIP[2]], vt[:, _FLIP_Z[0], _FLIP_Z[1], _FLIP_Z[2]]
        # a missed free throw is rebounded within a second, a missed shot takes 2 or so
        reb_same, reb_flip = wr[:, _SAME[0], _SAME[1], _SAME[2]], vr[:, _FLIP[0], _FLIP[1], _FLIP[2]]
        reb_same_z = wr[:, _SAME_Z[0], _SAME_Z[1], _SAME_Z[2]]
        reb_flip_z = vr[:, _FLIP_Z[0], _FLIP_Z[1], _FLIP_Z[2]]
        b = shot_bucket(t)
        left = np.maximum(t - np.arange(p.dur_reb.shape[1]), 0)
        o_reb = np.tensordot(p.dur_reb[0], self.W[left], axes=(0, 0))
        d_reb = np.tensordot(p.dur_reb[1], self.V[left], axes=(0, 0))[:, _FLIP[0], _FLIP[1], _FLIP[2]]
        for vi, v in enumerate((2, 3)):
            a, o = p.and1[v], p.oreb[v]
            fouled = self._ft_trip(v, p.ft_pct, flip_now_z, reb_same_z, reb_flip_z, p.oreb[1])
            make = (1 - a) * _shift(flip_now, v) + a * (
                p.ft_pct * _shift(flip_now_z, v + 1) + (1 - p.ft_pct) * _shift(flip_now_z, v))
            miss = o * o_reb + (1 - o) * d_reb
            for ti, tempo in enumerate(TEMPOS):
                q, f = p.shooting_foul[v][tempo][b], p.fg[v][tempo][b]
                if tempo not in ("chase", "putback"):   # shot quality depends on the score
                    q = by_offense_margin(shifted(q, p.margin_foul[vi, SHOT_BUCKETS.index(b)])[_CELL])
                    f = by_offense_margin(shifted(f, p.margin_fg[vi, SHOT_BUCKETS.index(b)])[_CELL])
                self.R[t, ti, vi] = q * fouled + (1 - q) * (f * make + (1 - f) * miss)
        # intentional foul at t: with a foul to give the offense just keeps the ball
        keep = vt[:, _SAME_Z[0], _SAME_Z[1], _SAME_Z[2]]
        fts = self._ft_trip(2, p.ft_pct_int, flip_now, reb_same, reb_flip, p.oreb[1])
        self.RF[t] = np.where(_FD[None] == 1, keep, fts)

    def _q_values(self, t: int):
        p = self.p
        sc_off = t < CHASE_OFF
        d = np.arange(p.dur_to.shape[1])
        idx = np.maximum(t - d, 0)
        v_flip = self.V[idx][:, :, _FLIP[0], _FLIP[1], _FLIP[2]]
        to_val = np.tensordot(p.dur_to[int(sc_off)], v_flip, axes=(0, 0))
        p_to = by_offense_margin(p.p_to[sc_off])
        ns = p.p_noshot[t]   # no shot before the buzzer: the period ends with the score as it is
        norm, late = (3 + t, 3 + t) if t <= RUSH else (0, 1)      # rushed: too little time to set anything up
        R_norm = self.R[idx, norm]
        cell = by_offense_margin(_CELL).astype(int)
        q = np.full((len(OFF_ACTIONS), NM, 2, 2, 2), np.nan)
        for vi in (0, 1):
            by_cell = np.tensordot(p.dur_norm[vi, np.searchsorted(PACE_T, t)], R_norm[:, vi], axes=(1, 0))
            shot = np.take_along_axis(by_cell, cell[None], axis=0)[0]
            q[vi] = p_to * to_val + (1 - p_to) * ((1 - ns) * shot + ns * self.V[0])
            if sc_off:   # hold: shoot with u seconds left (u < t)
                u = np.arange(min(len(p.hold_off_u), t))
                pu = p.hold_off_u[u]
                pu = pu / pu.sum() if pu.sum() > 0 else np.eye(len(u))[-1]
                held = np.tensordot(pu, self.R[u, late, vi], axes=(0, 0))
            else:        # hold with the shot clock on: use most of it
                held = np.tensordot(p.dur_hold_on, self.R[idx, 1, vi], axes=(1, 0))
                held = held[0] if t > HOLD_T else np.where(_M_OFF > 0, held[2], held[1])
            q[2 + vi] = p_to * to_val + (1 - p_to) * ((1 - ns) * held + ns * self.V[0])
        shots = shot_seconds(p.dur_norm[:, np.searchsorted(PACE_T, t)], p.dur_hold_on, p.hold_off_u, t)
        first, late_foul = foul_race(p.dur_foul[np.searchsorted(FOUL_T, t)], shots, ns, t)
        after = np.stack([self.R[idx, norm if a < 2 else late, a % 2] for a in range(4)])
        raced = np.tensordot(first, self.RF[idx], axes=(2, 0))
        raced = raced + np.einsum("acd,ad...->ac...", late_foul, after)
        raced = np.take_along_axis(raced, cell[None, None], axis=1)[:, 0]          # [the shot they want, ...]
        mix = np.stack([by_offense_margin(x) for x in p.policy_off[t][:, :4].T])
        q_foul = (mix * raced).sum(0) / np.maximum(mix.sum(0), 1e-12)
        # incidental foul before any shot, only when the defense has no foul to give
        i_idx = np.maximum(t - np.arange(len(p.dur_inc)), 0)
        inc_val = np.tensordot(p.dur_inc, self.RF[i_idx], axes=(0, 0))
        pi = by_offense_margin(p.p_inc[t]) * (_FD == 0)[None]
        if sc_off:
            q[4] = self.V[0]
        q = pi[None] * inc_val[None] + (1 - pi[None]) * q
        ahead = _M_OFF > 0
        left = np.arange(t - 1, -1, -1)                               # seconds left after d = 1 .. t
        flip = self.V[left][:, :, _FLIP[0], _FLIP[1], _FLIP[2]]
        if sc_off:           # a leader nobody chases just holds the ball
            keep = (1 - p.stay_to) ** np.arange(t + 1)
            stay = np.tensordot(p.stay_to * keep[:-1], flip, axes=(0, 0)) + keep[-1] * self.V[0]
            q[4] = np.where(ahead, stay, q[4])
        chase = np.empty((2, NM, 2, 2, 2))
        for g in (0, 1):
            w, out = chase_weights(p.chase[np.searchsorted(CHASE_T, t), g], t)
            n = w.shape[1] - 1                                        # the longest chase, or the buzzer
            chase[g] = (np.tensordot(w[0, 1:], self.RF[left[:n]], axes=(0, 0))
                        + np.tensordot(w[1, 1:], flip[:n], axes=(0, 0))
                        + np.tensordot(w[2, 1:], self.R[left[:n], 2, 0], axes=(0, 0)) + out * self.V[0])
        q_foul = np.where(ahead, np.where(_M_OFF >= 4, chase[1], chase[0]), q_foul)
        return q, q_foul

    def _policies(self, t: int):
        """Empirical offense action probs and foul probs at time t, per state."""
        po = self.p.policy_off[t]                       # [m_off, action]
        pi_off = np.empty((len(OFF_ACTIONS), NM, 2, 2, 2))
        pi_off[:, :, 0] = po.T[:, :, None, None]        # self on offense: m_off = m
        pi_off[:, :, 1] = po[::-1].T[:, :, None, None]  # opponent on offense: m_off = -m
        pd_ = self.p.policy_def[t]                      # [m_off, fd]
        pi_f = np.empty((NM, 2, 2, 2))
        for pp, fs, fo in product((0, 1), repeat=3):
            m_axis = pd_ if pp == 0 else pd_[::-1]
            pi_f[:, pp, fs, fo] = m_axis[:, fo if pp == 0 else fs]
        return pi_off, pi_f

    # -- main loop -----------------------------------------------------------------
    def solve(self) -> Solver:
        self._after_events(0)
        for t in range(1, T + 1):
            q, q_foul = self._q_values(t)
            pi_off, pi_f = self._policies(t)
            legal = ~np.isnan(q)
            qz = np.where(legal, q, 0.0)
            coach_off = (pi_off * qz).sum(axis=0)

            # self on offense (p = 0): opponent defense fouls with its empirical probability
            rule = self.off_rule
            if rule == "optimal":
                off_val = np.nanmax(q, axis=0)
            elif rule == "coach":
                off_val = coach_off
            elif rule in ("shoot2", "shoot3"):
                off_val = q[OFF_ACTIONS.index(rule)]
            elif rule == "random":
                off_val = np.nanmean(q, axis=0)
            else:
                raise ValueError(rule)
            v_self_off = pi_f * q_foul + (1 - pi_f) * off_val

            # opponent on offense (p = 1): it follows the coach policy; self decides on the foul
            rule = self.def_rule
            if rule == "optimal":
                v_opp_off = np.maximum(q_foul, coach_off)
            elif rule == "coach":
                v_opp_off = pi_f * q_foul + (1 - pi_f) * coach_off
            elif rule == "never":
                v_opp_off = coach_off
            elif rule == "foul_trailing":   # foul whenever behind, else follow the coach policy
                v_opp_off = np.where((MARGINS < 0)[:, None, None, None], q_foul,
                                     pi_f * q_foul + (1 - pi_f) * coach_off)
            elif rule == "random":
                v_opp_off = 0.5 * q_foul + 0.5 * coach_off
            else:
                raise ValueError(rule)

            self.V[t][:, 0] = v_self_off[:, 0]
            self.V[t][:, 1] = v_opp_off[:, 1]
            self.Q_off[t], self.Q_foul[t], self.Q_defend[t], self.pi_foul[t] = q, q_foul, coach_off, pi_f
            self._after_events(t)
        return self

    # -- convenience -----------------------------------------------------------------
    def value(self, t: int, margin: int, has_ball: bool, ftg_self: int = 0, ftg_opp: int = 0) -> float:
        return float(self.V[t, int(np.clip(margin, -M, M)) + M, 0 if has_ball else 1, ftg_self, ftg_opp])

    def best_action(self, t: int, margin: int, has_ball: bool, ftg_self: int = 0, ftg_opp: int = 0):
        mi = int(np.clip(margin, -M, M)) + M
        if has_ball:
            q = self.Q_off[t, :, mi, 0, ftg_self, ftg_opp]
            return OFF_ACTIONS[int(np.nanargmax(q))], dict(zip(OFF_ACTIONS, q.round(4), strict=True))
        q = np.array([self.Q_defend[t, mi, 1, ftg_self, ftg_opp], self.Q_foul[t, mi, 1, ftg_self, ftg_opp]])
        return DEF_ACTIONS[int(np.argmax(q))], dict(zip(DEF_ACTIONS, q.round(4), strict=True))
