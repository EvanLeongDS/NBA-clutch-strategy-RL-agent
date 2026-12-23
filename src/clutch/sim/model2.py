"""Simulator v2: the end-game model with two actual lineups, solved exactly for one matchup.

State (t, m, p, k, fs, fo, ts, to)
  t, m, p, fs, fo  as in v1: seconds left, margin for "self", who has the ball (0 self), fouls to give
  k                1 right after the offense called a timeout (ball advanced), else 0
  ts, to           timeouts left for self and the opponent: 0, 1, 2 (= 2 or more)

Offense actions
  first_look        run offense, take the first good look of any kind
  shoot2 / shoot3   hunt a 2 / a 3 from anyone;  rim mid corner3 above3  hunt one spot;
  star2 / star3     hunt a 2 / a 3 for the star
  hold2 / hold3 / hold_star2 / hold_star3   run the clock, then shoot
  run_out           dribble it out (shot clock off)
  timeout           advance the ball and set up; then choose again
Defense actions: defend, foul (whoever has it), foul_worst (wait for the worst free-throw shooter to
touch it, then foul; not useful with a foul to give)

A hunted shot is not available on demand. Looks arrive with per-second probabilities measured from
teams that needed that kind of shot; other looks are passed up; whatever has not come by the end of the
shot clock is a forced late shot. The opponent always follows the empirical coach policy, with its own
lineup's shooters. With both lineups fixed every event takes at least a second (a timeout moves k from 0
to 1), so one backward pass is exact.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from clutch.sim.matchup import IX, TYPES
from clutch.sim.model import MARGINS, NM, M, T, _ft_sequences, _per_margin

OFF2 = ("first_look", "shoot2", "shoot3", "rim", "mid", "corner3", "above3", "star2", "star3",
        "hold2", "hold3", "hold_star2", "hold_star3", "run_out", "timeout")
DEF2 = ("defend", "foul", "foul_worst")
ACTIONS2 = OFF2 + DEF2
HUNTS, HOLDS = OFF2[:9], OFF2[9:13]
RUN_OUT, TIMEOUT = OFF2.index("run_out"), OFF2.index("timeout")
GT24, B5_24, LE5, LATE, QUICK, PUTBACK = range(6)        # phases, in outcomes.PHASES order
N_PHASE, NT, DMAX, WAIT = 6, 3, 24, 8                    # WAIT: longest a defense waits for foul_worst
J2, J3 = np.arange(4), np.arange(4, 8)
ZONE_OF = np.arange(8) // 2
SHAPE = (NM, 2, 2, NT, NT)                               # (margin, fs, fo, ts, to)


def type_mask(action: str) -> np.ndarray:
    z, w = ZONE_OF, np.arange(8) % 2
    three = z >= 2
    return {
        "first_look": np.ones(8, bool), "shoot2": ~three, "shoot3": three,
        "rim": z == 0, "mid": z == 1, "corner3": z == 2, "above3": z == 3,
        "star2": ~three & (w == 0), "star3": three & (w == 0),
        "hold2": ~three, "hold3": three, "hold_star2": ~three & (w == 0), "hold_star3": three & (w == 0),
    }[action]


MASKS = np.stack([type_mask(a) for a in HUNTS + HOLDS])   # [13, 8]
# A hunt that finds nothing ends in a forced shot: the usual late mix of 2s or of 3s, whoever and wherever
# (not the spot being hunted). For first_look, a 2 or a 3 alike. Times the late shares, rows sum to 1.
_HAS2, _HAS3 = MASKS[:9, :4].any(1), MASKS[:9, 4:].any(1)
FORCED = np.stack([_HAS2] * 4 + [_HAS3] * 4, 1) / (_HAS2.astype(float) + _HAS3)[:, None]


def _expit(x):
    return 1 / (1 + np.exp(-x))


@dataclass
class Params2:
    """League-level tables, from sim2_params*.json."""
    policy_off: np.ndarray      # v1 coach policy [t, m_off, (shoot2, shoot3, hold2, hold3, run_out)]
    policy_def: np.ndarray      # [t, m_off, fd]
    p_to: np.ndarray            # turnover log-odds [shot clock off, m_off]
    p_inc: np.ndarray
    dur_inc: np.ndarray
    dur_hold_on: np.ndarray
    hold_off_u: np.ndarray
    dur_to: np.ndarray
    dur_foul: np.ndarray
    ot_win: float
    oreb_ft: float
    make: np.ndarray            # log-odds [zone, phase]
    foul: np.ndarray            # log-odds [2 or 3, phase]
    foul_zone: np.ndarray
    and1: np.ndarray
    oreb: np.ndarray
    make_ato: np.ndarray
    make_need3: float
    make_home: float
    foul_ato: float
    foul_need3: float
    hunt: np.ndarray            # [k, span, (2, 3, turnover), d] arrival per second, hunting
    look: np.ndarray            # [k, (2, 3, turnover), d] taking the first good look
    dur: np.ndarray             # [2 or 3, shot clock off, k, d] coaches' seconds to a shot
    noshot: np.ndarray          # [k, t]
    p_timeout: np.ndarray       # [t, trailing/tied/leading, timeouts left]
    p_putback: np.ndarray       # by trailing/tied/leading
    dur_putback: np.ndarray
    putback_zone: np.ndarray
    average_side: np.ndarray
    side_names: list = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict) -> Params2:
        a = np.array
        v1, o, tm = d["v1"], d["outcomes"], d["timing"]
        kinds, spans = ("live", "ato"), ("short", "long")
        p = np.clip(np.stack([_per_margin(v1["p_turnover"][s]) for s in ("False", "True")]), 1e-6, 1 - 1e-6)
        pad = lambda x: np.r_[x, np.zeros(DMAX + 1 - len(x))]     # noqa: E731
        return cls(
            policy_off=a(v1["policy_off"]), policy_def=a(v1["policy_def"]), p_to=np.log(p / (1 - p)),
            p_inc=a(v1["p_inc_foul"]), dur_inc=pad(a(v1["dur_inc_foul"])),
            dur_hold_on=pad(a(v1["dur_hold_on"])),
            hold_off_u=a(v1["hold_off_u"]), dur_to=pad(a(v1["dur_turnover"])), dur_foul=a(v1["dur_foul"]),
            ot_win=v1["ot_win"], oreb_ft=d["oreb_ft"],
            make=a(o["make"]), foul=a(o["foul"]), foul_zone=a(o["foul_zone"]), and1=a(o["and1"]),
            oreb=a(o["oreb"]), make_ato=a(o["make_ato"]), make_need3=o["make_need3"],
            make_home=o["make_home"],
            foul_ato=o["foul_ato"], foul_need3=o["foul_need3"],
            hunt=a([[[tm["hunt"][f"{k}|{s}|{e}"] for e in ("2", "3", "to")] for s in spans] for k in kinds]),
            look=a([[tm["look"][f"{k}|{e}"] for e in ("2", "3", "to")] for k in kinds]),
            dur=a([[[tm["dur"][f"{v}|{off}|{k}"] for k in kinds] for off in (False, True)] for v in (2, 3)]),
            noshot=a([tm["noshot"][k] for k in kinds]), p_timeout=a(tm["p_timeout"]),
            p_putback=a(tm["p_putback"]), dur_putback=a(tm["dur_putback"]),
            putback_zone=a(tm["putback_zone"]),
            average_side=a(d["average_side"]), side_names=list(d["side_names"]))


@dataclass(frozen=True)
class Scheme:
    """What a defense's scheme does to the looks it gives up, as multipliers (1 = the usual mix). There is
    no public label for zone defense, so this is a scenario to vary, not something fitted."""
    twos: float = 1.0           # how often a good look at a 2 arrives
    threes: float = 1.0         # ... at a 3
    rim: float = 1.0            # the rim's share of those 2s; mid-range gets the rest

    @classmethod
    def zone(cls, x: float) -> Scheme:
        """Zone of strength x: x more looks at 3s, x fewer at 2s, x less of the rim among the 2s."""
        return cls(twos=1 - x, threes=1 + x, rim=1 - x)


@dataclass
class Offense:
    """One team's attack against the other's defense, for N matchups at once."""
    make: np.ndarray        # [N, phase, k, need3, type]
    foul: np.ndarray        # [N, phase, k, need3, type]
    oreb: np.ndarray        # [N, zone]
    share: np.ndarray       # [N, type], sums to 1 within 2s and within 3s
    late: np.ndarray        # [N, type]
    putback: np.ndarray     # [N, type], sums to 1
    ft: np.ndarray          # [N, star / other]
    ft_fouled: np.ndarray
    ft_worst: np.ndarray
    catch_worst: np.ndarray  # P(the worst free-throw shooter gets the ball) per second
    tov: np.ndarray         # log-odds shift


def compile_offense(p: Params2, off: np.ndarray, dfn: np.ndarray) -> Offense:
    """off, dfn: side vectors [N, len(SIDE)] of the attacking and the defending lineup."""
    n = len(off)
    g = lambda s, prefix: s[:, [IX[f"{prefix}_{k}"] for k in TYPES]]              # noqa: E731
    three = ZONE_OF >= 2
    d_zone = dfn[:, [IX["d_rim"], IX["d_mid"], IX["d_corner3"], IX["d_above3"]]][:, ZONE_OF]
    base = p.make[ZONE_OF].T[None, :, None, None, :]                              # [1, phase, 1, 1, type]
    k = np.arange(2)[None, None, :, None, None]
    need = np.arange(2)[None, None, None, :, None]
    own = (g(off, "own") + d_zone + p.make_home * off[:, [IX["home"]]])[:, None, None, None, :]
    make = _expit(base + own + k * p.make_ato[three.astype(int)] + need * three * p.make_need3)
    sf = np.stack([off[:, IX[f"sf{v}_{w}"]] for v in (2, 3) for w in ("star", "other")], 1)
    sf = sf[:, (three * 2 + np.arange(8) % 2)]
    foul = _expit(p.foul[three.astype(int)].T[None, :, None, None, :] + p.foul_zone[ZONE_OF]
                  + sf[:, None, None, None, :] + k * p.foul_ato + need * three * p.foul_need3)
    # the choice model saw only shots that were not fouled; gross up to all attempts
    q = _expit(p.foul[three.astype(int), GT24] + p.foul_zone[ZONE_OF])
    shares = []
    for pre in ("share", "late"):
        s = g(off, pre) / (1 - q)
        s[:, :4] /= s[:, :4].sum(1, keepdims=True)
        s[:, 4:] /= s[:, 4:].sum(1, keepdims=True)
        shares.append(s)
    star = shares[0].reshape(n, 4, 2)
    star = star[:, :, 0] / star.sum(2)
    pb = np.stack([p.putback_zone * star, p.putback_zone * (1 - star)], 2).reshape(n, 8)
    return Offense(
        make=np.broadcast_to(make, (n, N_PHASE, 2, 2, 8)).copy(),
        foul=np.broadcast_to(foul, (n, N_PHASE, 2, 2, 8)).copy(),
        oreb=_expit(p.oreb + off[:, [IX["oreb"]]] + dfn[:, [IX["dreb"]]]), share=shares[0], late=shares[1],
        putback=pb, ft=off[:, [IX["ft_star"], IX["ft_other"]]], ft_fouled=off[:, IX["ft_fouled"]],
        ft_worst=off[:, IX["ft_worst"]],
        # the ball changes hands about every two seconds
        catch_worst=1 - np.sqrt(1 - np.clip(off[:, IX["touch_worst"]], 0, 0.95)),
        tov=off[:, IX["tov"]] + dfn[:, IX["d_tov"]])


def shot_phase(t, d, k) -> np.ndarray:
    """Phase of a shot d seconds into a possession that began with t left (k = after a timeout)."""
    t, d, k = np.broadcast_arrays(np.asarray(t), np.asarray(d), np.asarray(k))
    s = t - d
    return np.select([s <= 5, (t >= 24) & (d >= 18), (k == 0) & (d <= 6), s > 24],
                     [LE5, LATE, QUICK, GT24], B5_24)


# solver storage: value after a shot, by (phase slot, k); see _SLOT
_SLOTS = [("auto", 0), ("auto", 1), ("late", 0), ("late", 1), ("quick", 0), ("putback", 0)]


_SHIFT = {k: np.clip(np.arange(NM) + k, 0, NM - 1) for k in range(-6, 7)}


def _shift(a: np.ndarray, pts: int, p: int) -> np.ndarray:
    """a[margin, ...] after the team with the ball (p: 0 self, 1 opponent) scores pts."""
    return a if pts == 0 else a[_SHIFT[pts if p == 0 else -pts]]


def _use_foul(a: np.ndarray, p: int) -> np.ndarray:
    """a[margin, fs, fo, ...] once the defense has no foul to give (p = who has the ball)."""
    return a[:, :, [0, 0]] if p == 0 else a[:, [0, 0]]


class Solver2:
    """Exact values for one matchup. off_rule / def_rule: 'optimal', 'coach', or an integer array of
    action indices (OFF2 / DEF2) shaped [T + 1, 2 (k), *SHAPE] to evaluate a fixed policy."""

    def __init__(self, params: Params2, self_side: np.ndarray, opp_side: np.ndarray,
                 off_rule="optimal", def_rule="optimal", coach_timeouts: bool = False,
                 scheme: Scheme | None = None, allowed: tuple[str, ...] | None = None):
        """coach_timeouts: leave self's timeouts to the coaches' habits (for policies that know nothing about
        timeouts). scheme: how the opponent defends self. allowed: the only actions 'optimal' may use."""
        self.barred = [np.array([allowed is not None and a not in allowed for a in names])
                       for names in (OFF2, DEF2)]
        self.p, self.coach_timeouts, self.scheme = params, coach_timeouts, scheme or Scheme()
        a, b = np.atleast_2d(self_side), np.atleast_2d(opp_side)
        self.off = [compile_offense(params, a, b), compile_offense(params, b, a)]
        if self.scheme.rim != 1.0:
            for x in (self.off[0].share, self.off[0].late):
                x[:, :2] *= self.scheme.rim
                x[:, 2:4] *= (1 - x[:, :2].sum(1, keepdims=True)) / x[:, 2:4].sum(1, keepdims=True)
        self.off_rule, self.def_rule = off_rule, def_rule
        f = np.float32
        self.V = np.zeros((T + 1, 2, 2, *SHAPE), f)                      # [t, p, k, ...]
        self.Q_off = np.full((T + 1, len(OFF2), 2, *SHAPE), np.nan, f)   # self has the ball
        self.Q_def = np.full((T + 1, len(DEF2), 2, *SHAPE), np.nan, f)   # the opponent has it
        self.R = np.zeros((T + 1, 2, len(_SLOTS), 8, *SHAPE), f)         # right after a shot at t
        self.RF = np.zeros((T + 1, 2, 2, *SHAPE), f)                     # after a take foul (any / worst)
        self.W = np.zeros((T + 1, 2, *SHAPE), f)                         # after an offensive rebound
        w = np.where(MARGINS > 0, 1.0, np.where(MARGINS < 0, 0.0, params.ot_win))
        self.end = np.broadcast_to(w[:, None, None, None, None], SHAPE).astype(f)
        self.V[0] = self.W[0] = self.end
        self._hunts = [[self._hunt_weights(k, s) for s in (0, 1)] for k in (0, 1)]
        self._waits = [self._wait_weights(k) for k in (0, 1)]

    # -- timing tables ------------------------------------------------------------------------
    def _hunt_weights(self, k: int, span: int):
        """Per hunt: P(shot of type j in second d), P(turnover in second d), P(still going after d)."""
        p, o = self.p, self.off[0]
        rate = np.zeros((len(HUNTS), DMAX + 1, 8))
        tov = np.zeros((len(HUNTS), DMAX + 1))
        looks = np.array([self.scheme.twos, self.scheme.threes, 1.0])[:, None]
        for i in range(len(HUNTS)):
            h = (p.look[k] if i == 0 else p.hunt[k, span]) * looks
            rate[i] = h[(ZONE_OF >= 2).astype(int)].T * o.share[0] * MASKS[i]
            tov[i] = h[2] * np.exp(o.tov[0])
        alive = np.cumprod(1 - rate.sum(2) - tov, axis=1)
        before = np.c_[np.ones(len(HUNTS)), alive[:, :-1]]
        return rate * before[:, :, None], tov * before, alive

    def _wait_weights(self, k: int):
        """foul_worst: P(foul him in second d), P(the offense shoots type j first), P(neither by WAIT).
        Returned for an offense that attacks (tied or trailing) and one that just holds the ball."""
        o, out = self.off[1], []
        h = self.p.look[k][(ZONE_OF >= 2).astype(int)].T * o.share[0]              # [d, type]
        for attack in (1.0, 0.0):
            c, r = np.full(WAIT + 1, o.catch_worst[0]), h[: WAIT + 1] * attack
            c[0], r[0] = 0.0, 0.0
            r = r * (1 - c)[:, None]
            alive = np.cumprod(1 - c - r.sum(1))
            before = np.r_[1.0, alive[:-1]]
            out.append((c * before, r * before[:, None], alive[-1]))
        return out

    # -- values right after an event at t -----------------------------------------------------
    def _trip(self, n, pct, flip, reb, p):
        """n free throws; flip = value once the other team has the ball, reb = after a live last miss."""
        pct = float(pct)
        return sum(np.float32(prob) * _shift(flip if last else reb, made, p)
                   for prob, made, last in _ft_sequences(n, pct))

    def _after_events(self, t: int) -> None:
        prm, V = self.p, self.V
        prev = max(t - 1, 0)
        for p in (0, 1):
            o = self.off[p]
            flip = V[t, 1 - p, 0]
            keep_r, flip_r = self.W[prev, p], V[prev, 1 - p, 0]
            reb_ft = prm.oreb_ft * keep_r + (1 - prm.oreb_ft) * flip_r
            flip_z, reb_ft_z = _use_foul(flip, p), _use_foul(reb_ft, p)
            miss = [o.oreb[0, z] * keep_r + (1 - o.oreb[0, z]) * flip_r for z in range(4)]
            two, three = _shift(flip, 2, p), _shift(flip, 3, p)
            need_row = np.zeros(NM, int)
            if t <= 24:
                need_row[M - 3 if p == 0 else M + 3] = 1                    # offense down exactly 3
            base = GT24 if t > 24 else (B5_24 if t > 5 else LE5)
            phases = {"auto": base, "late": LATE if t > 5 else LE5, "quick": QUICK if t > 5 else LE5,
                      "putback": PUTBACK}
            ph = [phases[s] for s, _ in _SLOTS]
            ks = [k for _, k in _SLOTS]
            f = o.make[0][ph, ks][:, need_row]                              # [slot, margin, type]
            q = o.foul[0][ph, ks][:, need_row]
            trips = {(v, w): self._trip(v, o.ft[0, w], flip_z, reb_ft_z, p) for v in (2, 3) for w in (0, 1)}
            for j in range(8):
                z, who, v = ZONE_OF[j], j % 2, 2 if j < 4 else 3
                ft, a1 = o.ft[0, who], prm.and1[z]
                made = two if v == 2 else three
                bonus = ft * _shift(flip_z, v + 1, p) + (1 - ft) * _shift(reb_ft_z, v, p)
                good = (1 - a1) * made + a1 * bonus
                line = trips[v, who]
                fj, qj = f[:, :, j][:, :, None, None, None, None], q[:, :, j][:, :, None, None, None, None]
                self.R[t, p, :, j] = qj * line + (1 - qj) * (fj * good + (1 - fj) * miss[z])
            keep = _use_foul(V[t, p, 0], p)
            for i, pct in enumerate((o.ft_fouled[0], o.ft_worst[0])):
                shots = self._trip(2, pct, flip, reb_ft, p)
                if p == 0:      # defense = opponent, fo is axis 2
                    self.RF[t, p, i, :, :, 0], self.RF[t, p, i, :, :, 1] = shots[:, :, 0], keep[:, :, 1]
                else:
                    self.RF[t, p, i, :, 0], self.RF[t, p, i, :, 1] = shots[:, 0], keep[:, 1]
            # offensive rebound: an immediate putback, or a new possession
            d = np.arange(1, len(prm.dur_putback))
            pb = np.tensordot(prm.dur_putback[1:], np.tensordot(
                self.R[np.maximum(t - d, 0), p, 5], o.putback[0], axes=(1, 0)), axes=(0, 0))
            side = np.sign(MARGINS if p == 0 else -MARGINS) + 1
            pq = prm.p_putback[side][:, None, None, None, None]
            if t:
                self.W[t, p] = pq * pb + (1 - pq) * V[t, p, 0]

    # -- one time step ---------------------------------------------------------------------------
    def _coach_like(self, t: int, p: int, k: int, rsel, to_val, want_star: bool):
        """Values of shoot2, shoot3, hold2, hold3 (and star holds) with v1's clock model."""
        prm, o = self.p, self.off[p]
        off = t < 24
        dn = rsel.shape[0]
        d = np.arange(1, dn + 1)
        w = np.zeros((6, dn, 8))
        for vi, js in enumerate((J2, J3)):
            pm = prm.dur[vi, int(off), k][1:].copy()
            pm = np.r_[pm[: dn - 1], pm[dn - 1:].sum()]                     # shots can't outlast the clock
            w[vi][:, js] = pm[:, None] * o.share[0, js]
            if off:
                u = np.arange(min(len(prm.hold_off_u), t))
                pu = prm.hold_off_u[u]
                hd = np.zeros(dn)
                hd[t - u - 1] = pu / pu.sum()
            else:
                hd = prm.dur_hold_on[1:][: len(d)].copy()
                hd = hd / hd.sum()
            w[2 + vi][:, js] = hd[:, None] * o.late[0, js]
            star = o.late[0, js] * (js % 2 == 0)
            w[4 + vi][:, js] = hd[:, None] * star / star.sum()
        n = 6 if want_star else 4
        shot = np.tensordot(w[:n].reshape(n, -1).astype(np.float32), rsel.reshape(dn * 8, -1), axes=(1, 0))
        shot = shot.reshape(n, *SHAPE)
        m_off = np.arange(NM) if p == 0 else np.arange(NM)[::-1]
        pt = _expit(prm.p_to[int(off)][m_off] + o.tov[0])[:, None, None, None, None]
        ns = prm.noshot[k, t]
        return pt * to_val + (1 - pt) * ((1 - ns) * shot + ns * self.end)

    def _hunt_values(self, t: int, k: int, rsel, vflip):
        prm = self.p
        shot, tov, alive = self._hunts[k][int(t >= 14)]
        dn = rsel.shape[0]                                                  # min(t, 24)
        w = shot[:, 1:dn + 1].copy()
        wt = tov[:, 1:dn + 1].copy()
        left = alive[:, dn - 1]                                             # nothing yet after dn - 1 seconds
        o = self.off[0]
        late = o.late[0] * FORCED
        lost = np.minimum(prm.noshot[k, t] / np.maximum(left, 1e-9), 1.0) if t < 24 else np.zeros(len(HUNTS))
        w[:, -1] = (left * (1 - lost))[:, None] * late                      # forced at the horn
        wt[:, -1] = 0.0
        q = np.tensordot(w.reshape(len(HUNTS), -1).astype(np.float32), rsel.reshape(dn * 8, -1), axes=(1, 0))
        q = q + wt.astype(np.float32) @ vflip.reshape(dn, -1)
        q = q + (left * lost)[:, None] * self.end.reshape(1, -1)
        return q.reshape(len(HUNTS), *SHAPE)

    def _step(self, t: int, p: int, k: int, full: bool = True):
        prm, V = self.p, self.V
        d = np.arange(1, min(t, DMAX) + 1)
        ph = shot_phase(t, d, k)
        slot = np.select([ph == LATE, ph == QUICK], [2 + k, 4], k)
        rsel = self.R[t - d, p, slot]                                       # [d, type, *SHAPE]
        vflip = V[t - d, 1 - p, 0]
        dt = np.arange(1, DMAX + 1)
        to_val = np.tensordot(prm.dur_to[1:], V[np.maximum(t - dt, 0), 1 - p, 0], axes=(0, 0))
        fd = np.arange(1, len(prm.dur_foul))
        foul = np.tensordot(prm.dur_foul[1:], self.RF[np.maximum(t - fd, 0), p, 0], axes=(0, 0))
        inc = np.tensordot(prm.dur_inc[1:], self.RF[np.maximum(t - dt, 0), p, 0], axes=(0, 0))
        m_off = np.arange(NM) if p == 0 else np.arange(NM)[::-1]
        pi = np.zeros(SHAPE)
        pi_m = prm.p_inc[t][m_off][:, None, None, None]
        if p == 0:
            pi[:, :, 0] = pi_m
        else:
            pi[:, 0] = pi_m
        c = self._coach_like(t, p, k, rsel, to_val, want_star=p == 0 and full)
        po = prm.policy_off[t][m_off]
        qc = np.einsum("mi,im...->m...", po[:, :4], c[:4]) + po[:, 4][:, None, None, None, None] * self.end
        qc = pi * inc + (1 - pi) * qc
        pf = np.empty(SHAPE)
        for f in (0, 1):
            x = prm.policy_def[t][m_off, f][:, None, None, None]
            if p == 0:
                pf[:, :, f] = x
            else:
                pf[:, f] = x
        coach = pf * foul + (1 - pf) * qc
        if not full:
            return None, coach
        if p == 0:
            q = np.full((len(OFF2), *SHAPE), np.nan)
            q[:9] = self._hunt_values(t, k, rsel, vflip)
            q[9:13] = c[2:6]
            if t < 24:
                q[RUN_OUT] = self.end
            q[: RUN_OUT + 1] = pi * inc + (1 - pi) * q[: RUN_OUT + 1]
            q[: RUN_OUT + 1] = pf * foul + (1 - pf) * q[: RUN_OUT + 1]
            if k == 0:
                q[TIMEOUT][..., 1:, :] = V[t, 0, 1][..., :-1, :]
            return q, coach
        # the opponent attacks: self may defend, foul whoever has it, or wait for the worst shooter
        wd = np.arange(1, WAIT + 1)
        idx = np.maximum(t - wd, 0)
        ph = shot_phase(t, np.minimum(wd, t), k)
        r_wait = self.R[idx, 1, np.select([ph == LATE, ph == QUICK], [2 + k, 4], k)]
        vals = []
        for catch, shot, left in self._waits[k]:
            shot = shot[1:] * (wd <= t)[:, None]
            v = np.tensordot(catch[1:], self.RF[idx, 1, 1], axes=(0, 0)) \
                + np.tensordot(shot.reshape(-1), r_wait.reshape(WAIT * 8, -1), axes=(0, 0)).reshape(SHAPE) \
                + left * self.RF[max(t - WAIT, 0), 1, 0]
            vals.append(v + (1 - catch[1:].sum() - shot.sum() - left) * self.end)
        attacks = (MARGINS >= 0)[:, None, None, None, None]         # self not behind: offense not ahead
        q = np.stack([qc, foul, np.where(attacks, vals[0], vals[1])])
        q[2][:, 1] = np.nan                                         # with a foul to give: same as foul
        return q, coach

    def _pick(self, q, coach, rule, t, k):
        if isinstance(rule, str):
            return coach if rule == "coach" else np.nanmax(q, axis=0)
        return np.take_along_axis(q, rule[t, k][None].astype(int), axis=0)[0]

    def solve(self, t_max: int = T) -> Solver2:
        """Fill V (and Q, unless both rules are 'coach') for t = 1 .. t_max."""
        prm = self.p
        full = [not (isinstance(r, str) and r == "coach") for r in (self.off_rule, self.def_rule)]
        self._after_events(0)
        side_self, side_opp = np.sign(MARGINS) + 1, np.sign(-MARGINS) + 1
        for t in range(1, t_max + 1):
            for k in (1, 0):
                q, coach = self._step(t, 0, k, full[0])
                if self.barred[0].any():
                    q[self.barred[0]] = np.nan
                v = self._pick(q, coach, self.off_rule, t, k)
                if k == 0 and (self.coach_timeouts
                               or isinstance(self.off_rule, str) and self.off_rule == "coach"):
                    pt = prm.p_timeout[t][side_self][:, None, None, :, None]        # by own timeouts left
                    after = np.concatenate([v[..., :1, :], self.V[t, 0, 1][..., :-1, :]], axis=-2)
                    v = pt * after + (1 - pt) * v
                self.V[t, 0, k] = v
                if full[0]:
                    self.Q_off[t, :, k] = q
                q, coach = self._step(t, 1, k, full[1])
                if self.barred[1].any():
                    q[self.barred[1]] = np.nan
                v = self._pick(q, coach, self.def_rule, t, k)
                if k == 0:                                                  # the opponent may call one
                    pt = prm.p_timeout[t][side_opp][:, None, None, None, :]
                    nxt = self.V[t, 1, 1]
                    after = np.concatenate([v[..., :1], nxt[..., :-1]], axis=-1)
                    v = pt * after + (1 - pt) * v
                    q = pt[None] * after[None] + (1 - pt[None]) * q if full[1] else None
                self.V[t, 1, k] = v
                if full[1]:
                    self.Q_def[t, :, k] = q
            self._after_events(t)
        return self

    def value(self, t, m, has_ball, fs=0, fo=0, ts=1, to=1, k=0) -> float:
        return float(self.V[t, 0 if has_ball else 1, k, int(np.clip(m, -M, M)) + M, fs, fo, ts, to])

    def actions(self, t, m, has_ball, fs=0, fo=0, ts=1, to=1, k=0) -> dict[str, float]:
        ix = (k, int(np.clip(m, -M, M)) + M, fs, fo, ts, to)
        q, names = (self.Q_off, OFF2) if has_ball else (self.Q_def, DEF2)
        v = q[(t, slice(None), *ix)]
        return {n: float(x) for n, x in zip(names, v, strict=True) if not np.isnan(x)}
