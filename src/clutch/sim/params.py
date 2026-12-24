"""Estimate simulator parameters from the parsed games in data/processed and save them to JSON.

    python -m clutch.sim.params                    # fit on all seasons except the holdout
    python -m clutch.sim.params --include-holdout  # final refit for predicting future games

How possessions are read:
  - a trailing defense facing a leader with the shot clock off almost always goes after the ball. Such a
    possession counts as a chase whatever ended it: the foul, a steal, or a layup before the foul came
  - against a team that is tied or behind, only the deliberate fouls that came before the shot can be seen.
    How often teams try, and how long it takes them, is worked back from the usual time to a shot
  - pace, time to a foul, shot quality and the make rate of rushed shots depend on the clock and the score
  - after an offensive rebound a team shoots again at once or resets quickly; it does not start over

Outlier handling (so the model reflects how games are played *now*):
  - only games that pass segments.usable_games (clean parse, not the bubble)
  - possessions that start or end at an inferred boundary are skipped
  - seasons are weighted by recency: weight = 0.5 ** (seasons_ago / half_life)
  - the holdout season (default 2025-26) is never used for fitting
"""

from __future__ import annotations

import argparse
import json
import logging
from itertools import product

import numpy as np
import pandas as pd

from clutch import config
from clutch.features import labels, segments
from clutch.features.segments import usable_games
from clutch.sim.model import foul_race, not_yet, shot_seconds

log = logging.getLogger(__name__)

PARAMS_PATH = config.PROCESSED_DIR / "sim_params.json"
T_MAX = 120
M_MAX = 15
MAX_DUR = 24       # longest possession / time-to-shot modeled (seconds)
MAX_FOUL_DUR = 8   # longest time-to-foul modeled (shot clock on)
OFF_ACTIONS = ["shoot2", "shoot3", "hold2", "hold3", "run_out"]
SHOT_BUCKETS = ["gt24", "5_24", "le5"]   # game clock at the shot: >24s, 5-24s, <=5s
TEMPOS = ["normal", "late"]               # late = the shot that ends a hold
RUSH = 4          # a team that gets the ball with this many whole seconds left, or fewer, rushes its shot
# pace cells: seconds left when the possession starts x offense margin. Upper edges; one more cell above
PACE_T = [1, 2, 3, 7, 13, 23, 34, 49, 69]
PACE_M = [-7, -4, -1, 0, 3]
FOUL_T = [4, 9, 23]                       # time-to-foul cells
CHASE_T = [4, 9]                          # chase cells: up to 4 s left, 5-9, 10-23
CHASE_EVENTS = ("foul", "turnover", "shot")
MAX_CHASE = 23
HOLD_T = 34                               # holds that begin with 24-34 s left have their own timing
PUTBACK = 3                               # seconds: a shot this soon after an offensive rebound
RESET_EVENTS = ("shot2", "shot3", "turnover", "foul")
K_PACE = 25.0      # pseudo-observations for pace smoothing
# policy cells: time buckets (by floor of the clock at possession start)
# (finest around 24-36 s, where a leader's hold starts to reach the buzzer and fouling takes over)
POLICY_T_EDGES = [-1, 3, 6, 9, 12, 18, 23, 25, 27, 30, 35, 41, 48, 60, 90, 120]
K_SMOOTH = 10.0    # pseudo-observations for policy smoothing
K_RATE = 50.0      # pseudo-observations for shot-rate smoothing
NOSHOT_T_EDGES = [1, 2, 3, 5, 8, 12, 23]   # no-shot rate groups: t = 1, 2, 3, 4-5, 6-8, 9-12, 13-23

def season_weights(seasons: list[str], half_life: float) -> dict[str, float]:
    ref = max(int(s[:4]) for s in seasons)
    return {s: 0.5 ** ((ref - int(s[:4])) / half_life) for s in seasons}


def shot_bucket(clock: np.ndarray) -> np.ndarray:
    return np.where(clock > 24, "gt24", np.where(clock > 5, "5_24", "le5"))


def logit(p):
    return np.log(p) - np.log1p(-np.asarray(p, float))


def shift(y, base, w, k: float = 25.0) -> float:
    """The log-odds shift that makes `base` (probabilities) match outcomes y on average, pulled toward zero
    as if k typical outcomes had shown no shift."""
    y, w = np.asarray(y, float), np.asarray(w, float)
    b = logit(np.clip(np.asarray(base, float), 1e-6, 1 - 1e-6))
    x = 0.0
    for _ in range(50):
        p = 1 / (1 + np.exp(-(b + x)))
        info = (w * p * (1 - p)).sum()
        x += ((w * (y - p)).sum() - 0.2 * k * x) / (info + 0.2 * k)
    return float(x)


def rush_shift(made, usual, w, start) -> np.ndarray:
    """Log-odds shift of a rushed shot's make rate by whole seconds left when the team got the ball (under 2,
    2, 3, 4), each second pulled toward all of them together."""
    made, usual, w = (np.asarray(x, float) for x in (made, usual, w))
    sec = np.clip(np.floor(np.asarray(start, float)), 1, RUSH).astype(int)
    parent = shift(made, usual, w)
    base = 1 / (1 + np.exp(-logit(usual) - parent))
    cells = [shift(made[sec == i], base[sec == i], w[sec == i]) for i in range(1, RUSH + 1)]
    return np.minimum(parent + np.array(cells), 0.0)


def _wmean(x, w, prior=None, k=0.0) -> float:
    x, w = np.asarray(x, float), np.asarray(w, float)
    if prior is None:
        return float((x * w).sum() / w.sum())
    return float(((x * w).sum() + k * prior) / (w.sum() + k))


def _pmf(values, w, lo: int, hi: int) -> list[float]:
    """Weighted histogram of integer values clipped to [lo, hi], as a pmf over 0..hi."""
    v = np.clip(np.floor(np.asarray(values, float)).astype(int), lo, hi)
    p = np.bincount(v, weights=np.asarray(w, float), minlength=hi + 1)[: hi + 1]
    return (p / p.sum()).tolist()


def pace_cell(t, m) -> tuple[np.ndarray, np.ndarray]:
    return np.searchsorted(PACE_T, t), np.searchsorted(PACE_M, m)


def elapsed(start, clock, hi: int = MAX_DUR) -> np.ndarray:
    """Seconds on the simulator's whole-second clock between two real clock readings (at least 1)."""
    return np.clip(np.floor(np.asarray(start, float)) - np.floor(np.asarray(clock, float)), 1, hi).astype(int)


def _pace(d, tb, g, group, w, n_groups: int, hi: int = MAX_DUR) -> np.ndarray:
    """P(seconds to the shot | group, time cell, margin cell), [group, time, margin, d]. Each cell is
    smoothed toward the same cell over all groups, and that toward the time cell."""
    d, tb, g, group, w = (np.asarray(x) for x in (d, tb, g, group, w))
    n_t, n_m = len(PACE_T) + 1, len(PACE_M) + 1
    count = np.zeros((n_groups, n_t, n_m, hi + 1))
    np.add.at(count, (group, tb, g, d), w)
    norm = lambda x: x / np.maximum(x.sum(-1, keepdims=True), 1e-9)        # noqa: E731
    by_t = norm(count.sum((0, 2)) + 1e-9 * count.sum((0, 1, 2)))[:, None]
    by_tm = norm(count.sum(0) + K_PACE * by_t)
    return norm(count + K_PACE * by_tm)


def _chase(p: pd.DataFrame) -> dict:
    """What happens once a trailing defense goes after a leader with the shot clock off: per second, the
    chance of a foul, a turnover or an early shot, given nothing has happened yet."""
    c = p[labels.chase_state(p.start_clock, p.margin_start) & ~labels.stayed_home(p)]
    fouled = (c.def_action != "defend") | (c.off_action == "other")
    shot = c.off_action.isin(["shoot2", "shoot3", "hold"])
    event = np.select([fouled, c.off_action == "turnover", shot], [0, 1, 2], 3)      # 3: the clock ran out
    clock = np.select([fouled, shot], [c.first_def_foul_clock.fillna(c.end_clock), c.first_attempt_clock],
                      c.end_clock)
    d, w = elapsed(c.start_clock, clock, MAX_CHASE), c.w.to_numpy(float)
    tb, g = np.searchsorted(CHASE_T, c.t), (c.margin_start >= 4).to_numpy().astype(int)
    hits = np.zeros((len(CHASE_T) + 1, 2, len(CHASE_EVENTS), MAX_CHASE + 1))
    risk = np.zeros((len(CHASE_T) + 1, 2, MAX_CHASE + 1))
    ok = event < 3
    np.add.at(hits, (tb[ok], g[ok], event[ok], d[ok]), w[ok])
    np.add.at(risk, (tb, g, d), w)
    risk = risk[..., ::-1].cumsum(-1)[..., ::-1]
    out = np.zeros_like(hits)
    for cell in np.ndindex(risk.shape[:2]):
        r, h = risk[cell], hits[cell]
        last = max(int((r >= 40).sum()) - 1, 2)       # few chases last longer: pool every later second
        for sec in range(1, MAX_CHASE + 1):
            a, b = (last, MAX_CHASE) if sec >= last else (max(sec - 1, min(sec, 2)), sec + min(sec - 1, 1))
            out[cell][:, sec] = h[:, a: b + 1].sum(1) / max(r[a: b + 1].sum(), 1e-9)
    # a leader nobody chases still loses the ball now and then: seconds 8 and on, when most have given up
    late = p[(p.t >= 14) & (p.t <= 23) & p.margin_start.between(4, 10) & (p.def_action == "defend")
             & (p.start_clock - p.end_clock > 8)]
    held = (late.start_clock - late.end_clock - 8).clip(lower=0)
    lost = (late.off_action == "turnover") & (late.end_clock > 1)
    return {"hazard": out.round(6).tolist(), "n": len(c),
            "stay_turnover": float((late.w * lost).sum() / (late.w * held).sum())}


def _chases_with_shot_clock(pol_def: np.ndarray, p_inc: np.ndarray, hazard: np.ndarray) -> None:
    """With the shot clock on, only an early foul (6 s) shows that a trailing defense went after the ball.
    Doing so is the same act as with the shot clock off, so P(chase) = P(early foul) / P(early foul | chase).
    Turns P(early foul) into P(chase) in pol_def, and takes the fouls that a chase brings later out of the
    incidental ones in p_inc. Both arrays are changed in place."""
    for m in range(M_MAX + 1, 2 * M_MAX + 1):
        h = hazard[-1, int(m - M_MAX >= 4)]
        foul = h[0] * np.r_[1.0, np.cumprod(1 - h.sum(0))[:-1]]
        early, later = foul[:7].sum(), foul[7:].sum()
        seen = pol_def[24:, m].copy()
        pol_def[24:, m] = np.minimum(seen / early, 0.98)
        c = pol_def[24:, m, 0]
        p_inc[24:, m] = np.clip((p_inc[24:, m] * (1 - seen[:, 0]) - c * later) / (1 - c), 0, 0.9)


def _tries_to_foul(fouls: pd.DataFrame, secs: np.ndarray, pol_def: np.ndarray, pol_off: np.ndarray,
                   timing: tuple[np.ndarray, np.ndarray, np.ndarray], p_noshot: np.ndarray) -> list:
    """A deliberate foul on a team that is tied or behind shows only if it beats the shot. Returns the seconds
    to the foul had no shot come first [time cell, d], and turns P(fouled first) in pol_def into P(tried to
    foul), in place. fouls: the ones seen, after secs seconds; timing: see model.shot_seconds."""
    cells, w = np.searchsorted(FOUL_T, np.arange(T_MAX + 1)), fouls.w.to_numpy(float)
    margin = np.arange(M_MAX + 1)                                   # index: 15 or more behind ... tied
    shots = np.zeros((T_MAX + 1, len(margin), MAX_DUR + 1))
    for t in range(1, T_MAX + 1):
        by_cell = shot_seconds(timing[0][:, np.searchsorted(PACE_T, t)], *timing[1:], t)
        mix = pol_off[t, margin, :4] / pol_off[t, margin, :4].sum(1, keepdims=True)
        shots[t] = np.einsum("ma,amd->md", mix, by_cell[:, np.searchsorted(PACE_M, margin - M_MAX)])
    still = np.stack([not_yet(s, ns) for s, ns in zip(shots, p_noshot, strict=True)])[..., : MAX_FOUL_DUR + 1]
    t, m = fouls.t.to_numpy(), fouls.m.to_numpy() + M_MAX
    parent, out = np.array(_pmf(secs, w, 1, MAX_FOUL_DUR)), []
    for cell in range(len(FOUL_T) + 1):
        i = cells[t] == cell
        room = np.arange(MAX_FOUL_DUR + 1) <= (FOUL_T[cell] - 1 if cell < len(FOUL_T) else MAX_FOUL_DUR)
        c = np.bincount(secs[i], w[i], MAX_FOUL_DUR + 1) + K_SMOOTH * parent * room / (parent * room).sum()
        c = c / np.maximum(np.average(still[t[i], m[i]], axis=0, weights=w[i]), 0.05) if i.any() else c
        out.append(c / c.sum())
    for t in range(1, T_MAX + 1):
        first = foul_race(out[cells[t]], shots[t], p_noshot[t], t)[0].sum(1)
        pol_def[t, margin] = np.minimum(pol_def[t, margin] / first[:, None], 0.98)
    return [x.tolist() for x in out]


def _band(m: np.ndarray) -> np.ndarray:
    """Coarser margin groups used as the smoothing parent of each margin cell."""
    return np.select([m <= -7, m <= -4, m == -3, m <= -1, m == 0, m <= 2, m == 3, m <= 6],
                     [-7, -4, -3, -1, 0, 1, 3, 4], 7)


def _t_bucket(t: np.ndarray) -> np.ndarray:
    return np.digitize(t, POLICY_T_EDGES[1:], right=True)


def _smoothed_policy(df: pd.DataFrame, cats: list[str], extra: str | None = None) -> np.ndarray:
    """Empirical P(category | time bucket, margin[, extra]) with hierarchical shrinkage
    cell -> margin band -> time bucket -> overall. Returns [t=0..120, m=-15..15(, extra), cat]."""
    n_tb = len(POLICY_T_EDGES) - 1
    extras = [0, 1] if extra else [None]
    out = np.zeros((T_MAX + 1, 2 * M_MAX + 1, len(extras), len(cats)))
    overall = np.array([df.loc[df.cat == c, "w"].sum() for c in cats]) + 1e-9
    overall /= overall.sum()
    for tb in range(n_tb):
        d_tb = df[df.tb == tb]

        def smooth(sub, prior):
            counts = np.array([sub.loc[sub.cat == c, "w"].sum() for c in cats])
            return (counts + K_SMOOTH * prior) / (counts.sum() + K_SMOOTH)

        p_tb = smooth(d_tb, overall)
        ts = [t for t in range(T_MAX + 1) if _t_bucket(np.array([t]))[0] == tb]
        for ei, e in enumerate(extras):
            d_e = d_tb if e is None else d_tb[d_tb[extra] == e]
            p_e = smooth(d_e, p_tb)
            for mi, m in enumerate(range(-M_MAX, M_MAX + 1)):
                mc = int(np.clip(m, -10, 10))
                p_band = smooth(d_e[d_e.band == _band(np.array([mc]))[0]], p_e)
                p_cell = smooth(d_e[d_e.m == mc], p_band)
                out[ts, mi, ei, :] = p_cell
    return out if extra else out[:, :, 0, :]


def fetch_data(seasons: list[str]) -> dict[str, pd.DataFrame]:
    """Every table the fit needs, from data/processed (the files the database is loaded from), so refitting
    needs no database. labels.label gives the same labels as staging.possession_labels."""
    folder = config.PROCESSED_DIR
    games = usable_games()
    games = games[games.season.isin(seasons)]
    cols = [*labels.COLUMNS, "first_fga_clock", "last_fga_clock"]
    p = pd.read_parquet(folder / "possessions.parquet", columns=cols,
                        filters=[("period", ">=", 4), ("start_clock", "<=", T_MAX)])
    p = p[~p.inferred_start & (p.end_reason != "inferred") & (p.margin_start.abs() <= M_MAX)]
    p = labels.label(p.merge(games[["game_id", "season"]], on="game_id"))
    p["shot_clock_off"] = p.start_clock < 24
    p["secs_to_attempt"] = p.start_clock - p.first_attempt_clock
    p["secs_to_def_foul"] = p.start_clock - p.first_def_foul_clock
    close = p[p.margin_start.abs() <= config.CLUTCH_MARGIN]

    e = pd.read_parquet(
        folder / "events.parquet",
        columns=["game_id", "poss_num", "event_num", "clock", "team_id", "etype", "shot_value", "shot_made",
                 "ft_of", "ft_kind", "ft_foul_subtype", "rebound_kind", "rebound_shot_value"],
        filters=[("period", ">=", 4), ("clock", "<=", T_MAX), ("etype", "in", ["fg", "ft", "rebound"])])
    e = e.merge(close[["game_id", "poss_num", "season", "offense_team_id", "def_action"]],
                on=["game_id", "poss_num"]).sort_values(["game_id", "event_num"])
    own = e[e.team_id == e.offense_team_id]
    fg, ft = own[own.etype == "fg"], own[(own.etype == "ft") & (own.ft_kind == "normal")]
    # a miss at the buzzer is logged as a "team rebound" for the offense, so the last 3 seconds say nothing
    rb = e[(e.etype == "rebound") & e.rebound_kind.isin(["off", "def"]) & (e.clock >= 3)]

    # the first attempt of each defended clutch possession whose offense chose to shoot (normal tempo) or
    # to hold (late tempo); 'fouled' = a shooting foul on a miss
    first = fg.drop_duplicates(["game_id", "poss_num"])[["game_id", "poss_num", "shot_made"]]
    s = close[(close.def_action == "defend") & close.off_action.isin(["shoot2", "shoot3", "hold"])]
    s = s.merge(first, on=["game_id", "poss_num"], how="left")
    shots = pd.DataFrame({
        "season": s.season, "game_id": s.game_id, "shot_value": s.first_attempt_value,
        "clock": s.first_attempt_clock, "start": s.start_clock, "margin": s.margin_start,
        "tempo": np.where(s.off_action == "hold", "late", "normal"),
        "fouled": s.first_fga_clock.isna() | (s.first_fga_clock < s.first_attempt_clock),
        "fg_made": s.shot_made.astype("boolean").fillna(False).astype(bool)})
    made = fg[fg.shot_made.astype(bool)]
    and1 = ft[(ft.ft_of == 1) & (ft.ft_foul_subtype == "Shooting")]
    # what follows an offensive rebound, and how long a missed shot takes to be rebounded
    seg = segments.load()
    seg = seg[seg.season.isin(seasons) & (seg.m.abs() <= config.CLUTCH_MARGIN) & (seg.start >= 1)]
    seg = seg.sort_values(["game_id", "poss_num", "seg"])
    follows = seg.groupby(["game_id", "poss_num"])[["kind", "start"]].shift(-1)
    own_reb = seg[(seg.outcome == "shot") & ~seg.made & (follows.kind == "orb")]
    d_reb = close[(close.end_reason == "dreb") & close.last_fga_clock.notna()]
    reb_time = pd.concat([
        pd.DataFrame({"season": own_reb.season, "game_id": own_reb.game_id, "off": True,
                      "secs": elapsed(own_reb.end, follows.start[own_reb.index], 5)}),
        pd.DataFrame({"season": d_reb.season, "game_id": d_reb.game_id, "off": False,
                      "secs": elapsed(d_reb.last_fga_clock, d_reb.end_clock, 5)})])
    orb = seg[(seg.kind == "orb") & seg.outcome.isin(["shot", "turnover", "foul"])]
    orb = pd.DataFrame({"season": orb.season, "game_id": orb.game_id, "start": orb.start,
                        "side": np.sign(orb.m).astype(int) + 1, "outcome": orb.outcome, "value": orb.value,
                        "made": orb.made, "fouled": orb.fouled, "secs": elapsed(orb.start, orb.end)})
    dq = pd.read_parquet(folder / "dq.parquet")
    info = pd.read_parquet(folder / "games.parquet", columns=["game_id", "season", "bubble"])
    good = usable_games(bubble=True).game_id
    q = info[info.game_id.isin(dq.game_id)].assign(ok=lambda x: x.game_id.isin(good))
    q["bubble"] = q.bubble.astype(bool)
    q = q.assign(games=1, failed_quality=~q.ok, used=q.ok & ~q.bubble, bubble=q.ok & q.bubble)
    screen = q.groupby("season")[["games", "failed_quality", "bubble", "used"]].sum().reset_index()
    out = {
        "shots": shots, "made_fg": made[["season", "game_id", "poss_num", "shot_value", "clock"]],
        "and1_ft": and1[["game_id", "poss_num", "clock"]].rename(columns={"clock": "ft_clock"}),
        "fts": pd.DataFrame({"season": ft.season, "game_id": ft.game_id, "made": ft.shot_made.astype(bool),
                             "intentional": ft.def_action != "defend"}),
        "rebounds": pd.DataFrame({"season": rb.season, "game_id": rb.game_id, "v": rb.rebound_shot_value,
                                  "off": rb.rebound_kind == "off"}),
        "orb": orb, "reb_time": reb_time,
        # last 2:00, margin within 15: wider than "clutch" so the policy covers every margin the
        # simulator can reach
        "poss": p}
    out = {k: v.reset_index(drop=True).copy() for k, v in out.items()} | {"screen": screen}
    log.info("read %s", ", ".join(f"{k}: {len(v):,}" for k, v in out.items()))
    return out


def estimate(data: dict[str, pd.DataFrame], weights: dict[str, float],
             game_mult: pd.Series | None = None) -> dict:
    """Fit every simulator rate. `game_mult` (game_id -> count) reweights whole games, which is
    how the bootstrap resamples games without refetching."""
    for df in data.values():
        if "season" in df:
            df["w"] = df["season"].map(weights).fillna(0.0)
            if game_mult is not None and "game_id" in df:
                df["w"] *= df["game_id"].map(game_mult).fillna(0.0).to_numpy()

    # ---- shooting ---------------------------------------------------------------
    s = data["shots"]
    s["b"] = shot_bucket(s["clock"].to_numpy())
    s["made"] = s.fg_made & ~s.fouled
    run = labels.chase_state(s.start, s.margin)       # a chased leader's layups are no guide to other shots
    breakaway, s = s[run], s[~run]
    fg, foul = {}, {}
    for v in (2, 3):
        fg[v], foul[v] = {}, {}
        for tempo in TEMPOS:
            sv = s[(s.shot_value == v) & (s.tempo == tempo)]
            unf = sv[~sv.fouled]
            parent_fg, parent_foul = _wmean(unf.made, unf.w), _wmean(sv.fouled, sv.w)
            fg[v][tempo], foul[v][tempo] = {}, {}
            for b in SHOT_BUCKETS:
                cb, ub = sv[sv.b == b], unf[unf.b == b]
                fg[v][tempo][b] = _wmean(ub.made, ub.w, parent_fg, K_RATE)
                foul[v][tempo][b] = _wmean(cb.fouled, cb.w, parent_foul, K_RATE)
        # in the last 5 seconds every shot is a last-second shot: with the shot clock off a first
        # attempt there is labeled "hold" by definition, so the two tempos cannot be told apart
        sv = s[(s.shot_value == v) & (s.b == "le5") & (s.start >= RUSH + 1)]
        unf = sv[~sv.fouled]
        for tempo in TEMPOS:
            fg[v][tempo]["le5"] = _wmean(unf.made, unf.w)
            foul[v][tempo]["le5"] = _wmean(sv.fouled, sv.w)
    # defenses give a team that is down 4 or more easy 2s and guard a one-possession game hard: log-odds
    # shifts by the offense's margin cell and the clock at the shot
    s["cell"] = pace_cell(0, s.margin)[1]
    early = s[(s.b != "le5") | (s.start >= RUSH + 1)]
    shape = (2, len(SHOT_BUCKETS), len(PACE_M) + 1)               # [2 or 3, clock at the shot, cell]
    margin_fg, margin_foul = np.zeros(shape), np.zeros(shape)
    for v, late in product((2, 3), range(len(SHOT_BUCKETS))):
        sv = early[(early.shot_value == v) & (early.b == SHOT_BUCKETS[late])]
        base_fg = np.array([fg[v][a][b] for a, b in zip(sv.tempo, sv.b, strict=True)])
        base_foul = np.array([foul[v][a][b] for a, b in zip(sv.tempo, sv.b, strict=True)])
        free = ~sv.fouled.to_numpy()
        for c in range(1, len(PACE_M) + 1):
            i = (sv.cell == c).to_numpy()
            margin_fg[v - 2, late, c] = shift(sv.made[i & free], base_fg[i & free], sv.w[i & free])
            margin_foul[v - 2, late, c] = shift(sv.fouled[i], base_foul[i], sv.w[i])
    margin_fg[..., 0], margin_foul[..., 0] = margin_fg[..., 1], margin_foul[..., 1]  # down 7+: as down 4-6
    # a team that gets the ball with almost no time left has to throw something up, and it goes in far less
    # often than a last shot it had time to set up
    u = s[(s.start < RUSH + 1) & ~s.fouled]
    usual = logit(u.shot_value.map({v: fg[v]["late"]["le5"] for v in (2, 3)}).to_numpy())
    usual = 1 / (1 + np.exp(-usual - margin_fg[u.shot_value.to_numpy(int) - 2, 2, u.cell]))
    rush = rush_shift(u.made, usual, u.w, u.start)
    for v, (i, x) in product((2, 3), enumerate(rush)):
        odds = np.exp(logit(fg[v]["late"]["le5"]) + x)
        fg[v][f"rush{i + 1}"] = dict.fromkeys(SHOT_BUCKETS, float(odds / (1 + odds)))
        foul[v][f"rush{i + 1}"] = dict.fromkeys(SHOT_BUCKETS, foul[v]["late"]["le5"])
    for v in (2, 3):
        x = breakaway[breakaway.shot_value == v]
        rate = _wmean(x.made[~x.fouled], x.w[~x.fouled], fg[2]["normal"]["5_24"] if v == 2 else 0.3, 10.0)
        fg[v]["chase"] = dict.fromkeys(SHOT_BUCKETS, rate)
        foul[v]["chase"] = dict.fromkeys(SHOT_BUCKETS, _wmean(x.fouled, x.w, 0.05, 10.0))
    a1 = data["made_fg"].merge(data["and1_ft"], on=["game_id", "poss_num"], how="left")
    a1["and1"] = (a1.ft_clock - a1.clock).abs() <= 1
    a1 = a1.sort_values("and1").drop_duplicates(["game_id", "poss_num", "clock", "shot_value"], keep="last")
    and1 = {v: _wmean(a1[a1.shot_value == v].and1, a1[a1.shot_value == v].w) for v in (2, 3)}

    # ---- after an offensive rebound: a quick second shot, or the offense resets (with 14 on the shot
    # clock it acts much sooner than on a new possession) ---------------------------------------
    orb = data["orb"]
    quick = (orb.outcome == "shot") & (orb.secs <= PUTBACK)
    pb = orb[quick]
    for v in (2, 3):
        x = pb[pb.value == v]
        rate = _wmean(x.made[~x.fouled], x.w[~x.fouled])
        fg[v]["putback"] = dict.fromkeys(SHOT_BUCKETS, rate)
        foul[v]["putback"] = dict.fromkeys(SHOT_BUCKETS, _wmean(x.fouled, x.w))
    rs = orb[~quick & (orb.start >= 24)]
    what = np.select([rs.outcome == "turnover", rs.outcome == "foul", rs.value == 3], [2, 3, 1], 0)
    second = {
        "p_putback": [_wmean(quick[orb.side == g], orb.w[orb.side == g]) for g in range(3)],
        "putback_3s": _wmean(pb.value == 3, pb.w), "dur_putback": _pmf(pb.secs, pb.w, 1, PUTBACK),
        "reset": [[_wmean((what == e)[rs.side == g], rs.w[rs.side == g])
                   for e in range(len(RESET_EVENTS))] for g in range(3)],
        "dur_reset": [_pmf(rs.secs[rs.side == g], rs.w[rs.side == g], 1, 14) for g in range(3)]}
    rt = data["reb_time"]
    dur_reb = {k: _pmf(rt.secs[rt.off == o], rt.w[rt.off == o], 1, 5)
               for k, o in (("off", True), ("def", False))}

    # ---- free throws, rebounds -------------------------------------------------
    ft = data["fts"]
    ft_pct = _wmean(ft.made, ft.w)
    ft_pct_int = _wmean(ft[ft.intentional].made, ft[ft.intentional].w)
    rb = data["rebounds"]
    oreb = {v: _wmean(rb[rb.v == v].off, rb[rb.v == v].w) for v in (1, 2, 3)}

    # ---- possessions: turnovers, durations, policies ---------------------------
    p = data["poss"].copy()
    p["t"] = np.clip(np.floor(p.start_clock), 0, T_MAX).astype(int)
    p["ptb"], p["pg"] = pace_cell(p.t, p.margin_start)
    p["sc_off"] = p["t"] <= 23
    p["m"] = np.clip(p.margin_start, -10, 10)
    p["band"] = _band(p["m"].to_numpy())
    p["tb"] = _t_bucket(p["t"].to_numpy())

    # a leader with the shot clock off is chased or left alone (see labels.stayed_home); it does not run
    # an offense, so those possessions say nothing about shots, turnovers or pace anywhere else
    chased = labels.chase_state(p.start_clock, p.margin_start)
    stayed = labels.stayed_home(p)
    defend = p[(p.def_action == "defend") & ~chased]
    choice = defend[defend.off_action.isin(["shoot2", "shoot3", "hold", "run_out_clock", "turnover"])]
    # turnover rate by offense margin: a team up 10 with the shot clock on often lets it
    # expire, so the rate climbs with the lead; cell -> margin band -> shot-clock level
    p_to = {}
    for sc in (False, True):
        # (a leader's turnovers with 24-35 s left are mostly steals by teams that went for the ball)
        cs = choice[(choice.sc_off == sc) & ~((choice.margin_start > 0) & (choice.t < 36))]
        is_to = cs.off_action == "turnover"
        top = _wmean(is_to[cs.m >= -3], cs.w[cs.m >= -3]) if sc else _wmean(is_to, cs.w)
        rates = []
        for m in range(-M_MAX, M_MAX + 1):
            mc = int(np.clip(m, -10, 10))
            band = cs.band == _band(np.array([mc]))[0]
            p_band = _wmean(is_to[band], cs.w[band], top, K_RATE)
            rates.append(_wmean(is_to[cs.m == mc], cs.w[cs.m == mc], p_band, K_RATE))
        # (none of these with a leader and the shot clock off: the rate of tied and close trailing teams)
        p_to[str(sc)] = rates

    # no shot before the buzzer: with a few seconds left, a team that needs to score often can't
    # get a shot off. Part of the environment, so it applies to every policy. Measured on teams
    # tied or down 1-3 (one shot can still tie or win; teams down 7+ late often concede), by
    # possession start, in the same t index the solver uses (floor, at least 1)
    tries = defend[defend.margin_start.between(-3, 0) & defend.sc_off
                   & defend.off_action.isin(["shoot2", "shoot3", "hold", "run_out_clock"])]
    t_try = np.clip(np.floor(tries.start_clock.to_numpy()), 1, 23)
    grp = np.searchsorted(NOSHOT_T_EDGES, t_try)
    is_ns = (tries.off_action == "run_out_clock").to_numpy()
    p_noshot = np.zeros(T_MAX + 1)
    t_all = np.arange(1, 24)
    g_all = np.searchsorted(NOSHOT_T_EDGES, t_all)
    for g in np.unique(g_all):
        sel = grp == g
        p_noshot[t_all[g_all == g]] = _wmean(is_ns[sel], tries.w.to_numpy()[sel]) if sel.any() else 0.0

    n = defend[defend.off_action.isin(["shoot2", "shoot3"])]
    dur_norm = _pace(elapsed(n.start_clock, n.first_attempt_clock), n.ptb, n.pg,
                     (n.off_action == "shoot3").astype(int), n.w, 2)
    hold = defend[defend.off_action == "hold"]
    h_on, h_off = hold[~hold.sc_off], hold[hold.sc_off]
    # [35+ s left, 24-34 s tied, 24-34 s ahead]: tied, it is the last shot; ahead, teams shoot earlier
    cell = np.where(h_on.t > HOLD_T, 0, np.where(h_on.margin_start > 0, 2, 1))
    secs = elapsed(h_on.start_clock, h_on.first_attempt_clock)
    dur_hold_on = [_pmf(secs[cell == c], h_on.w[cell == c], 1, MAX_DUR) for c in range(3)]
    hold_off_u = _pmf(h_off.first_attempt_clock, h_off.w, 0, 5)  # game clock at the shot
    tov = defend[defend.off_action == "turnover"]
    dur_to = [_pmf(elapsed(d.start_clock, d.end_clock), d.w, 1, MAX_DUR)
              for d in (tov[~tov.sc_off], tov[tov.sc_off])]

    # offense policy: what coaches choose when not fouled first
    # (running out the clock is a choice only for a team that is ahead; trailing or tied, a
    # possession with no shot is the no-shot event above, not a decision)
    o = defend[defend.off_action.isin(["shoot2", "shoot3", "hold", "run_out_clock"])
               & ~((defend.off_action == "run_out_clock") & (defend.margin_start <= 0))].copy()
    hold_cat = "hold" + o.first_attempt_value.fillna(2).astype(int).astype(str)
    o["cat"] = np.where(o.off_action == "hold", hold_cat,
                        np.where(o.off_action == "run_out_clock", "run_out", o.off_action))
    pol_off = _smoothed_policy(o, OFF_ACTIONS)
    pol_off[24:, :, OFF_ACTIONS.index("run_out")] = 0.0  # can't run out the clock with the shot clock on
    pol_off[:, : M_MAX + 1, OFF_ACTIONS.index("run_out")] = 0.0   # trailing or tied: not a choice
    pol_off /= pol_off.sum(axis=-1, keepdims=True)
    pol_off[:24, M_MAX + 1:] = np.eye(len(OFF_ACTIONS))[-1]       # ahead and not chased: keep the ball

    # defense policy: P(intentional foul | time, margin, defense has a foul to give)
    d = p.copy()
    d["cat"] = np.where(np.where(chased, stayed, d.def_action == "defend"), "defend", "foul")
    d["fd"] = d.ftg_def_start.clip(0, 1)
    pol_def = _smoothed_policy(d, ["defend", "foul"], extra="fd")[..., 1]  # [t, m, fd]
    fouls = p[(p.def_action != "defend") & (p.margin_start <= 0)]
    timing = (dur_norm, np.array(dur_hold_on), np.array(hold_off_u))
    dur_foul = _tries_to_foul(fouls, elapsed(fouls.start_clock, fouls.first_def_foul_clock, MAX_FOUL_DUR),
                              pol_def, pol_off, timing, p_noshot)

    # incidental fouls: the defense defended (no intentional foul), had no foul to give, and
    # still fouled before any shot, sending the offense to the line (off_action 'other')
    dd = defend[defend.ftg_def_start == 0].copy()
    dd["cat"] = np.where((dd.off_action == "other") & dd.first_def_foul_before_fga.fillna(False).astype(bool)
                         & dd.secs_to_def_foul.notna(), "foul", "none")
    p_inc = _smoothed_policy(dd, ["none", "foul"])[..., 1]                  # [t, m]
    p_inc[:24, M_MAX + 1:] = 0.0                                            # part of the chase there
    inc = dd[dd.cat == "foul"]
    dur_inc = _pmf(elapsed(inc.start_clock, inc.first_def_foul_clock), inc.w, 1, MAX_DUR)
    chase = _chase(p)
    _chases_with_shot_clock(pol_def, p_inc, np.array(chase["hazard"]))

    return {
        "fg": fg, "shooting_foul": foul, "and1": and1,
        "margin_fg": margin_fg.round(5).tolist(), "margin_foul": margin_foul.round(5).tolist(),
        "second_chance": second, "dur_rebound": dur_reb,
        "ft_pct": ft_pct, "ft_pct_intentional": ft_pct_int, "oreb": oreb,
        "p_turnover": p_to,
        "dur_norm": dur_norm.round(6).tolist(), "dur_hold_on": dur_hold_on, "hold_off_u": hold_off_u,
        "dur_turnover": dur_to, "dur_foul": dur_foul, "chase": chase,
        "policy_off": pol_off.round(6).tolist(), "policy_def": pol_def.round(6).tolist(),
        "p_inc_foul": p_inc.round(6).tolist(), "dur_inc_foul": dur_inc,
        "p_noshot": p_noshot.round(6).tolist(),
        "ot_win": 0.5,
        "counts": {
            "shot_attempts": len(s), "free_throws": len(ft), "rebounds": len(rb),
            "possessions": len(p), "intentional_fouls": int((p.def_action != "defend").sum()),
            "incidental_fouls": len(inc),
        },
    }


def build(holdout: str = "2025-26", half_life: float = 3.0, include_holdout: bool = False) -> dict:
    seasons = [s for s in config.SEASONS if include_holdout or s != holdout]
    weights = season_weights(seasons, half_life)
    data = fetch_data(seasons)
    params = estimate(data, weights)
    params["meta"] = {
        "fit_seasons": seasons, "holdout": None if include_holdout else holdout,
        "half_life": half_life, "season_weights": {k: round(v, 4) for k, v in weights.items()},
        "game_screen": data["screen"].drop(columns="w", errors="ignore").to_dict(orient="records"),
        "off_actions": OFF_ACTIONS, "t_max": T_MAX, "m_max": M_MAX,
    }
    return params


def save(params: dict, path=PARAMS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(params))
    log.info("wrote %s", path)


def load(path=PARAMS_PATH) -> dict:
    return json.loads(path.read_text())


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m clutch.sim.params")
    ap.add_argument("--holdout", default="2025-26")
    ap.add_argument("--half-life", type=float, default=3.0)
    ap.add_argument("--include-holdout", action="store_true")
    ap.add_argument("--out", default=str(PARAMS_PATH))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from pathlib import Path
    save(build(args.holdout, args.half_life, args.include_holdout), Path(args.out))


if __name__ == "__main__":
    main()
