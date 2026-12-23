"""Fit simulator v2: the v1 clock and coach model, plus learned outcomes and shot arrival.

    python -m clutch.sim.params2                    # 2025-26 held out (for the validation gate)
    python -m clutch.sim.params2 --include-holdout  # all ten seasons (for the DQN and dashboard)

From v1 (sim_params*.json): coach policies, turnover rates by margin, incidental fouls, time to a foul, how
a chase ends, rebound times and what follows an offensive rebound.
From the outcome models: makes, shooting fouls, rebounds, free throws, who shoots.
New here, all measured on segments:
  arrival   how fast a 2 or a 3 comes when a team is hunting one, second by second. Teams down 1 or 2
            late need a 2 at most, teams down exactly 3 need a 3; their competing-risk hazards say how
            long the look takes, so the agent cannot simply order the shot it wants
  pace      seconds to a coach's shot by clock, score and timeout
  quality   how the score moves makes, shooting fouls and the share of 2s at the rim (a team down 4 or more
            is given layups, a one-possession game is guarded hard), and how much worse a rushed shot is
  timeouts  when coaches call one, and what an after-timeout possession looks like (faster shot, much
            less often no shot at all)
  putbacks  how often an offensive rebound becomes an immediate shot, and which shot
"""

from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd

from clutch import config
from clutch.features import labels, outcomes, players, segments
from clutch.features.segments import ZONES
from clutch.sim import params as v1
from clutch.sim.matchup import PLAYER_COLS, SIDE, TEAM_COLS, side_from

log = logging.getLogger(__name__)
P = config.PROCESSED_DIR
FILES = {False: (P / "sim_params.json", outcomes.OUT, P / "sim2_params.json", P / "sides.npz"),
         True: (P / "sim_params_full.json", outcomes.OUT_FULL, P / "sim2_params_full.json",
                P / "sides_full.npz")}
DMAX = 24                                   # seconds: longest look before the shot clock forces one
TO_T = [0, 3, 6, 9, 12, 18, 24, 32, 40, 60, 90, 120]     # clock bins for timeout calls
NS_T = v1.NOSHOT_T_EDGES
N_CELL = len(v1.PACE_M) + 1                 # margin cells
MARGIN_PHASES = ("gt24", "5_24", "le5", "late", "quick")  # shots whose quality depends on the score
HUNT_SPLIT = 14                             # arrival is measured separately for less / more time left


def _w(d):
    return d["w"].to_numpy(float)


def _smooth(h: np.ndarray, n: np.ndarray, k: int = 2) -> np.ndarray:
    """Moving average over seconds, weighted by how many possessions were still at risk."""
    out = np.zeros_like(h)
    for i in range(len(h)):
        a, b = max(0, i - k), min(len(h), i + k + 1)
        out[i] = (h[a:b] * n[a:b]).sum() / max(n[a:b].sum(), 1e-9)
    return out


def hazard(d: pd.DataFrame, event: np.ndarray, parent: np.ndarray | None = None,
           k: float = 25.0) -> np.ndarray:
    """P(event in second s | nothing has ended the segment before s), s = 0..DMAX (0 unused). Seconds with
    few possessions left are shrunk toward `parent`, or toward the last well-measured second."""
    s = v1.elapsed(d.start, d.end, DMAX)
    w = _w(d)
    ended = np.bincount(s, w, DMAX + 1)
    risk = ended[::-1].cumsum()[::-1]
    hits = np.bincount(s, w * event, DMAX + 1)
    raw = hits / np.maximum(risk, 1e-9)
    h = _smooth(raw[1:], risk[1:])
    if parent is None:
        parent = np.full(DMAX, h[:12][risk[1:13] > k].max(initial=0.0))
        early = np.arange(DMAX) < 6
        parent[early] = h[early]
    else:
        parent = parent[1:]
    h = (h * risk[1:] + k * parent) / (risk[1:] + k)
    return np.r_[0.0, h]


def fit_timing(seg: pd.DataFrame) -> dict:
    """Arrival hazards, durations, no-shot rates, timeout calls and putbacks."""
    near = seg[seg.m.abs() <= 6]
    lead = labels.chase_state(seg.start, seg.m)            # chased or running out the clock, not attacking
    wide = seg[seg.kind.isin(["live", "ato"]) & ~lead]
    first = wide[wide.m.abs() <= 6]
    # an intentional foul or an end-of-look timeout stops the clock on a look: censored, not an event
    out: dict = {"hunt": {}, "look": {}}
    shot = lambda d, v: ((d.outcome == "shot") & (d.value == v)).to_numpy(float)   # noqa: E731
    tov = lambda d: (d.outcome == "turnover").to_numpy(float)                      # noqa: E731
    need = {2: first.m.isin([-1, -2]), 3: first.m == -3}
    for kind in ("live", "ato"):
        k = first.kind == kind
        for span, lo, hi in (("short", 5, HUNT_SPLIT), ("long", HUNT_SPLIT, 40)):
            t = first.start.between(lo, hi, inclusive="left")
            for v in (2, 3):
                pool = first[k & need[v]]
                both = pool[pool.start.between(5, 40)]
                parent = hazard(both, shot(both, v))
                d = first[k & t & need[v]]
                out["hunt"][f"{kind}|{span}|{v}"] = hazard(d, shot(d, v), parent).tolist()
            d = first[k & t & first.m.between(-3, -1)]
            out["hunt"][f"{kind}|{span}|to"] = hazard(d, tov(d)).tolist()
        # the first good look: a team down 4 or more hurries and is allowed to, a closer one works for it
        for who, d in (("hurry", first[k & first.start.between(24, 70) & (first.m <= -4)]),
                       ("close", first[k & (first.start >= 25) & first.m.between(-3, 0)])):
            for v in (2, 3):
                out["look"][f"{who}|{kind}|{v}"] = hazard(d, shot(d, v)).tolist()
            out["look"][f"{who}|{kind}|to"] = hazard(d, tov(d)).tolist()

    # coach possessions: seconds to a normal-pace shot, by value and timeout, clock and score
    hold = ((wide.start < 24) & (wide.end <= 5) & (wide.start >= 12)) \
        | ((wide.start >= 24) & (wide.secs >= outcomes.LATE) & (wide.m >= 0))
    norm = wide[(wide.outcome == "shot") & ~hold]
    tb, g = v1.pace_cell(np.floor(norm.start), norm.m)
    group = 2 * (norm.value == 3) + (norm.kind == "ato")
    out["dur"] = v1._pace(v1.elapsed(norm.start, norm.end), tb, g, group.astype(int), _w(norm), 4).round(
        6).tolist()                                                        # [2 or 3 x live or ato, ...]

    # no shot before the buzzer, for teams tied or down 1 to 3
    tries = first[first.m.between(-3, 0) & (first.start < 24) & first.outcome.isin(["shot", "end"])]
    t_all, out["noshot"] = np.arange(1, 24), {}
    grp_all = np.searchsorted(NS_T, t_all)
    for kind in ("live", "ato"):
        d = tries[tries.kind == kind]
        g = np.searchsorted(NS_T, np.clip(np.floor(d.start), 1, 23))
        ns = np.zeros(v1.T_MAX + 1)
        for q in np.unique(grp_all):
            x = d[g == q]
            ns[t_all[grp_all == q]] = v1._wmean(x.outcome == "end", _w(x), 0.02, 5.0)
        out["noshot"][kind] = ns.tolist()

    # timeouts: P(the offense calls one before attacking | clock, trailing/tied/leading, timeouts left)
    f = near[(near.seg == 0)].copy()
    f["tb"] = np.digitize(f.start, TO_T[1:-1], right=True)
    f["side"] = np.sign(f.m).astype(int) + 1
    f["left"] = f.to_off_start.clip(0, 2)
    tp = np.zeros((v1.T_MAX + 1, 3, 3))
    for tb in range(len(TO_T) - 1):
        ts = np.arange(max(TO_T[tb], 0), TO_T[tb + 1] + 1)
        for sd in range(3):
            for left in (1, 2):
                x = f[(f.tb == tb) & (f.side == sd) & (f.left == left)]
                y = f[(f.tb == tb) & (f.side == sd) & (f.left > 0)]
                prior = v1._wmean(y.kind == "ato", _w(y), 0.1, 5.0)
                tp[ts, sd, left] = v1._wmean(x.kind == "ato", _w(x), prior, 20.0)
    out["p_timeout"] = tp.round(5).tolist()

    # putbacks: P(a shot within 3 s of an offensive rebound), by trailing / tied / leading
    orb = near[near.kind == "orb"]
    secs = v1.elapsed(orb.start, orb.end)
    quick = (orb.outcome == "shot") & (secs <= outcomes.PUTBACK)
    out["p_putback"] = [v1._wmean(quick[np.sign(orb.m) == s], _w(orb[np.sign(orb.m) == s]))
                         for s in (-1, 0, 1)]
    pb = orb[quick]
    out["dur_putback"] = v1._pmf(secs[quick], _w(pb), 1, outcomes.PUTBACK)
    known = pb[pb.zone.notna()]
    out["putback_zone"] = [v1._wmean(known.zone == z, _w(known)) for z in ZONES]
    return out


def fit_outcomes(seg: pd.DataFrame, m: dict) -> dict:
    """League-average log-odds per zone and phase from the outcome models, and the pieces they leave out:
    and-ones by zone, and how shooting fouls on 2s split between rim and mid-range."""
    g, f, o = m["glm"]["make"], m["glm"]["foul"], m["glm"]["oreb"]
    near = seg[(seg.m.abs() <= 6) & (seg.outcome == "shot")]
    made = near[near.made & near.zone.notna()]
    and1 = [v1._wmean(made[made.zone == z].and1, _w(made[made.zone == z])) for z in ZONES]
    # a fouled miss has no location. And-ones do, and a fouled shot goes in about equally often from
    # either spot, so and-ones show where fouls happen
    two = near[near.value == 2]
    att = {z: _w(two[two.zone == z]).sum() for z in ("rim", "mid")}
    a1 = {z: _w(two[(two.zone == z) & two.and1]).sum() for z in ("rim", "mid")}
    fouled = _w(two[two.fouled]).sum()
    q_all = fouled / (fouled + sum(att.values()))
    shift = []
    for z in ("rim", "mid"):
        n = fouled * a1[z] / sum(a1.values())
        shift.append(float(outcomes.logit(n / (n + att[z])) - outcomes.logit(q_all)))
    make = np.array([[g["intercept"] + 3 * g[f"zone_{z}"] + g[f"{z}|{p}"] for p in outcomes.PHASES]
                     for z in ZONES])
    foul = np.array([[f["intercept"] + 3 * f[f"v_{v}"] + f[f"{v}|{p}"] for p in outcomes.PHASES]
                     for v in "23"])
    quality = fit_quality(near, make, foul, g, f)
    return {
        "make": make.tolist(), "foul": foul.tolist(), **quality,
        "foul_zone": [*shift, 0.0, 0.0], "and1": and1,
        "oreb": [o["intercept"] + 3 * o[f"zone_{z}"] for z in ZONES],
        "make_ato": [g["ato2"], g["ato3"]], "make_need3": g["need3"], "make_home": g["home"],
        "foul_ato": f["ato"], "foul_need3": f["need3"],
    }


def fit_quality(shots: pd.DataFrame, make: np.ndarray, foul: np.ndarray, g: dict, f: dict) -> dict:
    """What the models above leave out, as log-odds shifts. Changes make in place (its last-second column).
      margin_make, margin_foul  [2 or 3, over 24 / 5-24 / under 5 s left at the shot, margin cell]
      margin_rim                [normal, late, margin cell] of the rim's share among 2s
      rush                      [live, ato][under 2, 2, 3, 4 s left when the team got the ball] of makes"""
    s = shots[~labels.chase_state(shots.start, shots.m)].copy()
    phase = outcomes.phase(s.kind, s.start, s.end)
    ph = pd.Series(phase, index=s.index).map({p: i for i, p in enumerate(outcomes.PHASES)}).to_numpy()
    three, ato = (s.value == 3).to_numpy(), (s.kind == "ato").to_numpy()
    need = ((s.m == -3) & (s.end <= 24)).to_numpy() & three
    cell, late = v1.pace_cell(0, s.m)[1], np.digitize(-s.end, [-24, -5])         # 24 -> 1, 5 -> 2
    w, fouled, made = _w(s), s.fouled.to_numpy(bool), s.made.to_numpy(bool)
    zone = s.zone.map({z: i for i, z in enumerate(ZONES)}).to_numpy()
    known = ~np.isnan(zone) & ~fouled
    zi = np.nan_to_num(zone).astype(int)

    def base_make():
        x = make[zi, ph] + ato * np.where(three, g["ato3"], g["ato2"]) + need * g["need3"]
        return 1 / (1 + np.exp(-x))
    base_foul = 1 / (1 + np.exp(-(foul[three.astype(int), ph] + ato * f["ato"] + need * f["need3"])))
    le5, start = ph == outcomes.PHASES.index("le5"), s.start.to_numpy()
    first = np.isin(s.kind, ("live", "ato"))
    b = base_make()
    for v in (0, 1):                                    # last-second shots with time to set them up
        i = known & le5 & (start >= v1.RUSH + 1) & (three == v)
        make[2 * v: 2 * v + 2, outcomes.PHASES.index("le5")] += v1.shift(made[i], b[i], w[i])
    b = base_make()
    usual = np.isin(phase, MARGIN_PHASES) & ~(le5 & (start < v1.RUSH + 1))
    m_make, m_foul = np.zeros((2, 3, N_CELL)), np.zeros((2, 3, N_CELL))
    for v, t, c in np.ndindex(2, 3, N_CELL):
        i = usual & (three == v) & (late == t) & (cell == max(c, 1))       # down 7+: as down 4-6
        m_make[v, t, c] = v1.shift(made[i & known], b[i & known], w[i & known])
        m_foul[v, t, c] = v1.shift(fouled[i], base_foul[i], w[i])
    b = 1 / (1 + np.exp(-(outcomes.logit(b) + m_make[three.astype(int), 2, cell])))
    rush = []
    for k in (0, 1):
        i = known & le5 & first & (ato == k) & (start < v1.RUSH + 1)
        rush.append(v1.rush_shift(made[i], b[i], w[i], start[i]).tolist())
    rim = np.zeros((2, N_CELL))
    for x in (0, 1):
        two = known & usual & ~three & (np.isin(phase, ("late", "le5")) == x)
        share = np.average(zi[two] == 0, weights=w[two])
        for c in range(N_CELL):
            i = two & (cell == max(c, 1))
            rim[x, c] = v1.shift(zi[i] == 0, np.full(i.sum(), share), w[i])
    return {"margin_make": m_make.tolist(), "margin_foul": m_foul.tolist(), "margin_rim": rim.tolist(),
            "rush": rush}


def build_sides(m: dict, seasons: list[str], before: str | None) -> dict:
    """Both teams' side vectors at every close possession in the last 2:00 (as of that game)."""
    from clutch.features import lineups
    asof = pd.read_parquet(players.PLAYERS)
    rates = players.rates(asof, m["shrink"]).drop_duplicates(["person_id", "game_id"])
    key = rates.set_index(["person_id", "game_id"])[PLAYER_COLS]
    team = players.team_ratings(pd.read_parquet(players.TEAMS)).set_index(["team_id", "game_id"])[TEAM_COLS]
    seg = segments.load()
    seg = seg[seg.season.isin(seasons) & (seg.m.abs() <= 6) & (seg.seg == 0)]
    games = segments.usable_games().set_index("game_id")
    lu = lineups.load()
    lu = lu[lu.n == 5].drop_duplicates(["game_id", "poss_num", "team_id"]).set_index(
        ["game_id", "poss_num", "team_id"])[[f"p{i}" for i in range(1, 6)]]
    keep = seg[["game_id", "poss_num", "season", "start", "m", "offense_team_id", "defense_team_id",
                "offense_is_home"]].reset_index(drop=True)
    sides, ok = {}, np.ones(len(keep), bool)
    for who in ("offense", "defense"):
        tid = keep[f"{who}_team_id"]
        five = lu.reindex(pd.MultiIndex.from_arrays([keep.game_id, keep.poss_num, tid])).to_numpy()
        arr = np.stack([key.reindex(pd.MultiIndex.from_arrays([five[:, i], keep.game_id])).to_numpy()
                        for i in range(5)], 1)
        tm = team.reindex(pd.MultiIndex.from_arrays([tid, keep.game_id])).to_numpy()
        ok &= ~np.isnan(arr).any(axis=(1, 2)) & ~np.isnan(tm).any(1)
        neutral = games.neutral_site.reindex(keep.game_id).to_numpy(bool)
        home = np.where(neutral, 0.0, np.where(keep.offense_is_home == (who == "offense"), 0.5, -0.5))
        sides[who] = side_from(np.nan_to_num(arr, nan=0.5), np.nan_to_num(tm), home, m)
    log.info("sides for %d of %d close possessions (%.1f%%)", ok.sum(), len(ok), 100 * ok.mean())
    k = keep[ok]
    return {"offense": sides["offense"][ok], "defense": sides["defense"][ok],
            "game_id": k.game_id.to_numpy(str), "poss_num": k.poss_num.to_numpy(),
            "season": k.season.to_numpy(str), "start": k.start.to_numpy(), "m": k.m.to_numpy()}


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m clutch.sim.params2")
    ap.add_argument("--include-holdout", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    f_v1, f_out, f_params, f_sides = FILES[args.include_holdout]
    base, m = json.loads(f_v1.read_text()), json.loads(f_out.read_text())
    seasons = base["meta"]["fit_seasons"]
    seg = segments.load()
    seg = seg[seg.season.isin(seasons)].copy()
    seg["w"] = seg.season.map(v1.season_weights(seasons, base["meta"]["half_life"]))
    sides = build_sides(m, config.SEASONS, None)
    fit = np.isin(sides["season"], seasons)
    w = np.array([v1.season_weights(seasons, 3.0).get(s, 0.0) for s in sides["season"][fit]])
    both = np.concatenate([sides["offense"][fit], sides["defense"][fit]])
    average = np.average(both, axis=0, weights=np.r_[w, w])
    average[SIDE.index("home")] = 0.0
    out = {
        "timing": fit_timing(seg), "outcomes": fit_outcomes(seg, m), "average_side": average.tolist(),
        "side_names": SIDE,
        "v1": {k: base[k] for k in ("policy_off", "policy_def", "p_turnover", "p_inc_foul", "dur_inc_foul",
                                    "dur_hold_on", "hold_off_u", "dur_turnover", "dur_foul", "ot_win",
                                    "chase", "dur_rebound", "second_chance")},
        "chase_make": base["fg"]["2"]["chase"]["le5"],
        "chase_foul": base["shooting_foul"]["2"]["chase"]["le5"],
        "oreb_ft": base["oreb"]["1"], "meta": base["meta"],
    }
    f_params.write_text(json.dumps(out))
    np.savez_compressed(f_sides, **sides)
    log.info("wrote %s and %s", f_params.name, f_sides.name)


if __name__ == "__main__":
    main()
