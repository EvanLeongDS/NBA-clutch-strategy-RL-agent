"""Estimate simulator parameters from the database and save them to JSON.

    python -m clutch.sim.params                    # fit on all seasons except the holdout
    python -m clutch.sim.params --include-holdout  # final refit for predicting future games

Outlier handling (so the model reflects how games are played *now*):
  - only games with staging.game_quality.use_for_model (clean parse, not the bubble)
  - possessions that start or end at an inferred boundary are skipped
  - seasons are weighted by recency: weight = 0.5 ** (seasons_ago / half_life)
  - the holdout season (default 2025-26) is never used for fitting
"""

from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd

from clutch import config
from clutch.db import connect

log = logging.getLogger(__name__)

PARAMS_PATH = config.PROCESSED_DIR / "sim_params.json"
T_MAX = 120
M_MAX = 15
MAX_DUR = 24       # longest possession / time-to-shot modeled (seconds)
MAX_FOUL_DUR = 8   # longest time-to-foul modeled
OFF_ACTIONS = ["shoot2", "shoot3", "hold2", "hold3", "run_out"]
SHOT_BUCKETS = ["gt24", "5_24", "le5"]   # game clock at the shot: >24s, 5-24s, <=5s
TEMPOS = ["normal", "late"]               # late = the shot that ends a hold
# policy cells: time buckets (by floor of the clock at possession start)
POLICY_T_EDGES = [-1, 3, 6, 12, 18, 23, 36, 48, 60, 90, 120]
K_SMOOTH = 10.0    # pseudo-observations for policy smoothing
K_RATE = 50.0      # pseudo-observations for shot-rate smoothing
NOSHOT_T_EDGES = [1, 2, 3, 5, 8, 12, 23]   # no-shot rate groups: t = 1, 2, 3, 4-5, 6-8, 9-12, 13-23

_CLEAN = """
    JOIN staging.game_quality q USING (game_id)
    WHERE q.use_for_model AND q.season = ANY(%(seasons)s)
      AND NOT p.inferred_start AND p.end_reason <> 'inferred'
"""
_CLUTCH = "AND p.period >= 4 AND p.start_clock <= 120 AND abs(p.margin_start) <= 6"


def season_weights(seasons: list[str], half_life: float) -> dict[str, float]:
    ref = max(int(s[:4]) for s in seasons)
    return {s: 0.5 ** ((ref - int(s[:4])) / half_life) for s in seasons}


def shot_bucket(clock: np.ndarray) -> np.ndarray:
    return np.where(clock > 24, "gt24", np.where(clock > 5, "5_24", "le5"))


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
    q = {
        # the first attempt of each defended clutch possession whose offense chose to shoot
        # (normal tempo) or to hold (late tempo); 'fouled' = a shooting foul on a miss
        "shots": f"""
            WITH first_fg AS (
                SELECT DISTINCT ON (e.game_id, e.poss_num) e.game_id, e.poss_num, e.shot_made
                FROM staging.events e
                JOIN staging.possessions p USING (game_id, poss_num)
                WHERE e.etype = 'fg' AND e.team_id = p.offense_team_id {_CLUTCH}
                ORDER BY e.game_id, e.poss_num, e.event_num)
            SELECT p.season, p.game_id, p.first_attempt_value AS shot_value, p.first_attempt_clock AS clock,
                   CASE WHEN p.off_action = 'hold' THEN 'late' ELSE 'normal' END AS tempo,
                   (p.first_fga_clock IS NULL OR p.first_fga_clock < p.first_attempt_clock) AS fouled,
                   coalesce(f.shot_made, false) AS fg_made
            FROM staging.possession_labels p
            LEFT JOIN first_fg f USING (game_id, poss_num) {_CLEAN} {_CLUTCH}
              AND p.def_action = 'defend' AND p.off_action IN ('shoot2', 'shoot3', 'hold')""",
        # made FGs and and-one free throws in clutch possessions; matched in pandas
        "made_fg": f"""
            SELECT q.season, e.game_id, e.poss_num, e.shot_value, e.clock
            FROM staging.events e
            JOIN staging.possessions p USING (game_id, poss_num) {_CLEAN} {_CLUTCH}
              AND e.etype = 'fg' AND e.shot_made AND e.team_id = p.offense_team_id""",
        "and1_ft": f"""
            SELECT e.game_id, e.poss_num, e.clock AS ft_clock
            FROM staging.events e
            JOIN staging.possessions p USING (game_id, poss_num) {_CLEAN} {_CLUTCH}
              AND e.etype = 'ft' AND e.ft_of = 1 AND e.ft_kind = 'normal'
              AND e.ft_foul_subtype = 'Shooting' AND e.team_id = p.offense_team_id""",
        "fts": f"""
            SELECT p.season, p.game_id, e.shot_made AS made, (p.def_action <> 'defend') AS intentional
            FROM staging.events e
            JOIN staging.clutch_possessions p USING (game_id, poss_num) {_CLEAN}
              AND e.etype = 'ft' AND e.ft_kind = 'normal' AND e.team_id = p.offense_team_id""",
        "rebounds": f"""
            SELECT p.season, p.game_id, e.rebound_shot_value AS v, (e.rebound_kind = 'off') AS off
            FROM staging.events e
            JOIN staging.clutch_possessions p USING (game_id, poss_num) {_CLEAN}
              AND e.etype = 'rebound' AND e.rebound_kind IN ('off', 'def')""",
        # last 2:00, margin within 15: wider than "clutch" so the policy covers every
        # margin the simulator can reach
        "poss": f"""
            SELECT p.season, p.game_id, p.start_clock, p.margin_start, p.shot_clock_off, p.off_action,
                   p.def_action, p.first_attempt_value, p.first_attempt_clock,
                   p.secs_to_attempt, p.secs_to_def_foul, p.duration, p.ftg_def_start,
                   p.end_reason, p.tov, p.first_def_foul_before_fga
            FROM staging.possession_labels p {_CLEAN}
              AND p.period >= 4 AND p.start_clock <= 120 AND abs(p.margin_start) <= 15""",
    }
    out = {}
    with connect() as conn:
        for name, sql in q.items():
            out[name] = pd.read_sql(sql, conn, params={"seasons": seasons})
            log.info("fetched %s: %d rows", name, len(out[name]))
        out["screen"] = pd.read_sql(
            """SELECT season, count(*) AS games,
                      count(*) FILTER (WHERE NOT dq_ok) AS failed_quality,
                      count(*) FILTER (WHERE dq_ok AND bubble) AS bubble,
                      count(*) FILTER (WHERE use_for_model) AS used
               FROM staging.game_quality GROUP BY 1 ORDER BY 1""", conn)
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
        sv = s[(s.shot_value == v) & (s.b == "le5")]
        unf = sv[~sv.fouled]
        for tempo in TEMPOS:
            fg[v][tempo]["le5"] = _wmean(unf.made, unf.w)
            foul[v][tempo]["le5"] = _wmean(sv.fouled, sv.w)
    a1 =data["made_fg"].merge(data["and1_ft"], on=["game_id", "poss_num"], how="left")
    a1["and1"] = (a1.ft_clock - a1.clock).abs() <= 1
    a1 = a1.sort_values("and1").drop_duplicates(["game_id", "poss_num", "clock", "shot_value"], keep="last")
    and1 = {v: _wmean(a1[a1.shot_value == v].and1, a1[a1.shot_value == v].w) for v in (2, 3)}

    # ---- free throws, rebounds -------------------------------------------------
    ft = data["fts"]
    ft_pct = _wmean(ft.made, ft.w)
    ft_pct_int = _wmean(ft[ft.intentional].made, ft[ft.intentional].w)
    rb = data["rebounds"]
    oreb = {v: _wmean(rb[rb.v == v].off, rb[rb.v == v].w) for v in (1, 2, 3)}

    # ---- possessions: turnovers, durations, policies ---------------------------
    p = data["poss"].copy()
    p["t"] = np.clip(np.floor(p.start_clock), 0, T_MAX).astype(int)
    p["sc_off"] = p["t"] <= 23
    p["m"] = np.clip(p.margin_start, -10, 10)
    p["band"] = _band(p["m"].to_numpy())
    p["tb"] = _t_bucket(p["t"].to_numpy())

    defend = p[p.def_action == "defend"]
    choice = defend[defend.off_action.isin(["shoot2", "shoot3", "hold", "run_out_clock", "turnover"])]
    # turnover rate by offense margin: a team up 10 with the shot clock on often lets it
    # expire, so the rate climbs with the lead; cell -> margin band -> shot-clock level
    p_to = {}
    for sc in (False, True):
        cs = choice[choice.sc_off == sc]
        is_to = cs.off_action == "turnover"
        top = _wmean(is_to, cs.w)
        rates = []
        for m in range(-M_MAX, M_MAX + 1):
            mc = int(np.clip(m, -10, 10))
            band = cs.band == _band(np.array([mc]))[0]
            p_band = _wmean(is_to[band], cs.w[band], top, K_RATE)
            rates.append(_wmean(is_to[cs.m == mc], cs.w[cs.m == mc], p_band, K_RATE))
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

    dur_norm = {}
    for v in (2, 3):
        dur_norm[v] = {}
        for sc in (False, True):
            d = defend[(defend.off_action == f"shoot{v}") & (defend.sc_off == sc)]
            dur_norm[v][str(sc)] = _pmf(d.secs_to_attempt, d.w, 1, MAX_DUR)
    hold = defend[defend.off_action == "hold"]
    h_on = hold[~hold.sc_off]
    h_off = hold[hold.sc_off]
    dur_hold_on = _pmf(h_on.secs_to_attempt, h_on.w, 1, MAX_DUR)
    hold_off_u = _pmf(h_off.first_attempt_clock, h_off.w, 0, 5)  # game clock at the shot
    tov = defend[defend.off_action == "turnover"]
    dur_to = _pmf(tov.duration, tov.w, 1, MAX_DUR)
    fouls = p[p.def_action != "defend"]
    dur_foul = _pmf(np.ceil(fouls.secs_to_def_foul), fouls.w, 1, MAX_FOUL_DUR)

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

    # defense policy: P(intentional foul | time, margin, defense has a foul to give)
    d = p.copy()
    d["cat"] = np.where(d.def_action == "defend", "defend", "foul")
    d["fd"] = d.ftg_def_start.clip(0, 1)
    pol_def = _smoothed_policy(d, ["defend", "foul"], extra="fd")[..., 1]  # [t, m, fd]

    # incidental fouls: the defense defended (no intentional foul), had no foul to give, and
    # still fouled before any shot, sending the offense to the line (off_action 'other')
    dd = defend[defend.ftg_def_start == 0].copy()
    dd["cat"] = np.where((dd.off_action == "other") & dd.first_def_foul_before_fga.fillna(False).astype(bool)
                         & dd.secs_to_def_foul.notna(), "foul", "none")
    p_inc = _smoothed_policy(dd, ["none", "foul"])[..., 1]                  # [t, m]
    inc = dd[dd.cat == "foul"]
    dur_inc = _pmf(np.ceil(inc.secs_to_def_foul), inc.w, 1, MAX_DUR)

    return {
        "fg": fg, "shooting_foul": foul, "and1": and1,
        "ft_pct": ft_pct, "ft_pct_intentional": ft_pct_int, "oreb": oreb,
        "p_turnover": p_to,
        "dur_norm": dur_norm, "dur_hold_on": dur_hold_on, "hold_off_u": hold_off_u,
        "dur_turnover": dur_to, "dur_foul": dur_foul,
        "policy_off": pol_off.round(6).tolist(), "policy_def": pol_def.round(6).tolist(),
        "p_inc_foul": p_inc.round(6).tolist(), "dur_inc_foul": dur_inc,
        "p_noshot": p_noshot.round(6).tolist(),
        "ot_win": 0.5,
        "counts": {
            "shot_attempts": len(s), "free_throws": len(ft), "rebounds": len(rb),
            "possessions": len(p), "intentional_fouls": len(fouls), "incidental_fouls": len(inc),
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
