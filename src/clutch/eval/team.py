"""Team-specific rates for the case study.

A team's shooting, free throws and offensive rebounding are measured over all minutes
(thousands of attempts), shrunk toward the league average, and applied to the league's
clutch rates as a log-odds shift. Clutch-only samples for one team are too small to use
directly; the shift keeps the clutch shape (late-clock and last-second shots are worse)
while moving the level to the team's.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from clutch.db import connect
from clutch.sim.params import season_weights

K = {"fg2": 300.0, "fg3": 300.0, "ft": 200.0, "oreb": 300.0}   # pseudo-attempts at league level


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _expit(x):
    return 1 / (1 + np.exp(-x))


def fetch_counts(seasons: list[str]) -> pd.DataFrame:
    """Made/attempted by season and offensive team: 2s, 3s, FTs, and offensive rebounds of
    missed field goals (team rebounds included, as in the simulator)."""
    with connect() as conn:
        args = {"s": seasons}
        shots = pd.read_sql(
            """SELECT q.season, e.team_id, 'fg' || e.shot_value AS stat,
                      count(*) AS att, sum(e.shot_made::int) AS made
               FROM staging.events e JOIN staging.game_quality q USING (game_id)
               WHERE q.use_for_model AND q.season = ANY(%(s)s) AND e.etype = 'fg'
               GROUP BY 1, 2, 3""", conn, params=args)
        fts = pd.read_sql(
            """SELECT q.season, e.team_id, 'ft' AS stat, count(*) AS att, sum(e.shot_made::int) AS made
               FROM staging.events e JOIN staging.game_quality q USING (game_id)
               WHERE q.use_for_model AND q.season = ANY(%(s)s) AND e.etype = 'ft'
                 AND e.ft_kind = 'normal'
               GROUP BY 1, 2""", conn, params=args)
        oreb = pd.read_sql(
            """SELECT q.season,
                      CASE WHEN e.rebound_kind = 'off' THEN e.team_id
                           WHEN e.team_id = g.home_team_id THEN g.away_team_id
                           ELSE g.home_team_id END AS team_id,
                      'oreb' AS stat, count(*) AS att,
                      count(*) FILTER (WHERE e.rebound_kind = 'off') AS made
               FROM staging.events e
               JOIN staging.game_quality q USING (game_id)
               JOIN raw.games g USING (game_id)
               WHERE q.use_for_model AND q.season = ANY(%(s)s) AND e.etype = 'rebound'
                 AND e.rebound_kind IN ('off', 'def') AND e.rebound_shot_value IN (2, 3)
               GROUP BY 1, 2""", conn, params=args)
    out = pd.concat([shots, fts, oreb], ignore_index=True)
    out["team_id"] = out.team_id.astype("int64")
    return out


def team_rates(counts: pd.DataFrame, team_id: int, seasons: list[str],
               half_life: float = 3.0) -> pd.DataFrame:
    """Recency-weighted team and league rates, the shrunk team rate, and its log-odds shift."""
    w = season_weights(seasons, half_life)
    c = counts[counts.season.isin(seasons)].copy()
    c["w"] = c.season.map(w)
    rows = []
    for stat in ["fg2", "fg3", "ft", "oreb"]:
        x = c[c.stat == stat]
        lg = (x.w * x.made).sum() / (x.w * x.att).sum()
        tm = x[x.team_id == team_id]
        made, att = (tm.w * tm.made).sum(), (tm.w * tm.att).sum()
        shrunk = (made + K[stat] * lg) / (att + K[stat])
        # standard error of the shift (delta method on the shrunk rate), for the bootstrap
        se = att / (att + K[stat]) / np.sqrt(max(att, 1.0) * shrunk * (1 - shrunk))
        rows.append({"stat": stat, "team": made / att if att else np.nan, "league": lg,
                     "shrunk": shrunk, "shift": float(_logit(shrunk) - _logit(lg)), "se": float(se),
                     "attempts": int(tm.att.sum())})
    out = pd.DataFrame(rows)
    fga = c[c.stat.isin(["fg2", "fg3"])]
    t_fga = fga[fga.team_id == team_id]
    share = lambda f: (f[f.stat == "fg3"].w * f[f.stat == "fg3"].att).sum() / (f.w * f.att).sum()  # noqa: E731
    out.attrs["three_share"] = {"team": share(t_fga), "league": share(fga)}
    return out


def apply(params_dict: dict, shift: dict[str, float]) -> dict:
    """League clutch parameters with a team's log-odds shifts ({stat: shift}) applied."""
    d = copy.deepcopy(params_dict)
    sh = shift
    for v in d["fg"]:                 # keys are ints from estimate(), strings from the JSON file
        for tempo in d["fg"][v]:
            d["fg"][v][tempo] = {b: float(_expit(_logit(x) + sh[f"fg{v}"]))
                                 for b, x in d["fg"][v][tempo].items()}
    d["ft_pct"] = float(_expit(_logit(d["ft_pct"]) + sh["ft"]))
    d["ft_pct_intentional"] = float(_expit(_logit(d["ft_pct_intentional"]) + sh["ft"]))
    for v in d["oreb"]:
        if str(v) in ("2", "3"):      # rebounds of missed field goals; FT rebounds stay league
            d["oreb"][v] = float(_expit(_logit(d["oreb"][v]) + sh["oreb"]))
    return d
