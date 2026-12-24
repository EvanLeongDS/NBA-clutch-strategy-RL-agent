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

from clutch import config
from clutch.features.segments import usable_games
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
    g = usable_games()
    g = g[g.season.isin(seasons)]
    e = pd.read_parquet(config.PROCESSED_DIR / "events.parquet",
                        columns=["game_id", "team_id", "etype", "shot_value", "shot_made", "ft_kind",
                                 "rebound_kind", "rebound_shot_value"],
                        filters=[("etype", "in", ["fg", "ft", "rebound"]),
                                 ("game_id", "in", list(g.game_id))])
    e = e.merge(g[["game_id", "season", "home_team_id", "away_team_id"]], on="game_id")
    other = np.where(e.team_id == e.home_team_id, e.away_team_id, e.home_team_id)
    fg = e[e.etype == "fg"]
    ft = e[(e.etype == "ft") & (e.ft_kind == "normal")]
    rb = e.assign(team_id=np.where(e.rebound_kind == "off", e.team_id, other), made=e.rebound_kind == "off")
    rb = rb[(rb.etype == "rebound") & rb.rebound_kind.isin(["off", "def"])
            & rb.rebound_shot_value.isin([2, 3])]
    x = pd.concat([fg.assign(stat="fg" + fg.shot_value.astype(int).astype(str), made=fg.shot_made),
                   ft.assign(stat="ft", made=ft.shot_made), rb.assign(stat="oreb")])
    out = x.assign(made=x.made.astype(int), team_id=x.team_id.astype("int64"))
    return out.groupby(["season", "team_id", "stat"]).made.agg(att="size", made="sum").reset_index()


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
