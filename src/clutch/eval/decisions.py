"""Real clutch states and decisions, scored against the exact optimal policy.

Every labeled decision in a clutch possession is compared with the best action in the
same state. Its regret, Q*(s, best) - Q*(s, chosen), is the win probability that choice
gave up assuming optimal play afterward. Summed, regrets are expected wins lost.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from clutch import config
from clutch.features import labels
from clutch.sim.model import OFF_ACTIONS, M, Solver

OFF_IDX = {"shoot2": 0, "shoot3": 1, "run_out_clock": 4}
TIME_BINS = [0, 5, 12, 24, 36, 60, 90, 120]
TIME_LABELS = ["0-5 s", "6-12 s", "13-24 s", "25-36 s", "37-60 s", "61-90 s", "91-120 s"]


def team_names() -> dict[int, str]:
    """Every team's latest abbreviation."""
    g = pd.read_parquet(config.PROCESSED_DIR / "games.parquet",
                        columns=["home_team_id", "home_team", "game_date"])
    g = g.sort_values("game_date").drop_duplicates("home_team_id", keep="last").sort_values("home_team_id")
    return dict(zip(g.home_team_id.astype(int), g.home_team, strict=True))


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(decisions, entry states) of the completed seasons: every labeled clutch possession, and the first
    possession of each close game that starts inside the last 2:00 of the 4th quarter."""
    d, e = labels.load()
    d["time_bin"] = pd.cut(d.t, TIME_BINS, labels=TIME_LABELS)
    keep = ["game_id", "season", "season_type", "start_clock", "t", "m", "offense_team_id",
            "defense_team_id", "ftg_off", "ftg_def", "offense_win"]
    return d, e[keep]


def score(d: pd.DataFrame, s: Solver) -> pd.DataFrame:
    """Add best actions, decision gaps and regrets for the defense's and the offense's choice."""
    d = d.copy()
    t, m = d.t.to_numpy(), d.m.to_numpy().clip(-M, M)
    f_off, f_def = d.ftg_off.to_numpy().astype(int), d.ftg_def.to_numpy().astype(int)

    # defense: the defending team is "self" on defense (p = 1) with margin -m
    mi = M - m
    qd, qf = s.Q_defend[t, mi, 1, f_def, f_off], s.Q_foul[t, mi, 1, f_def, f_off]
    fouled, known = labels.defense_choice(d)
    d["def_scored"] = known
    d["def_best"] = np.where(qf > qd, "foul", "defend")
    d["def_actual"] = np.where(fouled, "foul", "defend")
    d["def_gap"] = np.abs(qf - qd)
    d["def_regret"] = np.maximum(qf, qd) - np.where(fouled, qf, qd)

    # offense: only when the defense did not foul first and the choice is identifiable
    a = d.off_action.map(OFF_IDX)
    a = a.where(d.off_action != "hold", np.where(d.first_attempt_value == 3, 3, 2))
    q = s.Q_off[t, :, M + m, 0, f_off, f_def]                 # (n, actions)
    qm = np.where(np.isnan(q), -np.inf, q)
    ai = a.fillna(0).astype(int).to_numpy()
    qa = q[np.arange(len(d)), ai]
    # trailing or tied, a possession that ends with no shot is a failure to get one off (the
    # simulator's no-shot event), not a choice to run out the clock
    no_choice = ((d.off_action == "run_out_clock") & (d.m <= 0)).to_numpy()
    # a leader being chased with the shot clock off only holds on to the ball: what comes of it (a foul, a
    # turnover, a layup) is part of the simulator's chase. eval/coaches.py does judge those layups
    no_choice = no_choice | (labels.chase_state(d.start_clock, d.m) & fouled)
    ok = a.notna().to_numpy() & ~np.isnan(qa) & ~no_choice
    srt = np.sort(qm, axis=1)
    names = np.array(OFF_ACTIONS)
    d["off_scored"] = ok
    d["off_best"] = names[qm.argmax(axis=1)]
    d["off_actual"] = np.where(ok, names[ai], None)
    d["off_gap"] = srt[:, -1] - srt[:, -2]
    d["off_regret"] = np.where(ok, srt[:, -1] - qa, np.nan)
    return d


def long_regrets(d: pd.DataFrame) -> pd.DataFrame:
    """One row per scored decision: which team made it, on which side, and its regret."""
    dfn = d[d.def_scored]
    dfn = dfn.assign(side="defense", team_id=dfn.defense_team_id, regret=dfn.def_regret,
                     choice=dfn.def_actual, best=dfn.def_best, gap=dfn.def_gap, margin=-dfn.m)
    off = d[d.off_scored].assign(side="offense", team_id=d.offense_team_id, regret=d.off_regret,
                                 choice=d.off_actual, best=d.off_best, gap=d.off_gap, margin=d.m)
    cols = ["game_id", "season", "season_type", "t", "time_bin", "margin", "side", "team_id",
            "choice", "best", "gap", "regret"]
    return pd.concat([dfn[cols], off[cols]], ignore_index=True)
