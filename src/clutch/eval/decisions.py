"""Real clutch states and decisions, scored against the exact optimal policy.

Every labeled decision in a clutch possession is compared with the best action in the
same state. Its regret, Q*(s, best) - Q*(s, chosen), is the win probability that choice
gave up assuming optimal play afterward. Summed, regrets are expected wins lost.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from clutch.db import connect
from clutch.sim.model import OFF_ACTIONS, M, Solver, T

OFF_IDX = {"shoot2": 0, "shoot3": 1, "run_out_clock": 4}
TIME_BINS = [0, 5, 12, 24, 36, 60, 90, 120]
TIME_LABELS = ["0-5 s", "6-12 s", "13-24 s", "25-36 s", "37-60 s", "61-90 s", "91-120 s"]


def team_names() -> dict[int, str]:
    with connect() as conn:
        t = pd.read_sql("""SELECT DISTINCT ON (home_team_id) home_team_id AS team_id, home_team AS team
                           FROM raw.games ORDER BY home_team_id, game_date DESC""", conn)
    return dict(zip(t.team_id.astype(int), t.team, strict=True))


def entry_states() -> pd.DataFrame:
    """One state per game: the first possession that starts inside the last 2:00 of the 4th
    quarter with the score within 6 (same definition as the validation gate)."""
    with connect() as conn:
        es = pd.read_sql(
            """WITH first_in AS (
                   SELECT DISTINCT ON (p.game_id) p.game_id, p.start_clock, p.margin_start,
                          p.offense_team_id, p.defense_team_id, p.ftg_off_start, p.ftg_def_start,
                          p.offense_is_home
                   FROM staging.possessions p
                   WHERE p.period = 4 AND p.start_clock <= 120 AND NOT p.inferred_start
                   ORDER BY p.game_id, p.poss_num)
               SELECT f.game_id, g.season, g.season_type, f.start_clock, f.margin_start AS m,
                      f.offense_team_id, f.defense_team_id,
                      least(f.ftg_off_start, 1) AS ftg_off, least(f.ftg_def_start, 1) AS ftg_def,
                      (CASE WHEN f.offense_is_home THEN g.home_pts > g.away_pts
                            ELSE g.away_pts > g.home_pts END)::int AS offense_win
               FROM first_in f
               JOIN raw.games g USING (game_id)
               JOIN staging.game_quality q USING (game_id)
               WHERE q.use_for_model AND abs(f.margin_start) <= 6""", conn)
    es["t"] = np.clip(np.floor(es.start_clock), 1, T).astype(int)
    return es


def fetch_decisions() -> pd.DataFrame:
    with connect() as conn:
        d = pd.read_sql(
            """SELECT p.game_id, p.poss_num, q.season, q.season_type, p.start_clock,
                      p.margin_start AS m, least(p.ftg_off_start, 1) AS ftg_off,
                      least(p.ftg_def_start, 1) AS ftg_def, p.offense_team_id, p.defense_team_id,
                      p.def_action, p.off_action, p.first_attempt_value
               FROM staging.clutch_possessions p
               JOIN staging.game_quality q USING (game_id)
               WHERE q.use_for_model AND NOT p.inferred_start AND p.end_reason <> 'inferred'""", conn)
    d["t"] = np.clip(np.floor(d.start_clock), 1, T).astype(int)
    d["time_bin"] = pd.cut(d.t, TIME_BINS, labels=TIME_LABELS)
    return d


def score(d: pd.DataFrame, s: Solver) -> pd.DataFrame:
    """Add best actions, decision gaps and regrets for the defense's and the offense's choice."""
    d = d.copy()
    t, m = d.t.to_numpy(), d.m.to_numpy().clip(-M, M)
    f_off, f_def = d.ftg_off.to_numpy().astype(int), d.ftg_def.to_numpy().astype(int)

    # defense: the defending team is "self" on defense (p = 1) with margin -m
    mi = M - m
    qd, qf = s.Q_defend[t, mi, 1, f_def, f_off], s.Q_foul[t, mi, 1, f_def, f_off]
    fouled = (d.def_action != "defend").to_numpy()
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
    dfn = d.assign(side="defense", team_id=d.defense_team_id, regret=d.def_regret,
                   choice=d.def_actual, best=d.def_best, gap=d.def_gap, margin=-d.m)
    off = d[d.off_scored].assign(side="offense", team_id=d.offense_team_id, regret=d.off_regret,
                                 choice=d.off_actual, best=d.off_best, gap=d.off_gap, margin=d.m)
    cols = ["game_id", "season", "season_type", "t", "time_bin", "margin", "side", "team_id",
            "choice", "best", "gap", "regret"]
    return pd.concat([dfn[cols], off[cols]], ignore_index=True)
