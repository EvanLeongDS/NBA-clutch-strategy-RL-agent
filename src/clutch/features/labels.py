"""Decision labels: staging.possession_labels (sql/02_staging.sql) in pandas.

Everything that is fitted or evaluated uses this version. It gives the same labels as the SQL views, needs no
database, and also covers the season being played, which is never loaded into Postgres.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from clutch import config
from clutch.features.segments import usable_games
from clutch.sim.model import T

COLUMNS = ["game_id", "poss_num", "period", "offense_team_id", "defense_team_id", "offense_is_home",
           "start_clock", "end_clock", "margin_start", "points_off", "points_def", "end_reason",
           "inferred_start", "first_attempt_value", "first_attempt_clock", "ftg_off_start", "ftg_def_start",
           "tov", "first_def_foul_subtype", "first_def_foul_clock", "first_def_foul_before_fga",
           "first_def_foul_ftg"]
TAKE = ("Personal Take", "Transition Take")
ON_PURPOSE = ("Personal", "Inbound", *TAKE)
KEEPS_BALL = ("Shooting", "Inbound", "Away From Play", "Clear Path", "Flagrant Type 1", "Flagrant Type 2")


def label(p: pd.DataFrame) -> pd.DataFrame:
    """Add def_action and off_action to possessions."""
    start, margin = p.start_clock, p.margin_start
    foul_clock, shot_clock = p.first_def_foul_clock, p.first_attempt_clock
    value = p.first_attempt_value
    before = p.first_def_foul_before_fga.astype("boolean").fillna(False).to_numpy(dtype=bool)
    kind = p.first_def_foul_subtype
    purpose = before & kind.isin(ON_PURPOSE).to_numpy()
    take = kind.isin(TAKE)
    trailing = purpose & (margin > 0) & (take | ((start <= 60) & (start - foul_clock <= 6)) | (start < 24))
    up3 = purpose & (margin == -3) & ((foul_clock <= 12) | take)
    def_action = np.select([trailing, up3], ["foul_trailing", "foul_up3"], "defend")

    bonus = (before & ~kind.isin(KEEPS_BALL) & (p.first_def_foul_ftg.fillna(0) == 0)
             & (shot_clock.isna() | (foul_clock >= shot_clock)))
    off, none = start < 24, value.isna()
    hold = (off & (shot_clock <= 5) & (start >= 12)) | (~off & (start - shot_clock >= 18) & (margin >= 0))
    off_action = np.select(
        [def_action != "defend", bonus, none & (p.tov > 0), none & (p.end_reason == "period_end"), none, hold,
         value == 3], ["", "other", "turnover", "run_out_clock", "other", "hold", "shoot3"], "shoot2")
    return p.assign(def_action=def_action, off_action=pd.Series(off_action, index=p.index).replace("", None))


def chase_state(start, margin_off) -> np.ndarray:
    """The offense leads and the shot clock is off: it can run out the clock, so the defense has to go after
    the ball."""
    return (np.asarray(start, float) < 24) & (np.asarray(margin_off, float) > 0)


def stayed_home(p: pd.DataFrame) -> np.ndarray:
    """Possessions in a chase state where the defense let the clock run out. Every other one counts as a
    chase, including those that ended in a steal or an early layup before the foul came: counting only the
    ones where the foul came first would credit "not fouling" with all the steals. A chaser almost always
    fouls within 8 seconds (4 when there are fewer than 10 left)."""
    start = p.start_clock.to_numpy(float)
    lasted = start - p.end_clock.to_numpy(float) >= np.where(start >= 10, 8, np.minimum(4, start - 0.5))
    ran_out = ((p.def_action == "defend") & (p.off_action == "run_out_clock")).to_numpy()
    return chase_state(start, p.margin_start) & ran_out & lasted & (start >= 4)


def defense_choice(p: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(the defense went for the foul, we can tell). Behind with the shot clock off, a defense that did not
    let the clock run out was chasing, whether the foul came or a steal or layup came first. Behind with the
    shot clock on, a possession that was over within 6 seconds without a foul says nothing: that is how long
    the label waits for one."""
    start, fouled = p.start_clock.to_numpy(float), (p.def_action != "defend").to_numpy()
    chase = chase_state(start, p.margin_start)
    short = start - p.end_clock.to_numpy(float) < 6
    known = fouled | np.where(chase, start >= 4, ~(short & (start <= 60) & (p.margin_start > 0)))
    return np.where(chase, ~stayed_home(p), fouled), known


def clutch(p: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Labeled possessions that start in the last 2:00 of the 4th quarter or overtime within 6 points."""
    x = p[(p.period >= 4) & (p.start_clock <= config.CLUTCH_SECONDS)
          & (p.margin_start.abs() <= config.CLUTCH_MARGIN) & p.game_id.isin(games.game_id)]
    x = label(x[~x.inferred_start & (x.end_reason != "inferred")])
    x = x.merge(games[["game_id", "season", "season_type", "game_date"]], on="game_id")
    return x.assign(m=x.margin_start, t=np.clip(np.floor(x.start_clock), 1, T).astype(int),
                    ftg_off=x.ftg_off_start.clip(upper=1), ftg_def=x.ftg_def_start.clip(upper=1))


def entries(p: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """One state per close game: the first possession that starts inside the last 2:00 of the 4th quarter,
    if the score is within 6."""
    x = p[(p.period == 4) & (p.start_clock <= config.CLUTCH_SECONDS) & ~p.inferred_start]
    x = x.sort_values(["game_id", "poss_num"]).drop_duplicates("game_id")
    x = x[x.margin_start.abs() <= config.CLUTCH_MARGIN].merge(games, on="game_id")
    return x.assign(m=x.margin_start, t=np.clip(np.floor(x.start_clock), 1, T).astype(int),
                    ftg_off=x.ftg_off_start.clip(upper=1), ftg_def=x.ftg_def_start.clip(upper=1),
                    offense_win=(x.offense_is_home == x.home_win).astype(int))


def load(suffix: str = "") -> tuple[pd.DataFrame, pd.DataFrame]:
    """(labeled clutch possessions, entry states) of the completed seasons, or with suffix "_current" of the
    season being played."""
    p = pd.read_parquet(config.PROCESSED_DIR / f"possessions{suffix}.parquet", columns=COLUMNS,
                        filters=[("period", ">=", 4)])
    games = usable_games(suffix)
    return clutch(p, games), entries(p, games)
