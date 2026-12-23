"""Split late-game possessions into segments, the unit simulator v2 is fit on.

    python -m clutch.features.segments      # -> data/processed/segments.parquet

A segment runs from the moment a team can start to attack until one thing ends it: a shot, a turnover,
a non-shooting foul, a timeout, or the buzzer. A possession is one segment plus one more after every
offensive rebound, non-shooting foul or timeout. `kind` says how the segment began:
  live   gained the ball (made basket, defensive rebound, turnover)
  ato    after a timeout by the offense (advanced ball, set play)
  orb    after an offensive rebound
  side   after a non-shooting foul that gave no free throws
Covers possessions that start in the last 2:00 of the 4th quarter or overtime with the score within 15.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from clutch import config

log = logging.getLogger(__name__)
PATH = config.PROCESSED_DIR / "segments.parquet"
ZONES = ("rim", "mid", "corner3", "above3")
TAKE = ("Personal Take", "Transition Take")
_FOULS = ("Personal", *TAKE, "Inbound", "Loose Ball", "Away From Play", "Clear Path")
MAX_MARGIN = 15


def shot_zone(value, x, y) -> np.ndarray:
    """rim (within 5 feet), mid (every other 2), corner3, above3. x, y in tenths of a foot from the hoop."""
    value, x, y = (np.asarray(a, float) for a in (value, x, y))
    two = np.where(np.hypot(x, y) <= 50, "rim", "mid")
    three = np.where((np.abs(x) >= 219) & (y <= 93), "corner3", "above3")
    return np.where(value == 3, three, two)


def usable_games(suffix: str = "", bubble: bool = False) -> pd.DataFrame:
    """Games that pass the same screen as staging.game_quality.use_for_model, computed locally.
    suffix "_current" is the season being played (clutch.update). bubble: keep the 2020 bubble games."""
    p = config.PROCESSED_DIR
    g, d = (pd.read_parquet(p / f"{x}{suffix}.parquet") for x in ("games", "dq"))
    poss = pd.read_parquet(p / f"possessions{suffix}.parquet",
                           columns=["game_id", "period", "offense_is_home"])
    n = poss.groupby(["game_id", "period"]).offense_is_home.agg(["sum", "size"])
    imbalance = (2 * n["sum"] - n["size"]).abs().groupby("game_id").max()
    d = d.drop(columns=["home_pts", "away_pts"], errors="ignore").merge(g, on="game_id")
    ok = ((d.pts_home_events == d.home_pts) & (d.pts_away_events == d.away_pts)
          & (d.inferred_boundaries <= 2) & (d.ftg_marker_mismatch <= 1) & (d.clock_backwards == 0)
          & (d.game_id.map(imbalance) <= 1) & (bubble | ~d.bubble))
    return d.loc[ok, ["game_id", "season", "season_type", "game_date", "home_team_id", "away_team_id",
                      "home_win", "neutral_site"]].reset_index(drop=True)


def split_possession(start_clock: float, margin: int, off: int, events) -> list[dict]:
    """events: tuples (clock, team, etype, subtype, person, value, made, x, y, ft_num, ft_of, ft_kind,
    ft_foul, points, rebound_kind, ftg_before) in order, for one possession of team `off`."""
    segs: list[dict] = []
    m = margin

    def start(clock, kind):
        return {"kind": kind, "start": clock, "m": m, "outcome": None, "end": None, "person": 0, "value": 0,
                "made": False, "fouled": False, "and1": False, "x": np.nan, "y": np.nan, "oreb": None,
                "foul_type": None, "ftg": np.nan, "ft_oreb": None}

    cur = start(start_clock, "live")

    def close(outcome, clock, **kw):
        nonlocal cur
        cur.update(outcome=outcome, end=clock, **kw)
        segs.append(cur)
        cur = None

    for (clock, team, etype, sub, person, value, made, x, y, ft_num, ft_of, ft_kind, ft_foul, points,
         reb, ftg) in events:
        mine = team == off
        if etype == "timeout" and mine and cur is not None:
            if cur["start"] - clock <= 3:       # called right away: the segment starts after it
                cur.update(kind="ato", start=clock)
            else:
                close("timeout", clock)
                cur = start(clock, "ato")
        elif etype == "fg" and mine:
            if cur is not None:
                close("shot", clock, person=person, value=int(value), made=bool(made), x=x, y=y)
        elif etype == "ft" and mine and ft_kind == "normal" and ft_num == 1:
            if ft_foul == "Shooting" and ft_of == 1:
                if segs and segs[-1]["outcome"] == "shot":
                    segs[-1]["and1"] = True
            elif ft_foul == "Shooting" and ft_of in (2, 3):
                if cur is not None:
                    close("shot", clock, person=person, value=int(ft_of), fouled=True)
            elif segs and segs[-1]["outcome"] == "foul" and not segs[-1]["person"]:
                segs[-1]["person"] = person      # who was sent to the line
                cur = None
        elif etype == "foul" and team and not mine and sub in _FOULS:
            if cur is not None:
                close("foul", clock, foul_type=sub, ftg=ftg)
                cur = start(clock, "side")
        elif etype == "turnover" and mine:
            if cur is not None:
                close("turnover", clock, person=person)
        elif etype == "rebound" and reb in ("off", "def"):
            if segs:
                key = "oreb" if segs[-1]["outcome"] == "shot" and not segs[-1]["fouled"] else "ft_oreb"
                segs[-1][key] = reb == "off"
            if reb == "off":
                cur = start(clock, "orb")
        m += int(points) if mine else -int(points)
    if cur is not None and cur["start"] > 0:
        close("end", 0.0)
    return segs


def build() -> pd.DataFrame:
    p = config.PROCESSED_DIR
    games = usable_games()
    poss = pd.read_parquet(p / "possessions.parquet",
                           columns=["game_id", "poss_num", "period", "offense_team_id", "defense_team_id",
                                    "offense_is_home", "start_clock", "end_clock", "margin_start",
                                    "end_reason",
                                    "inferred_start", "ftg_off_start", "ftg_def_start", "to_off_start",
                                    "to_def_start"],
                           filters=[("period", ">=", 4), ("start_clock", "<=", config.CLUTCH_SECONDS)])
    poss = poss[(poss.margin_start.abs() <= MAX_MARGIN) & ~poss.inferred_start
                & (poss.end_reason != "inferred")
                & poss.game_id.isin(games.game_id)]
    cols = ["clock", "team_id", "etype", "subtype", "person_id", "shot_value", "shot_made", "x", "y",
            "ft_num",
            "ft_of", "ft_kind", "ft_foul_subtype", "points", "rebound_kind", "ftg_before"]
    ev = pd.read_parquet(p / "events.parquet", columns=["game_id", "event_num", "poss_num", *cols],
                         filters=[("period", ">=", 4), ("clock", "<=", config.CLUTCH_SECONDS)])
    ev = ev[ev.game_id.isin(poss.game_id) & ev.poss_num.notna()].sort_values(["game_id", "event_num"])
    ev["poss_num"] = ev.poss_num.astype(int)
    ev[["team_id", "person_id"]] = ev[["team_id", "person_id"]].fillna(0).astype("int64")
    for c in ("etype", "subtype", "ft_kind", "ft_foul_subtype", "rebound_kind"):
        ev[c] = ev[c].astype(object).where(ev[c].notna(), None)
    by_poss: dict = {}
    for key, row in zip(zip(ev.game_id, ev.poss_num, strict=True),
                        zip(*(ev[c].tolist() for c in cols), strict=True), strict=True):
        by_poss.setdefault(key, []).append(row)

    rows = []
    for r in poss.itertuples():
        for i, s in enumerate(split_possession(r.start_clock, r.margin_start, r.offense_team_id,
                                               by_poss.get((r.game_id, r.poss_num), []))):
            s.update(game_id=r.game_id, poss_num=r.poss_num, seg=i)
            rows.append(s)
    out = pd.DataFrame(rows).merge(
        poss.drop(columns=["start_clock", "end_clock", "margin_start", "inferred_start"]),
        on=["game_id", "poss_num"]).merge(
        games[["game_id", "season", "season_type", "game_date"]], on="game_id")
    out["secs"] = out.start - out.end
    out["zone"] = np.where((out.outcome == "shot") & out.x.notna(), shot_zone(out.value, out.x, out.y), None)
    # intentional fouls: same rule as staging.possession_labels, applied to segments
    trailing = (out.m > 0) & (out.foul_type.isin(TAKE) | ((out.start <= 60) & (out.secs <= 6))
                                | (out.start < 24))
    up3 = (out.m == -3) & (out.foul_type.isin(TAKE) | (out.end <= 12))
    out["intentional"] = (out.outcome == "foul") & out.foul_type.isin(("Personal", *TAKE, "Inbound")) \
        & (trailing | up3)
    for c in ("oreb", "ft_oreb"):
        out[c] = out[c].astype("boolean")
    return out


def load() -> pd.DataFrame:
    return pd.read_parquet(PATH)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    s = build()
    s.to_parquet(PATH, index=False)
    log.info("wrote %d segments from %d games", len(s), s.game_id.nunique())
    log.info("outcomes: %s", s.outcome.value_counts().to_dict())
    log.info("kinds: %s", s.kind.value_counts().to_dict())


if __name__ == "__main__":
    main()
