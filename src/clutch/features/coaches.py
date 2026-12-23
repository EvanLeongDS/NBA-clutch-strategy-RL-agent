"""Who coached every game.

    python -m clutch.features.coaches check     # compare with technical fouls called on coaches

coaches.csv has every head coach since 2016-17 with the season, or the day of the first game, they took
over. It was put together from the coaching changes on Wikipedia's season pages. The NBA's own list is no
use for past seasons: a coach hired in the summer is shown for the season before. For the season being
played it is right, so `refresh` uses it to notice new changes. A head coach who misses games through
illness or a suspension keeps them, as in the NBA's records.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from clutch import config
from clutch.ingest.client import call_with_retry, read_json_gz, write_json_gz

log = logging.getLogger(__name__)
TENURES = Path(__file__).with_name("coaches.csv")
RAW = config.RAW_DIR / "coaches"
GAMES = [config.PROCESSED_DIR / f for f in ("games.parquet", "games_current.parquet")]
NOTICED = RAW / "noticed.json"              # changes seen by `refresh` that are not in coaches.csv yet
# one spelling per person; the feeds disagree with each other
SAME = {"Glenn Rivers": "Doc Rivers", "John-Blair Bickerstaff": "J.B. Bickerstaff",
        "JB Bickerstaff": "J.B. Bickerstaff", "Fredrick Hoiberg": "Fred Hoiberg",
        "Douglas Christie": "Doug Christie", "David Joerger": "Dave Joerger",
        "Jonathan Redick": "JJ Redick", "Wes Unseld Jr": "Wes Unseld Jr.", "Wes Unseld": "Wes Unseld Jr."}


def name(raw: str) -> str:
    n = " ".join(raw.split())
    return SAME.get(n, n)


def _teams() -> dict[int, str]:
    g = pd.read_parquet(GAMES[0], columns=["home_team_id", "home_team"])
    return dict(zip(g.home_team_id, g.home_team, strict=True))


def tenures() -> pd.DataFrame:
    """team, team_id, coach, and the days in charge: from `start` up to, not including, `end`."""
    t = pd.read_csv(TENURES)
    if NOTICED.exists():
        t = pd.concat([t, pd.DataFrame(json.loads(NOTICED.read_text(encoding="utf-8")))], ignore_index=True)
    season = t.start.str.len() == len("2016-17")
    # a season starts in October, or in December (2020-21); its games all come after September
    t["start"] = pd.to_datetime(t.start.where(~season, t.start.str[:4] + "-10-01"))
    late = (t.start == "2020-10-01") & season                  # 2019-20 only ended on October 11, 2020
    t["start"] = t.start.where(~late, pd.Timestamp("2020-12-01"))
    t = t.sort_values(["team", "start"], kind="stable").reset_index(drop=True)
    t["end"] = t.groupby("team").start.shift(-1).fillna(pd.Timestamp("2262-01-01"))
    return t.assign(team_id=t.team.map({v: k for k, v in _teams().items()}))


def official() -> dict[int, str]:
    """The NBA's head coach of every team right now, as last downloaded."""
    out = {}
    for path in (RAW / config.CURRENT_SEASON).glob("*.json.gz"):
        r = read_json_gz(path)
        c = pd.DataFrame(r["rowSet"], columns=r["headers"])
        head = c[c.COACH_TYPE.isin(["Head Coach", "Interim Head Coach"])]
        if len(head) == 1:                                    # now and then a team is listed without one
            out[int(path.name.split(".")[0])] = name(head.COACH_NAME.iloc[0])
    return out


def refresh(today: date, max_age_days: int = 3) -> None:
    """Ask the NBA for every team's coach (at most every few days) and note the ones who are new."""
    from nba_api.stats.endpoints import commonteamroster
    abbr = _teams()
    for tid in sorted(abbr):
        path = RAW / config.CURRENT_SEASON / f"{tid}.json.gz"
        if path.exists() and date.fromtimestamp(path.stat().st_mtime) > today - timedelta(max_age_days):
            continue
        r = call_with_retry(lambda tid=tid: commonteamroster.CommonTeamRoster(
            team_id=tid, season=config.CURRENT_SEASON, timeout=config.REQUEST_TIMEOUT))
        write_json_gz(path, next(x for x in r["resultSets"] if x["name"] == "Coaches"))
    now = tenures().groupby("team_id").coach.last()
    new = [{"team": abbr[tid], "coach": c, "start": today.isoformat()}
           for tid, c in sorted(official().items()) if c != now[tid]]
    if new:
        old = json.loads(NOTICED.read_text(encoding="utf-8")) if NOTICED.exists() else []
        NOTICED.write_text(json.dumps(old + new, indent=1), encoding="utf-8")
        for x in new:
            log.warning("%(team)s has a new head coach, %(coach)s, counted from %(start)s. Add the day of "
                        "the first game to coaches.csv if it was earlier.", x)


def by_game() -> pd.DataFrame:
    """game_id, season, game_date, team_id, coach: two rows per game."""
    cols = ["game_id", "season", "game_date", "home_team_id", "away_team_id"]
    g = pd.concat([pd.read_parquet(f, columns=cols) for f in GAMES if f.exists()], ignore_index=True)
    x = g.melt(cols[:3], cols[3:], value_name="team_id").merge(
        tenures()[["team_id", "coach", "start", "end"]], on="team_id")
    x = x[(x.game_date >= x.start) & (x.game_date < x.end)]
    if len(x) != 2 * len(g):
        raise ValueError(f"{len(x)} coaches for {len(g)} games")
    return x[["game_id", "season", "game_date", "team_id", "coach"]].reset_index(drop=True)


def technicals() -> pd.DataFrame:
    """Technical fouls on head coaches, and whether that coach is on file for either team in that game.
    Assistants get technicals too, so only people who were a head coach somewhere are compared."""
    ev = pd.concat([pd.read_parquet(
        config.PROCESSED_DIR / f, columns=["game_id", "team_id", "description"],
        filters=[("etype", "==", "foul"), ("subtype", "in", ["Technical", "Double Technical"])])
        for f in ("events.parquet", "events_current.parquet") if (config.PROCESSED_DIR / f).exists()])
    ev = ev[ev.team_id.isna()]
    who = ev.description.str.extract(r"^(.*?) Foul:")[0]
    x = ev.assign(who=who).dropna(subset=["who"])
    x["who"] = x.who.map(name)
    g = by_game()
    pair = g.groupby("game_id").coach.agg(list)
    x = x[x.who.isin(set(g.coach)) & x.game_id.isin(pair.index)]
    x["ok"] = [w in pair[i] for w, i in zip(x.who, x.game_id, strict=True)]
    x["on_file"] = x.game_id.map(pair)
    return x.merge(g.drop_duplicates("game_id")[["game_id", "season", "game_date"]], on="game_id")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(prog="python -m clutch.features.coaches")
    ap.add_argument("command", choices=["check"])
    ap.parse_args()
    t = technicals()
    print(f"{t.ok.sum()} of {len(t)} technical fouls on head coaches match the coach on file")
    print(t[~t.ok][["season", "game_date", "game_id", "who", "on_file"]].to_string(index=False))
