"""Bring the dashboard up to date with the season being played.

    python -m clutch.update              # new games, ratings, rosters, injuries, coaches -> app/data/
    python -m clutch.update --offline    # rebuild from what is already downloaded

Sources
  - stats.nba.com (nba_api): this season's games, play-by-play, minutes and rosters
  - ESPN's public JSON feed: injuries. It is unofficial, so if it fails the update goes on without it.

Only the ratings move. The simulator and the network stay fit on completed seasons (config.SEASONS), and
this season's games are kept in files of their own, so the held-out validation can still be reproduced.
Ratings continue the same decayed counts as features/players.py: every new game counts in full and every
old one fades a little more each day.

Between two runs the dashboard keeps ratings, rosters and injuries current by itself from ESPN
(app/refresh.py, starting from the counts this writes). This is still what adds games to the team report
and coach rankings.
"""

from __future__ import annotations

import argparse
import logging
import re
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from datetime import date

import pandas as pd

from clutch import config
from clutch.features import coaches, players
from clutch.features.current import Ratings, season_players
from clutch.features.segments import ZONES
from clutch.ingest import fetch
from clutch.ingest.client import call_with_retry, read_json_gz, write_json_gz
from clutch.parse.pipeline import build_games_table, parse_game

log = logging.getLogger(__name__)
SEASON, REGULAR = config.CURRENT_SEASON, "Regular Season"
P = config.PROCESSED_DIR
GAMES, EVENTS = P / "games_current.parquet", P / "events_current.parquet"
POSSESSIONS, QUALITY = P / "possessions_current.parquet", P / "dq_current.parquet"
PLAYERS_NOW, TEAMS_NOW = P / "player_now.parquet", P / "team_now.parquet"
ROSTERS = config.RAW_DIR / "rosters" / f"{SEASON}.json.gz"
INJURIES = config.RAW_DIR / "injuries" / f"{SEASON}.json.gz"
ESPN_INJURIES = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"


# ------------------------------------------------------------------------------- download
def finished_games() -> list[tuple[str, str]]:
    g = pd.concat([fetch.load_games(SEASON, st) for st in config.SEASON_TYPES
                   if fetch.games_path(SEASON, st).exists()])
    return sorted((SEASON, i) for i in g[g.WL.notna()].GAME_ID.unique())


def download() -> None:
    for st in config.SEASON_TYPES:
        fetch.fetch_games(SEASON, st, force=True)
    fetch.fetch_players(SEASON, REGULAR, force=True)
    download_rosters()
    fetch.fetch_per_game("pbp", finished_games())


def download_rosters() -> None:
    from nba_api.stats.endpoints import commonallplayers
    write_json_gz(ROSTERS, call_with_retry(lambda: commonallplayers.CommonAllPlayers(
        is_only_current_season=1, season=SEASON, timeout=config.REQUEST_TIMEOUT)))
    try:
        import requests
        r = requests.get(ESPN_INJURIES, timeout=config.REQUEST_TIMEOUT)
        r.raise_for_status()
        write_json_gz(INJURIES, r.json())
    except Exception as exc:        # an unofficial feed: never let it block the rest
        log.warning("ESPN injuries unavailable (%s); continuing without them", type(exc).__name__)
        INJURIES.unlink(missing_ok=True)


# ------------------------------------------------------------------------------- parse
def parse(workers: int) -> pd.DataFrame:
    """Parse this season's games that are not parsed yet. Returns the games used for ratings."""
    games = build_games_table([SEASON])
    games = games[games.game_id.isin([g for _, g in finished_games()])]
    files = (EVENTS, POSSESSIONS, QUALITY)
    done = [pd.read_parquet(f) for f in files] if all(f.exists() for f in files) else None
    have = set(done[0].game_id) if done else set()
    todo = [(r.season, r.game_id, r.home_team_id, r.away_team_id) for r in games.itertuples()
            if r.game_id not in have and fetch.game_file("pbp", r.season, r.game_id).exists()]
    log.info("parsing %d new games (%d already parsed)", len(todo), len(have))
    if todo:
        with ProcessPoolExecutor(max_workers=min(workers, len(todo))) as ex:
            ev, poss, dq = zip(*ex.map(parse_game, todo, chunksize=20), strict=True)
        for i, new in enumerate((ev, poss, [pd.DataFrame(dq)])):
            pd.concat([done[i], *new] if done else new, ignore_index=True).to_parquet(files[i], index=False)
    ev = pd.read_parquet(EVENTS, columns=["game_id", "is_home", "points"])
    # the same test the main pipeline applies: points summed from the events equal the final score
    pts = ev.assign(home=ev.points.where(ev.is_home == True, 0), away=ev.points.where(  # noqa: E712
        ev.is_home == False, 0)).groupby("game_id")[["home", "away"]].sum()              # noqa: E712
    g = games.merge(pts, left_on="game_id", right_index=True)
    ok = (g.home == g.home_pts) & (g.away == g.away_pts)
    if (~ok).any():
        log.warning("%d games do not add up to the final score and are left out: %s", (~ok).sum(),
                    g.game_id[~ok].tolist()[:10])
    g = g[ok].drop(columns=["home", "away"])
    g.to_parquet(GAMES, index=False)
    return g


# ------------------------------------------------------------------------------- ratings
def carry_forward(old: pd.DataFrame, new: pd.DataFrame, key: str, cols: list[str], source: list[str],
                  half_life: float, today: pd.Timestamp) -> pd.DataFrame:
    """Decayed counts as of `today`: the last ones on file, faded to today, plus every new game."""
    fade = lambda d: 0.5 ** ((today - d).dt.days.to_numpy() / half_life)                    # noqa: E731
    a = old.set_index(key)[cols].mul(fade(old.game_date), axis=0)
    b = new[source].mul(fade(new.game_date), axis=0).set_axis(cols, axis=1).groupby(new[key]).sum()
    return a.add(b, fill_value=0.0)


def ratings(games: pd.DataFrame, today: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    games = games[games.game_date < today]
    pl, tm = players.game_logs(games, EVENTS)
    old = pd.read_parquet(players.PLAYERS, filters=[("game_id", "=", players.LATEST)])
    skill = carry_forward(old, pl, "person_id", players.SKILL, players.SKILL, players.SKILL_HALF_LIFE, today)
    role = carry_forward(old, pl, "person_id", players.ROLE,
                         [f"a_{z}" for z in ZONES] + ["a_ft", "use", "gp"], players.ROLE_HALF_LIFE, today)
    p = skill.join(role).reset_index()
    p["game_id"], p["game_date"], p["team_id"] = players.LATEST, today, 0
    told = pd.read_parquet(players.TEAMS, filters=[("game_id", "=", players.LATEST)])
    t = carry_forward(told, tm, "team_id", players.TEAM, players.TEAM, players.TEAM_HALF_LIFE, today)
    t = t.reset_index()
    t["game_id"], t["game_date"] = players.LATEST, today
    return p, t


# ------------------------------------------------------------------------------- rosters, injuries
def plain(name: str) -> str:
    """A name reduced to what two sources agree on: no accents, punctuation or Jr./III."""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.sub(r" (jr|sr|ii|iii|iv|v)$", "", re.sub(r"[^a-z ]", "", s)).strip()


def rosters() -> pd.DataFrame:
    r = read_json_gz(ROSTERS)["resultSets"][0]
    d = pd.DataFrame(r["rowSet"], columns=r["headers"])
    d = d[d.TEAM_ID > 0].rename(columns={"PERSON_ID": "person_id", "DISPLAY_FIRST_LAST": "name",
                                         "TEAM_ID": "team_id", "TEAM_ABBREVIATION": "team"})
    return d[["person_id", "name", "team_id", "team"]].set_index("person_id")


def injuries() -> dict[str, str]:
    """plain name -> status ("Out", "Day-To-Day"), empty when the feed was unavailable."""
    if not INJURIES.exists():
        return {}
    return {plain(i["athlete"]["displayName"]): i["status"]
            for t in read_json_gz(INJURIES)["injuries"] for i in t["injuries"]}


def current() -> tuple[Ratings, dict]:
    """The newest ratings there are, and the dates to show with them. Everyone on a roster who has played in
    the NBA is included; a player without a single game has nothing to rate."""
    if not (PLAYERS_NOW.exists() and ROSTERS.exists()):
        return Ratings(), {"rosters": None, "injuries": False}
    who = rosters().join(season_players(SEASON)[["gp", "minutes"]]).fillna({"gp": 0, "minutes": 0})
    who["status"] = who.name.map(plain).map(injuries()).fillna("")
    r = Ratings(PLAYERS_NOW, TEAMS_NOW, who)
    unrated = who.name[~who.index.isin(r.players.index)].tolist()
    log.info("%d rostered players have not played an NBA game and are left out", len(unrated))
    return r, {"rosters": date.fromtimestamp(ROSTERS.stat().st_mtime).isoformat(),
               "injuries": INJURIES.exists()}


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m clutch.update")
    ap.add_argument("--offline", action="store_true", help="use what is already downloaded")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not args.offline:
        download()
        try:
            coaches.refresh(date.today())
        except Exception as exc:      # the pages still work with the coaches on file
            log.warning("could not check for new head coaches (%s)", type(exc).__name__)
    games = parse(args.workers)
    today = games.game_date.max() + pd.Timedelta(days=1)
    p, t = ratings(games, today)
    p.to_parquet(PLAYERS_NOW, index=False)
    t.to_parquet(TEAMS_NOW, index=False)
    from clutch.eval.bundle import write_ratings  # bundle imports this module
    write_ratings(*current())
    if (P / "possessions.parquet").exists() and (P / "sim_params_full.json").exists():
        from clutch.eval.coaches import build  # the team report and the coach rankings

        build()


if __name__ == "__main__":
    main()
