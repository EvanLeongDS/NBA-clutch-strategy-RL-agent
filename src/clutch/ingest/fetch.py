"""Download raw data from stats.nba.com into an idempotent on-disk cache.

Layout (the "bronze" layer):
    data/raw/games/{season}_{type}.json.gz        one LeagueGameFinder result per season/type
    data/raw/pbp/{season}/{game_id}.json.gz       PlayByPlayV3 per game
    data/raw/rotation/{season}/{game_id}.json.gz  GameRotation per game
    data/raw/players/{season}_{type}.json.gz      LeagueDashPlayerStats per season/type

Every fetch is skipped if its file already exists, so an interrupted backfill
can simply be re-run.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import (
    gamerotation,
    leaguedashplayerstats,
    leaguegamefinder,
    playbyplayv3,
)
from tqdm import tqdm

from clutch import config
from clutch.ingest.client import call_with_retry, read_json_gz, write_json_gz

log = logging.getLogger(__name__)


def _slug(season_type: str) -> str:
    return season_type.lower().replace(" ", "_")


def games_path(season: str, season_type: str) -> Path:
    return config.RAW_DIR / "games" / f"{season}_{_slug(season_type)}.json.gz"


def game_file(endpoint: str, season: str, game_id: str) -> Path:
    return config.RAW_DIR / endpoint / season / f"{game_id}.json.gz"


def fetch_games(season: str, season_type: str, force: bool = False) -> Path:
    path = games_path(season, season_type)
    if path.exists() and not force:
        return path
    payload = call_with_retry(lambda: leaguegamefinder.LeagueGameFinder(
        season_nullable=season,
        season_type_nullable=season_type,
        league_id_nullable="00",
        timeout=config.REQUEST_TIMEOUT,
    ))
    write_json_gz(path, payload)
    return path


def load_games(season: str, season_type: str) -> pd.DataFrame:
    """One row per team per game, as returned by LeagueGameFinder."""
    rs = read_json_gz(games_path(season, season_type))["resultSets"][0]
    df = pd.DataFrame(rs["rowSet"], columns=rs["headers"])
    df["SEASON"] = season
    df["SEASON_TYPE"] = season_type
    return df


def all_game_ids() -> list[tuple[str, str]]:
    """(season, game_id) for every downloaded game list, sorted."""
    ids: set[tuple[str, str]] = set()
    for season in config.SEASONS:
        for st in config.SEASON_TYPES:
            if games_path(season, st).exists():
                ids.update((season, g) for g in load_games(season, st)["GAME_ID"].unique())
    return sorted(ids)


_GAME_ENDPOINTS = {
    "pbp": lambda gid: playbyplayv3.PlayByPlayV3(game_id=gid, timeout=config.REQUEST_TIMEOUT),
    "rotation": lambda gid: gamerotation.GameRotation(
        game_id=gid, league_id="00", timeout=config.REQUEST_TIMEOUT),
}


def fetch_per_game(endpoint: str, games: list[tuple[str, str]], max_consecutive_fail: int = 8):
    """Fetch one endpoint for many games, skipping ones already cached."""
    todo = [(s, g) for s, g in games if not game_file(endpoint, s, g).exists()]
    log.info("%s: %d games total, %d already cached, %d to fetch",
             endpoint, len(games), len(games) - len(todo), len(todo))
    failed: list[str] = []
    consecutive = 0
    for season, gid in tqdm(todo, desc=endpoint, unit="game"):
        try:
            payload = call_with_retry(lambda gid=gid: _GAME_ENDPOINTS[endpoint](gid))
        except RuntimeError as exc:
            log.error("%s %s failed permanently", endpoint, gid)
            failed.append(gid)
            consecutive += 1
            if consecutive >= max_consecutive_fail:
                raise SystemExit(
                    f"{consecutive} games in a row failed: stats.nba.com is probably "
                    "blocking or throttling you. Wait a while and re-run; progress is kept.") from exc
            continue
        consecutive = 0
        write_json_gz(game_file(endpoint, season, gid), payload)
    if failed:
        log.warning("%s: %d games failed (re-run to retry): %s",
                    endpoint, len(failed), failed[:20])
    return failed


def fetch_players(season: str, season_type: str, force: bool = False) -> Path:
    path = config.RAW_DIR / "players" / f"{season}_{_slug(season_type)}.json.gz"
    if path.exists() and not force:
        return path
    payload = call_with_retry(lambda: leaguedashplayerstats.LeagueDashPlayerStats(
        season=season,
        season_type_all_star=season_type,
        per_mode_detailed="Totals",
        timeout=config.REQUEST_TIMEOUT,
    ))
    write_json_gz(path, payload)
    return path
