"""Parse every cached game into processed parquet tables (the "silver" layer).

    python -m clutch.parse             # all cached games
    python -m clutch.parse --limit 50  # quick run

Outputs in data/processed/:
    games.parquet        one row per game (teams, final score, winner)
    events.parquet       every PBP event, normalized + annotated with possession
    possessions.parquet  one row per possession with the game state at its start
    dq.parquet           per-game data-quality metrics
"""

from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
from tqdm import tqdm

from clutch import config
from clutch.ingest import fetch
from clutch.ingest.client import read_json_gz
from clutch.parse.events import normalize_events
from clutch.parse.possessions import build_possessions

log = logging.getLogger(__name__)


def build_games_table(seasons: list[str] | None = None) -> pd.DataFrame:
    """One row per game from the LeagueGameFinder team-game rows."""
    frames = [fetch.load_games(s, st) for s in seasons or config.SEASONS for st in config.SEASON_TYPES
              if fetch.games_path(s, st).exists()]
    tg = pd.concat(frames, ignore_index=True)
    # "A vs. B" -> A is home; "A @ B" -> B is home. Neutral-site games (Paris, Mexico
    # City, NBA Cup knockouts) show "A @ B" on BOTH rows, so a plain "vs." test misses them.
    home_abbr = tg["MATCHUP"].str.extract(r"^(\w+) vs\. \w+$|^\w+ @ (\w+)$").bfill(axis=1)[0]
    tg["is_home"] = tg["TEAM_ABBREVIATION"] == home_abbr
    home = tg[tg.is_home].set_index("GAME_ID")
    away = tg[~tg.is_home].set_index("GAME_ID")
    games = pd.DataFrame({
        "game_id": home.index,
        "season": home["SEASON"].values,
        "season_type": home["SEASON_TYPE"].values,
        "game_date": pd.to_datetime(home["GAME_DATE"]).values,
        "home_team_id": home["TEAM_ID"].astype(int).values,
        "home_team": home["TEAM_ABBREVIATION"].values,
        "away_team_id": away.loc[home.index, "TEAM_ID"].astype(int).values,
        "away_team": away.loc[home.index, "TEAM_ABBREVIATION"].values,
        "home_pts": home["PTS"].astype(int).values,
        "away_pts": away.loc[home.index, "PTS"].astype(int).values,
    })
    games["home_win"] = games["home_pts"] > games["away_pts"]
    # 2019-20 restart in the Orlando bubble: neutral site, no fans, so no real home court
    games["bubble"] = (games["season"] == "2019-20") & (games["game_date"] >= "2020-07-30")
    # neutral site: neither row says "vs." (Paris, Mexico City, NBA Cup knockouts), or the bubble
    has_vs = tg.groupby("GAME_ID")["MATCHUP"].apply(lambda s: s.str.contains(" vs. ", regex=False).any())
    games["neutral_site"] = ~games["game_id"].map(has_vs).astype(bool) | games["bubble"]
    return games.sort_values("game_id").reset_index(drop=True)


def parse_game(args: tuple[str, str, int, int]):
    season, game_id, home_id, away_id = args
    path = fetch.game_file("pbp", season, game_id)
    actions = read_json_gz(path)["game"]["actions"]
    ev = normalize_events(actions, game_id, home_id, away_id)
    ann, poss, dq = build_possessions(ev, home_id, away_id)
    ev = pd.concat([ev, ann], axis=1)
    dq.update({
        "game_id": game_id,
        "n_events": len(ev),
        "n_possessions": len(poss),
        "final_home_feed": int(ev["score_home_feed"].iloc[-1]) if len(ev) else None,
        "final_away_feed": int(ev["score_away_feed"].iloc[-1]) if len(ev) else None,
        "pts_home_events": int(ev.loc[ev.is_home == True, "points"].sum()),  # noqa: E712
        "pts_away_events": int(ev.loc[ev.is_home == False, "points"].sum()),  # noqa: E712
    })
    return ev, poss, dq


def run(limit: int = 0, workers: int = 6) -> None:
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    games = build_games_table()
    todo = [(r.season, r.game_id, r.home_team_id, r.away_team_id) for r in games.itertuples()
            if fetch.game_file("pbp", r.season, r.game_id).exists()]
    if limit:
        todo = todo[:limit]
    log.info("parsing %d of %d games", len(todo), len(games))

    evs, posses, dqs = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for ev, poss, dq in tqdm(pool.map(parse_game, todo, chunksize=20), total=len(todo),
                                 desc="parse", unit="game"):
            evs.append(ev)
            posses.append(poss)
            dqs.append(dq)

    events = pd.concat(evs, ignore_index=True)
    possessions = pd.concat(posses, ignore_index=True)
    dq = pd.DataFrame(dqs).merge(games[["game_id", "home_pts", "away_pts"]], on="game_id")

    games["has_pbp"] = games["game_id"].isin(dq["game_id"])
    games.to_parquet(config.PROCESSED_DIR / "games.parquet", index=False)
    events.to_parquet(config.PROCESSED_DIR / "events.parquet", index=False)
    possessions.to_parquet(config.PROCESSED_DIR / "possessions.parquet", index=False)
    dq.to_parquet(config.PROCESSED_DIR / "dq.parquet", index=False)
    log.info("wrote %d games, %d events, %d possessions", len(dq), len(events), len(possessions))


def load_clutch_game_ids() -> set[str]:
    """Games with at least one possession starting in the last 2:00 of the 4th/OT
    with the score within CLUTCH_MARGIN."""
    p = pd.read_parquet(config.PROCESSED_DIR / "possessions.parquet",
                        columns=["game_id", "period", "start_clock", "margin_start"])
    m = (p.period >= 4) & (p.start_clock <= config.CLUTCH_SECONDS) & \
        (p.margin_start.abs() <= config.CLUTCH_MARGIN)
    return set(p.loc[m, "game_id"])
