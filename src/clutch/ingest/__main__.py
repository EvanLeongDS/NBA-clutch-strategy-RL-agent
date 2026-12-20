"""CLI for the raw-data backfill.

    python -m clutch.ingest backfill            # game lists + player stats + play-by-play
    python -m clutch.ingest rotation --clutch   # lineups, only for games with a clutch window
    python -m clutch.ingest pbp --limit 20      # quick smoke test
    python -m clutch.ingest upload              # copy data/raw to Azure Blob (optional)
"""

from __future__ import annotations

import argparse
import logging

from clutch import config
from clutch.ingest import fetch


def _game_list(args) -> list[tuple[str, str]]:
    games = fetch.all_game_ids()
    games = [g for g in games if g[0] in args.seasons]
    if getattr(args, "clutch", False):
        from clutch.parse.pipeline import load_clutch_game_ids
        keep = load_clutch_game_ids()
        games = [g for g in games if g[1] in keep]
    if args.limit:
        games = games[: args.limit]
    return games


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m clutch.ingest")
    p.add_argument("command", choices=["games", "players", "pbp", "rotation", "backfill", "upload"])
    p.add_argument("--seasons", nargs="+", default=config.SEASONS)
    p.add_argument("--limit", type=int, default=0, help="only the first N games (testing)")
    p.add_argument("--clutch", action="store_true",
                   help="rotation only: restrict to games that have a clutch window")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("clutch.ingest")

    if args.command in ("games", "backfill"):
        for s in args.seasons:
            for st in config.SEASON_TYPES:
                fetch.fetch_games(s, st)
                n = fetch.load_games(s, st)["GAME_ID"].nunique()
                log.info("game list %s %s: %d games", s, st, n)
    if args.command in ("players", "backfill"):
        for s in args.seasons:
            for st in config.SEASON_TYPES:
                fetch.fetch_players(s, st)
        log.info("player season stats done")
    if args.command in ("pbp", "backfill"):
        fetch.fetch_per_game("pbp", _game_list(args))
    if args.command == "rotation":
        fetch.fetch_per_game("rotation", _game_list(args))
    if args.command == "upload":
        from clutch.ingest.blob import upload_raw
        upload_raw()


if __name__ == "__main__":
    main()
