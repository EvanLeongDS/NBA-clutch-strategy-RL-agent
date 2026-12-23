"""Project-wide settings. Override anything via environment variables or a .env file."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(REPO_ROOT / ".env")

DATA_DIR = Path(os.getenv("CLUTCH_DATA_DIR", REPO_ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

# The ten most recent completed seasons (as of Dec 2026).
# Rule changes inside this window worth knowing about:
#   2017-18  timeouts cut to 7 per game (2016-17 timeouts-left values are approximate)
#   2018-19  shot clock resets to 14 (not 24) after an offensive rebound
#   2019-20  season paused; restarted in the Orlando bubble (neutral site, no fans)
#   2020-21  72-game season, limited or no fans
#   2022-23  transition take foul = 1 FT + possession
SEASONS = [
    "2016-17", "2017-18", "2018-19", "2019-20", "2020-21",
    "2021-22", "2022-23", "2023-24", "2024-25", "2025-26",
]
SEASON_TYPES = ["Regular Season", "Playoffs"]

# The season being played. Never used to fit or validate anything: `python -m clutch.update` uses it to keep
# the dashboard's ratings, rosters and injuries current. When it ends, move it into SEASONS.
CURRENT_SEASON = "2026-27"

# Definition of a "clutch" situation for this project.
CLUTCH_SECONDS = 120  # last 2:00 of the 4th quarter or any overtime
CLUTCH_MARGIN = 6  # score within 6 points

DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql+psycopg://clutch:clutch@localhost:5432/clutch"
)

# Seconds to wait between stats.nba.com requests. Going faster gets you throttled.
REQUEST_DELAY = float(os.getenv("NBA_REQUEST_DELAY", "0.7"))
REQUEST_TIMEOUT = int(os.getenv("NBA_REQUEST_TIMEOUT", "30"))

# Optional Azure Blob landing zone for raw JSON.
AZURE_STORAGE_ACCOUNT = os.getenv("AZURE_STORAGE_ACCOUNT")  # e.g. "stnbaclutch"
AZURE_STORAGE_CONTAINER = os.getenv("AZURE_STORAGE_CONTAINER", "raw")
