"""Ratings as of the last game in the data, and the side vector of any five players."""

from __future__ import annotations

import gzip
import json

import numpy as np
import pandas as pd

from clutch import config
from clutch.features import outcomes, players
from clutch.sim.matchup import PLAYER_COLS, TEAM_COLS, side_from


def season_players(season: str) -> pd.DataFrame:
    """Name, team, games and minutes per player in one regular season."""
    path = config.RAW_DIR / "players" / f"{season}_regular_season.json.gz"
    with gzip.open(path) as f:
        r = json.load(f)["resultSets"][0]
    d = pd.DataFrame(r["rowSet"], columns=r["headers"])
    d = d.rename(columns={"PLAYER_ID": "person_id", "PLAYER_NAME": "name", "TEAM_ID": "team_id",
                          "TEAM_ABBREVIATION": "team", "GP": "gp", "MIN": "minutes"})
    return d[["person_id", "name", "team_id", "team", "gp", "minutes"]].set_index("person_id")


class Ratings:
    """By default as of the end of the last completed season, so the validation ladder is reproducible.
    clutch.update passes this season's files and rosters instead."""

    def __init__(self, player_file=players.PLAYERS, team_file=players.TEAMS, who: pd.DataFrame | None = None):
        self.models = json.loads(outcomes.OUT_FULL.read_text())
        asof = pd.read_parquet(player_file, filters=[("game_id", "=", players.LATEST)])
        now = players.rates(asof, self.models["shrink"])
        who = season_players(config.SEASONS[-1]) if who is None else who
        self.players = now.drop(columns=["team_id", "game_id"]).set_index("person_id").join(who, how="inner")
        self.through = (asof.game_date.iloc[0] - pd.Timedelta(days=1)).date()
        tc = pd.read_parquet(team_file)
        t = players.team_ratings(tc)
        self.teams = t[t.game_id == players.LATEST].set_index("team_id")[TEAM_COLS]
        # the decayed counts behind these ratings, so newer games can be added to them (app/refresh.py)
        self.counts, self.team_counts = asof, tc[tc.game_id == players.LATEST]

    def find(self, name: str) -> int:
        hit = self.players.index[self.players.name == name]
        if len(hit) != 1:
            raise KeyError(name)
        return int(hit[0])

    def five(self, ids) -> np.ndarray:
        """[5, PLAYER_COLS] ratings."""
        return self.players.loc[list(ids), PLAYER_COLS].to_numpy(float)

    def side(self, five: np.ndarray, team_id: int | None = None, home: float = 0.0) -> np.ndarray:
        """The side vector of five players; without a team, a league-average one."""
        t = np.zeros((1, len(TEAM_COLS))) if team_id is None else self.teams.loc[[team_id]].to_numpy(float)
        return side_from(np.asarray(five)[None], t, np.array([home]), self.models)[0]
