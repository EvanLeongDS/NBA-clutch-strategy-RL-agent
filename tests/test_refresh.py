"""The dashboard keeping its ratings, rosters and injuries current from ESPN (app/refresh.py).

The game is Nuggets at Trail Blazers, Dec 15 2026, from ESPN's feed, trimmed to the fields the code reads. Its
answer key is what clutch.features.players counted for the same game from stats.nba.com."""

import gzip
import json
import sys
from copy import deepcopy
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from clutch import config
from clutch.features import players, segments

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))
import engine  # noqa: E402
import live  # noqa: E402
import refresh  # noqa: E402

DATA = Path(__file__).parent / "data"
GAME = "401910116"
SUMMARY = json.loads(gzip.decompress((DATA / f"espn_game_{GAME}.json.gz").read_bytes()))
NBA = json.loads((DATA / f"espn_game_{GAME}_nba.json").read_text())
TEAMS = pd.read_parquet(APP / "data" / "teams.parquet").set_index("team_id").name
COMPETITORS = SUMMARY["header"]["competitions"][0]["competitors"]


def test_the_same_counts_and_settings_as_the_full_update():
    assert (refresh.SKILL, refresh.ROLE, refresh.TEAM) == (players.SKILL, players.ROLE, players.TEAM)
    assert (refresh.SKILL_HALF_LIFE, refresh.ROLE_HALF_LIFE, refresh.TEAM_HALF_LIFE) == (
        players.SKILL_HALF_LIFE, players.ROLE_HALF_LIFE, players.TEAM_HALF_LIFE)
    assert refresh.VOLUME_BINS == players.VOLUME_BINS and refresh.STATS == players.STATS
    assert refresh.TEAM_STATS == players.TEAM_STATS and refresh.TEAM_K == players.TEAM_K
    assert tuple(refresh.ZONES) == segments.ZONES and len(refresh.SEASON_TYPES) == len(config.SEASON_TYPES)


def test_shot_zones_from_whole_feet():
    zone = refresh.zone
    assert zone(2, {"x": 25, "y": 1}, "") == "rim" and zone(2, {"x": 28, "y": 4}, "") == "rim"    # 5 feet
    assert zone(2, {"x": 30, "y": 1}, "") == "mid"                                                 # 5.1 feet
    assert zone(3, {"x": 2, "y": 3}, "") == "corner3" and zone(3, {"x": 48, "y": -1}, "") == "corner3"
    assert zone(3, {"x": 3, "y": 10}, "") == "above3"
    nowhere = {"x": -214748340, "y": -214748365}                                   # how ESPN marks no spot
    assert zone(2, nowhere, "misses 3-foot layup") == "rim" and zone(2, None, "makes 17-foot jumper") == "mid"


def test_one_game_is_counted_as_stats_nba_com_counts_it():
    ids = refresh.team_map(TEAMS, COMPETITORS)
    pl, tm = refresh.game_logs(SUMMARY, ids)
    assert {str(r.team_id): {c: getattr(r, c) for c in refresh.TEAM} for r in tm.itertuples()} == NBA["teams"]
    pl = pl.merge(refresh.minutes(SUMMARY, ids)[["espn_id", "name"]], on="espn_id")
    assert len(pl) == len(NBA["players"])
    for name, want in NBA["players"].items():
        got = pl[pl.name.map(live.plain) == live.plain(name)]
        assert len(got) == 1, name
        assert got[list(want)].iloc[0].to_dict() == want, name
    assert any("Heave" in p["type"]["text"] for p in SUMMARY["plays"])     # left out, as stats.nba.com does


def test_counts_become_ratings_as_in_the_full_update():
    rng = np.random.default_rng(0)
    asof = pd.DataFrame(rng.poisson(30, (40, len(players.SKILL + players.ROLE))).astype(float),
                        columns=players.SKILL + players.ROLE)
    for s in (*refresh.ZONES, "ft"):
        asof[f"m_{s}"] = np.minimum(asof[f"m_{s}"], asof[f"a_{s}"])
    asof = asof.assign(person_id=range(40), game_id=players.LATEST, team_id=0)
    shrink = {s: {"prior": list(rng.uniform(.3, .8, len(players.VOLUME_BINS[s]) + 1)), "k": 40, "league": .5}
              for s in players.STATS}
    got = refresh.rates(asof.set_index("person_id"), shrink)
    want = players.rates(asof, shrink).set_index("person_id")[got.columns]
    pd.testing.assert_frame_equal(got, want)

    t = pd.DataFrame(rng.poisson(300, (30, len(players.TEAM))).astype(float), columns=players.TEAM)
    for num, den in players.TEAM_STATS.values():
        t[den] = t[num] + rng.poisson(300, 30)
    t = t.assign(team_id=range(30), game_id=players.LATEST, game_date=pd.Timestamp("2026-12-23"))
    got = refresh.team_ratings(t.set_index("team_id"))
    want = players.team_ratings(t).set_index("team_id")[got.columns]
    pd.testing.assert_frame_equal(got, want)

    update = pytest.importorskip("clutch.update")
    old = asof.assign(game_date=pd.Timestamp("2026-12-01"))
    new = asof.head(5).assign(game_date=pd.Timestamp("2026-12-20"), use=3.0, gp=1.0)
    day = pd.Timestamp("2026-12-24")
    for cols, source, h in ((players.SKILL, players.SKILL, 500.0), (players.ROLE, refresh.ROLE_FROM, 60.0)):
        pd.testing.assert_frame_equal(refresh.carry_forward(old, new, "person_id", cols, source, h, day),
                                      update.carry_forward(old, new, "person_id", cols, source, h, day))


def test_players_are_matched_by_name_and_team_and_a_debut_gets_an_id_of_his_own():
    known = pd.DataFrame({"name": ["Jalen Williams", "Jalen Williams", "Nikola Jokić"],
                          "team_id": [1, 2, 3]}, index=[10, 20, 30])
    espn = pd.DataFrame({"espn_id": ["7", "8", "9"], "name": ["Jalen Williams", "Nikola Jokic", "Rookie One"],
                         "team_id": [2, 3, 1]})
    assert refresh.person_ids(espn, known) == {"7": 20, "8": 30, "9": -9}


def test_a_log_espn_has_not_finished_is_not_used(tmp_path):
    late = deepcopy(SUMMARY)
    late["plays"] = late["plays"][:-40]                                  # the last score is not the final one
    g = {"id": GAME, "day": "2026-12-15", "season": "2026-27", "competitors": COMPETITORS}
    assert refresh.game(g, TEAMS, tmp_path, lambda path, **_: late) is None and not list(tmp_path.iterdir())
    # a log that ends the game a basket off the final score (a scoring change it never got) is complete
    changed = deepcopy(SUMMARY)
    home = next(c for c in changed["header"]["competitions"][0]["competitors"] if c["homeAway"] == "home")
    home["score"] = str(int(home["score"]) + 2)
    assert refresh.game(g, TEAMS, tmp_path, lambda path, **_: changed) is not None
    assert refresh.game(g, TEAMS, tmp_path, None)["day"] == "2026-12-15"              # now from the cache


def test_someone_who_played_seconds_has_played():
    brief = deepcopy(SUMMARY)
    side = brief["boxscore"]["players"][0]["statistics"][0]
    a = next(a for a in side["athletes"] if a.get("stats"))
    a["stats"][side["names"].index("MIN")] = "0"
    ids = refresh.team_map(TEAMS, COMPETITORS)
    assert len(refresh.minutes(brief, ids)) == len(refresh.minutes(SUMMARY, ids))


def fake_espn(day, calls: list):
    """ESPN as refresh() asks it: one finished game on `day`, a preseason game and an NBA Cup final that do
    not count, both teams' rosters with one player out."""
    event = {"id": GAME, "season": {"year": 2027, "type": 2}, "status": {"type": {"state": "post"}},
             "competitions": [{"competitors": COMPETITORS, "type": {"abbreviation": "STD"}}]}
    preseason = {**event, "id": "1", "season": {"year": 2027, "type": 1}}
    cup_final = {**event, "id": "2",
                 "competitions": [{"competitors": COMPETITORS, "type": {"abbreviation": "CC"}}]}
    roster = {}
    for side in SUMMARY["boxscore"]["players"]:
        athletes = [a["athlete"] for block in side["statistics"] for a in block["athletes"]]
        roster[side["team"]["id"]] = [{"id": a["id"], "displayName": a["displayName"],
                                       "injuries": [{"status": "Out"}] if i == 0 else []}
                                      for i, a in enumerate(athletes)]

    def get(path, **params):
        calls.append(path)
        if path == "scoreboard":
            return {"events": [event, preseason, cup_final] if params["dates"] == f"{day:%Y%m%d}" else []}
        if path == "summary":
            assert params["event"] == GAME
            return SUMMARY
        if path == "teams":
            return {"sports": [{"leagues": [{"teams": [{"team": c["team"]} for c in COMPETITORS]}]}]}
        return {"athletes": roster[path.split("/")[1]]}
    return get, roster


def test_the_dashboard_adds_new_games_by_itself(tmp_path):
    counts = pd.read_parquet(APP / "data" / "counts.parquet")
    base = json.loads((APP / "data" / "side_models.json").read_text(encoding="utf-8"))
    day = counts.game_date.iloc[0].date()                       # the first day the counts do not include
    calls = []
    get, roster = fake_espn(day, calls)
    info = refresh.refresh(cache=tmp_path, get=get, today=day + timedelta(1))
    assert info["through"] == day.isoformat() and info["baseline"] == base["through"]
    assert refresh.data_dir(cache=tmp_path) == tmp_path / "current"

    new, teams, _ = engine.load_ratings(tmp_path / "current")
    old = pd.read_parquet(APP / "data" / "players.parquet").set_index("person_id")
    ids = refresh.team_map(TEAMS, COMPETITORS)
    assert set(new.team_id) == set(ids.values()) and len(teams) == 30        # only these two rosters here
    box = refresh.minutes(SUMMARY, ids)
    played = new[new.name.map(live.plain).isin(box.name.map(live.plain)) & new.index.isin(old.index)]
    assert len(played) >= 15 and (played.gp == old.gp[played.index] + 1).all()      # a game more each
    out = {live.plain(a[0]["displayName"]) for a in roster.values()}
    assert set(new.name[new.status == "Out"].map(live.plain)) <= out
    assert new[engine.PLAYER_COLS].notna().all().all() and (new.p_ft.between(0.3, 1)).all()

    # the next refresh asks ESPN again only for the day that is not over, and never for the game again
    calls.clear()
    refresh.refresh(cache=tmp_path, get=get, today=day + timedelta(1))
    assert calls.count("scoreboard") == 1 and "summary" not in calls

    # a newer full update shipped with the app: back to app/data until the next refresh builds on it
    mine = json.loads((tmp_path / "current" / "side_models.json").read_text(encoding="utf-8"))
    (tmp_path / "current" / "side_models.json").write_text(json.dumps({**mine, "baseline": "2020-01-01"}))
    assert refresh.data_dir(cache=tmp_path) == engine.DATA


def test_nothing_starts_when_turned_off(monkeypatch):
    monkeypatch.setenv("CLUTCH_REFRESH", "0")
    assert refresh.start() is None
