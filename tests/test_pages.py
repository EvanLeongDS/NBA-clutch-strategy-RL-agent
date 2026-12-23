"""Both dashboard pages run, using the data committed in app/data/."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))


def page(name: str) -> AppTest:
    return AppTest.from_file(str(APP / name), default_timeout=60).run()


def best_action(a: AppTest) -> str:
    return a.subheader[0].value


def test_lineup_page_follows_the_choices():
    a = page("lineups.py")
    assert not a.exception
    names = a.dataframe[1].value.player.tolist()
    assert len(names) == 5
    before = best_action(a)
    # another opponent: other players, and someone else to foul
    team = a.selectbox(key="Their_team")
    team.set_value(next(v for v in (1610612738, 1610612747) if v != team.value)).run()
    assert not a.exception
    assert a.dataframe[1].value.player.tolist() != names and best_action(a) != before
    # our ball, down 3 at the end: a 3 or a timeout
    a.sidebar.radio[0].set_value("We have the ball")
    a.sidebar.slider[0].set_value(4)
    a.sidebar.slider[1].set_value(-3)
    a.run()
    assert not a.exception
    assert "3" in best_action(a) or "timeout" in best_action(a)


def test_only_the_chosen_teams_players_are_offered():
    import engine
    players, teams, _ = engine.load_ratings()
    a = page("lineups.py")
    for team in teams.index:                                   # every team, one side at a time
        a.selectbox(key="Their_team").set_value(team).run()
        assert not a.exception
        five = a.multiselect(key=f"Their_five_{team}")
        roster = players[players.team_id == team]
        assert sorted(o.split(" (")[0] for o in five.options) == sorted(roster.name)
        assert len(five.value) == 5 and set(five.value) <= set(roster.index)
        assert not (roster.status[five.value] == "Out").any()  # injured players are offered, not preselected
    assert [m.label for m in a.multiselect] == ["Our five", "Their five"]


def test_lineup_page_waits_for_five_players():
    a = page("lineups.py")
    five = next(m for m in a.multiselect if m.label == "Our five")
    five.set_value(five.value[:4]).run()
    assert not a.exception and "five players" in a.info[0].value and not a.metric


def test_the_page_says_how_fresh_the_data_is():
    import engine
    info = engine.load_ratings()[2]
    text = page("lineups.py").caption[0].value
    assert ("games through" in text) if info["rosters"] else (info["season"] in text)


def test_league_page_runs():
    a = page("league.py")
    assert not a.exception and a.metric[0].label == "Best action"
