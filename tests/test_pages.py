"""Every dashboard page runs, using the data committed in app/data/."""

import html
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))


def page(name: str) -> AppTest:
    return AppTest.from_file(str(APP / name), default_timeout=60).run()


def best_action(a: AppTest) -> str:
    return a.subheader[0].value


def shown(a: AppTest, side: int) -> pd.DataFrame:
    """The five players shown on one side of the lineup page (0 ours, 1 theirs): player and role."""
    box = [h.value for h in a.html if 'class="cl-lineup"' in h.value][side]
    rows = re.findall(r'data-name="([^"]*)" data-role="([^"]*)"', box)
    return pd.DataFrame([(html.unescape(n), html.unescape(r)) for n, r in rows], columns=["player", "role"])


def part(a: AppTest, cls: str) -> str:
    """The html block of a page whose outer element has this class ("" if none)."""
    return next((h.value for h in a.html if f'class="{cls}' in h.value), "")


def test_lineup_page_follows_the_choices():
    a = page("lineups.py")
    assert not a.exception
    them = shown(a, 1)
    assert len(them) == 5 and best_action(a).startswith("Best Action: ")
    before = a.metric[0].value
    # another opponent: other players, someone else to foul and other odds (the best action itself can stay
    # the same: defending is often the answer whoever is on the floor)
    team = a.selectbox(key="Their_team")
    team.set_value(next(v for v in (1610612738, 1610612747) if v != team.value)).run()
    assert not a.exception
    after = shown(a, 1)
    assert set(after.player).isdisjoint(them.player) and a.metric[0].value != before
    weakest = after.player[after.role == "weakest FT"].item()
    assert weakest != them.player[them.role == "weakest FT"].item()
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


def test_switching_sides_turns_the_moment_around():
    a = page("lineups.py")
    us, them = a.selectbox(key="Our_team").value, a.selectbox(key="Their_team").value
    ours, theirs, win = shown(a, 0).player.tolist(), shown(a, 1).player.tolist(), a.metric[0].value
    margin, ball = a.sidebar.slider[1].value, a.sidebar.radio[0].value
    a.button(key="swap").click().run()
    assert not a.exception
    assert (a.selectbox(key="Our_team").value, a.selectbox(key="Their_team").value) == (them, us)
    assert shown(a, 0).player.tolist() == theirs and shown(a, 1).player.tolist() == ours
    assert a.sidebar.slider[1].value == -margin and a.sidebar.radio[0].value != ball
    assert a.sidebar.radio[1].value == "Away"                   # we were at home
    a.button(key="swap").click().run()                          # and back
    assert a.selectbox(key="Our_team").value == us and a.metric[0].value == win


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


def test_team_page_starts_with_the_league_average():
    a = page("league.py")
    assert not a.exception and a.metric[0].label == "Best action"
    assert a.selectbox(key="team_All teams").value == "league"
    banner = part(a, "cl-banner")                       # the league, and the moment on the right
    assert all(x in banner for x in ("League average", "0:30", "Down 2", "Our ball"))
    assert not part(a, "cl-ratebox")                    # rates are a team's own


def test_every_team_is_in_one_division_and_one_conference():
    import core
    teams = core.load_teams()["teams"]
    groups = core.team_groups(teams)
    assert len(teams) == 30 and sorted(groups["All teams"]) == sorted(teams)
    for kind, count, size in (("Conference", 2, 15), ("Division", 6, 5)):
        g = [v for k, v in groups.items() if k.endswith(kind)]
        assert [len(v) for v in g] == [size] * count and sorted(sum(g, [])) == sorted(teams)


@pytest.mark.parametrize("group", ["Eastern Conference", "Western Conference"])
def test_every_team_has_its_own_page(group):
    import core
    teams = core.load_teams()["teams"]
    a = page("league.py")
    a.selectbox(key="group").set_value(group).run()
    keys = core.team_groups(teams)[group]
    menu = a.selectbox(key=f"team_{group}")
    assert menu.options == ["League average", *(teams[k]["name"] for k in keys)]
    seen = set()
    for k in keys:
        a.selectbox(key=f"team_{group}").set_value(k).run()
        assert not a.exception and teams[k]["name"] in part(a, "cl-banner")
        rates = part(a, "cl-ratebox")                                  # its own rates, among the 29 others
        assert rates.count('class="cl-rt"') == 4 and rates.count("<i ") == 4 * 29
        assert f'title="{teams[k]["short"]} ' not in rates             # not a dot of its own
        seen.add((rates, a.metric[1].value))
    assert len(seen) == 15


def test_another_division_lists_only_its_teams():
    a = page("league.py")
    a.selectbox(key="group").set_value("Pacific Division").run()
    a.selectbox(key="team_Pacific Division").set_value("gsw").run()
    assert "Golden State Warriors" in part(a, "cl-banner")
    a.selectbox(key="group").set_value("Atlantic Division").run()
    assert not a.exception and "League average" in part(a, "cl-banner")
    assert [x.split()[-1] for x in a.selectbox(key="team_Atlantic Division").options] == [
        "average", "Celtics", "Nets", "Knicks", "76ers", "Raptors"]


@pytest.mark.parametrize("group", ["Eastern Conference", "Western Conference"])
def test_every_team_has_a_report(group):
    import core
    teams = core.load_teams()["teams"]
    a = page("team_report.py")
    a.selectbox(key="report_group").set_value(group).run()
    seen = set()
    for k in core.team_groups(teams)[group]:
        a.selectbox(key=f"report_team_{group}").set_value(k).run()
        assert not a.exception and a.title[0].value.startswith(teams[k]["name"])
        assert "Head coach" in a.caption[0].value
        tiles = part(a, "cl-ratebox")                                  # record, luck, offense and defense
        assert tiles.count('class="cl-rt"') == 4 and f" of {len(teams)}<" in tiles
        costly = a.table[0].value
        assert len(costly) == 10 and costly.cost.astype(float).is_monotonic_decreasing
        assert len(a.dataframe[1].value) == 30
        seen.add(tuple(m.value for m in a.metric))
    assert len(seen) == 15


def test_costliest_decisions_can_be_limited_to_the_playoffs():
    a = page("team_report.py")
    a.selectbox(key="report_group").set_value("Southwest Division").run()
    a.selectbox(key="report_team_Southwest Division").set_value("sas").run()
    a.select_slider(key="report_seasons").set_value(("2023-24", "2025-26")).run()
    assert "Regular season" in set(a.table[0].value.game)
    a.toggle(key="report_playoffs").set_value(True).run()
    t = a.table[0].value
    assert not a.exception and "Regular season" not in set(t.game)
    assert t.cost.astype(float).is_monotonic_decreasing
    x = t[t.game == "Finals, Game 4"].iloc[0]               # shooting with 11 s left, up 1 in New York
    assert (x.date, x.opponent, x["best choice"]) == ("Jun 10, 2026", "Knicks", "Keep the ball")
    a.select_slider(key="report_seasons").set_value(("2023-24", "2023-24")).run()
    assert not a.exception and "No playoff decisions" in a.info[-1].value


def test_team_report_says_when_there_are_too_few_games():
    a = page("team_report.py")
    for season in ("2016-17", "2026-27"):
        a.select_slider(key="report_seasons").set_value((season, season)).run()
        assert not a.exception and season in a.caption[0].value


def test_coach_rankings():
    import coaching
    a = page("coach_rankings.py")
    assert not a.exception
    t = a.dataframe[0].value
    assert list(t["rank"]) == list(range(1, len(t) + 1)) and t.score.is_monotonic_decreasing
    assert (t.games >= 40).all() and "Steve Kerr" in set(t.coach)
    a.selectbox(key="one_coach").set_value("Steve Kerr").run()
    assert not a.exception and a.metric[0].value.endswith(f"of {len(t)}")
    a.checkbox[0].check().run()
    now = a.dataframe[0].value
    assert not a.exception and set(now.coach) <= set(coaching.load()[2]["current"].values())
    assert list(now["rank"]) == list(range(1, len(now) + 1)) and len(now) < len(t)


def test_coach_rankings_with_little_data():
    a = page("coach_rankings.py")
    a.select_slider(key="coach_seasons").set_value(("2016-17", "2016-17")).run()
    a.slider[0].set_value(150).run()
    assert not a.exception and "Lower the minimum" in a.info[0].value
    a.slider[0].set_value(10).run()
    assert not a.exception and len(a.dataframe[0].value) > 3


def test_how_it_works_comes_last_and_explains_every_step():
    pages = re.findall(r'st\.Page\("([^"]+)"', (APP / "dashboard.py").read_text(encoding="utf-8"))
    assert pages[-1] == "how_it_works.py" and all((APP / p).exists() for p in pages)
    a = page("how_it_works.py")
    assert not a.exception and a.title[0].value == "How it works"
    assert [h.value.split(". ")[0] for h in a.header] == [str(i) for i in range(1, 8)]
    text = " ".join(m.value for m in a.markdown)
    assert all(w in text for w in ("backward induction", "Q-learning", "Double DQN", "empirical Bayes"))
