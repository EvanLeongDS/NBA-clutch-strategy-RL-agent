"""The live page: ESPN's play log turned into game states, the advice for both teams, and the page itself.
The log is Game 4 of the 2026 Finals (Spurs 106, Knicks 107), trimmed to the fields the code reads."""

import gzip
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
import requests  # noqa: E402
import streamlit as st  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))
import engine  # noqa: E402
import live  # noqa: E402
import look  # noqa: E402

from clutch.parse import possessions  # noqa: E402

SAS, NYK = "24", "18"
NAMES = {SAS: "San Antonio Spurs", NYK: "New York Knicks"}
FILE = Path(__file__).parent / "data" / "espn_2026_finals_game4.json.gz"
LOG = json.loads(gzip.decompress(FILE.read_bytes()))


def until(clock: str, text: str) -> dict:
    """The log as it stood right after this play of the 4th quarter."""
    i = next(i for i, p in enumerate(LOG["plays"]) if p["period"]["number"] == 4
             and p["clock"]["displayValue"] == clock and text in p["text"])
    return {**LOG, "plays": LOG["plays"][: i + 1]}


def overtime() -> dict:
    """The log with an overtime made up of three of its own plays: a miss, the rebound and the tip-in."""
    plays = LOG["plays"]
    pick = lambda text: next(p for p in plays if text in p["text"])                         # noqa: E731
    ot = [{**pick(text), "period": {"number": 5}, "clock": {"displayValue": clock}, "homeScore": home}
          for text, clock, home in (("Brunson misses 30-foot", "4:31", 107),
                                    ("Anunoby offensive", "4:29", 107), ("Anunoby makes tip", "4:28", 109))]
    return {**LOG, "plays": plays + ot}


def event(state: str, period: int, clock: str, away: int, home: int, detail: str = "") -> dict:
    team = lambda i, side, pts: {"homeAway": side, "score": str(pts),                       # noqa: E731
                                 "team": {"id": i, "displayName": NAMES[i]}}
    return {"id": "1", "date": "2026-06-11T00:30Z",
            "status": {"period": period, "displayClock": clock,
                       "type": {"state": state, "shortDetail": detail}},
            "competitions": [{"competitors": [team(NYK, "home", home), team(SAS, "away", away)]}]}


@pytest.fixture(scope="module")
def advisor():
    return live.Advisor(engine.Network(), engine.load_ratings(), NAMES, NYK)


# ------------------------------------------------------------------------------- states
def test_the_state_when_fox_got_the_rebound():
    m = live.moments(until("13.5", "Fox defensive rebound"))[-1]
    assert (m.period, m.clock, m.ball, m.waiting, m.margin(SAS)) == (4, 13.5, SAS, "", 1) and m.clutch
    assert m.to_give == {SAS: 1, NYK: 0} and m.timeouts == {SAS: 1, NYK: 1} and not m.after_timeout
    assert m.floor[SAS] == ("De'Aaron Fox", "Devin Vassell", "Dylan Harper", "Stephon Castle",
                            "Victor Wembanyama")
    assert m.floor[NYK] == ("Jalen Brunson", "Jose Alvarado", "Josh Hart", "Karl-Anthony Towns", "OG Anunoby")


@pytest.mark.parametrize("clock,text,ball,waiting", [
    ("11.1", "blocks De'Aaron Fox", None, "rebound"), ("10.1", "Alvarado defensive rebound", NYK, ""),
    ("30.3", "Hart shooting foul", SAS, "free throws"), ("30.3", "free throw 1 of 2", SAS, "free throws"),
    ("30.3", "free throw 2 of 2", NYK, ""), ("5.7", "Fox personal foul", NYK, ""),
    ("2.1", "tip shot", SAS, ""), ("0.0", "End of the 4th", None, "jump ball")])
def test_who_has_the_ball_after_each_kind_of_play(clock, text, ball, waiting):
    m = live.moments(until(clock, text))[-1]
    assert (m.ball, m.waiting) == (ball, waiting)


def test_only_the_offense_timeout_counts_as_after_a_timeout():
    assert live.moments(until("5.7", "Knicks Full timeout"))[-1].after_timeout          # their own ball
    assert live.moments(until("38.8", "Spurs Full timeout"))[-1].after_timeout
    before = live.moments(until("5.7", "Fox personal foul"))[-1]
    assert not before.after_timeout and before.to_give == {SAS: 0, NYK: 0}             # that was the last one


def test_decisions_are_the_clutch_states_with_a_ball_in_somebodys_hands():
    ms = live.decisions(live.moments(LOG))
    assert len(ms) == 15 and all(m.clutch and m.ball and not m.waiting for m in ms)
    assert [m.clock for m in ms] == sorted((m.clock for m in ms), reverse=True)


def test_foul_and_timeout_rules_match_the_parser():
    for period in (4, 5, 6):
        for clock in (300.0, 180.0, 121.0, 120.0, 5.0):
            for a in range(6):
                for b in range(3):
                    assert (live.fouls_to_give(a, b, period, clock)
                            == possessions.fouls_to_give(a, b, period, clock))
                    for c in range(3):
                        assert (live.timeouts_left(a, b, c, period, clock)
                                == possessions.timeouts_left(a, b, c, period, clock))


def test_the_scoreboard():
    games = live.scoreboard({"events": [
        event("in", 4, "1:58", 100, 104), event("in", 4, "1:58", 97, 104), event("in", 4, "2:01", 100, 104),
        event("in", 3, "0:30", 100, 100), event("in", 5, "39.2", 110, 110),
        event("post", 4, "0.0", 106, 107)]})
    assert [g.clutch for g in games] == [True, False, False, False, True, False]
    assert [g.close for g in games] == [True, True, True, False, True, False]
    assert games[0].clock == 118 and games[4].clock == 39.2 and games[0].margin == 4


def test_the_running_clock_moves_a_live_state_only():
    m = live.moments(until("30.3", "Knicks Full timeout"))[-1]
    g = live.scoreboard({"events": [event("in", 4, "21.0", 106, 105)]})[0]
    assert live.catch_up(m, g).clock == 21.0
    assert live.catch_up(m, live.scoreboard({"events": [event("in", 4, "35.0", 106, 105)]})[0]).clock == 30.3
    loose, later = live.moments(until("11.1", "blocks De'Aaron Fox"))[-1], event("in", 4, "9.0", 106, 105)
    assert live.catch_up(loose, live.scoreboard({"events": [later]})[0]).clock == 11.1


# ------------------------------------------------------------------------------- advice
def test_every_nba_team_is_recognized():
    names = engine.load_ratings()[1].name
    espn = {n: n.replace("Los Angeles Clippers", "LA Clippers") for n in names}
    ad = live.Advisor(engine.Network(), engine.load_ratings(), espn, None)
    assert len(names) == 30 and {ad.team[n] for n in names} == set(names.index)


def test_advice_at_the_end_of_the_game(advisor):
    m = live.moments(until("13.5", "Fox defensive rebound"))[-1]
    assert all(advisor.side(t, m.floor[t])[1] is not None for t in (SAS, NYK))          # all ten are rated
    spurs, knicks = advisor.table(m, SAS), advisor.table(m, NYK)
    # the Knicks will foul whatever the Spurs do, so all of the Spurs' options are close; the exact answer for
    # these ten players has running out the clock first, 0.02 points ahead of attacking the rim
    assert spurs.win[0] > 0.85 and spurs.set_index("action").behind_best["run_out"] < 0.01
    assert knicks.action[0] in ("foul", "foul_worst")        # they cannot let the Spurs run out the clock
    assert knicks.set_index("action").behind_best["defend"] > 0.1
    assert "Press, foul Stephon Castle if he gets it" in knicks.label.tolist()     # behind by 1
    early = live.moments(until("1:22", "Brunson makes"))[-1]
    assert advisor.table(early, NYK).action[0] == "defend"


def test_the_plan_covers_every_second_once(advisor):
    m = live.moments(until("30.3", "Knicks Full timeout"))[-1]
    for team in (SAS, NYK):
        p = advisor.plan(m, team)
        assert p["from"][0] == 30 and p["to"].iloc[-1] == 1
        assert (p["from"][1:].to_numpy() == p["to"][:-1].to_numpy() - 1).all()
    behind = advisor.plan(live.moments(until("1:22", "Brunson makes"))[-1], SAS)
    assert len(behind) > 1


def test_an_unknown_player_makes_the_lineup_average(advisor):
    five = ("Nobody Atall", "Devin Vassell", "Julian Champagnie", "Stephon Castle", "Victor Wembanyama")
    z, rated = advisor.side(SAS, five)
    assert rated is None and (z == advisor.net.average).all()


# ------------------------------------------------------------------------------- the page
def html(a: AppTest, kind: str) -> list[str]:
    """The pieces of the page look.py drew of one kind: "cl-bug" (the scorebug), "cl-tiles" (the scoreboard),
    "cl-pbp" (the play-by-play), "cl-floorbox" (the five on the floor)."""
    return [h.value for h in a.html if f'class="{kind}"' in h.value]


def bug(a: AppTest) -> str:
    return " ".join(html(a, "cl-bug"))


def open_page(monkeypatch, scoreboard, summary=None) -> AppTest:
    def get(path, **params):
        answer = scoreboard if path == "scoreboard" else summary
        if answer is None:
            raise requests.ConnectionError("down")
        return answer

    monkeypatch.setattr(live, "get", get)
    st.cache_data.clear()
    return AppTest.from_file(str(APP / "live_feed.py"), default_timeout=60).run()


def test_a_live_clutch_game_opens_by_itself(monkeypatch, advisor):
    board = {"events": [event("in", 4, "12.0", 106, 105)]}
    a = open_page(monkeypatch, board, until("13.5", "Fox defensive rebound"))
    assert not a.exception and "Spurs at Knicks: Q4, 12.0 left" in bug(a)              # the running clock
    best = advisor.table(live.moments(until("13.5", "Fox defensive rebound"))[-1], SAS).label[0]
    assert a.subheader[0].value == best
    assert a.subheader[1].value.startswith(("Foul", "Press, foul")) and len(a.metric) == 2
    assert all(look.esc(look.team(n).logo) in bug(a) for n in NAMES.values())             # both logos
    floor = html(a, "cl-floorbox")                                                          # ten photos
    assert len(floor) == 2 and all(f.count('class="cl-pl"') == 5 for f in floor)
    assert all(f.count(">Star<") == 1 and f.count(">Weakest FT<") == 1 for f in floor)
    a.segmented_control(key="follow_1").set_value("Knicks").run()
    assert not a.exception and len(a.metric) == 1 and "Knicks" in a.subheader[1].value


def test_the_last_seconds_need_no_warning_box(monkeypatch):
    a = open_page(monkeypatch, {"events": [event("in", 4, "1.2", 106, 107)]},
                  until("1.2", "Spurs Full timeout"))
    assert not a.exception and not a.warning                       # the caveat is in the footnotes
    a = open_page(monkeypatch, {"events": [event("in", 4, "13.5", 106, 105)]},
                  until("13.5", "Fox defensive rebound"))
    assert not a.exception and not a.warning


def test_the_page_says_so_when_nobody_can_decide(monkeypatch):
    a = open_page(monkeypatch, {"events": [event("in", 4, "11.1", 106, 105)]},
                  until("11.1", "blocks De'Aaron Fox"))
    assert not a.exception and "The shot is off" in a.caption[1].value
    a = open_page(monkeypatch, {"events": [event("in", 4, "2.0", 106, 107)]},
                  until("2.3", "Anunoby offensive rebound"))
    assert not a.exception and "play log is behind" in a.caption[1].value


def test_the_page_waits_for_a_clutch_game_on_the_scoreboard(monkeypatch):
    a = open_page(monkeypatch, {"events": [event("in", 2, "5:00", 50, 40), event("pre", 0, "0.0", 0, 0)]})
    assert not a.exception and a.radio(key="live_mode").value == "Today's scoreboard"
    assert html(a, "cl-tiles")[0].count('class="cl-tile ') == 2 and not a.info
    a.radio(key="live_mode").set_value("Live now").run()
    assert not a.exception and "No game is in the clutch" in a.info[0].value
    assert "1 is being played" in a.info[0].value
    a = open_page(monkeypatch, {"events": [event("in", 4, "3:10", 98, 101, "3:10 - 4th")]})
    assert not a.exception and "Getting close: Spurs at Knicks" in a.info[0].value
    a = open_page(monkeypatch, None)
    assert not a.exception and "does not answer" in a.warning[0].value


def serve(monkeypatch, scoreboard, summary):
    monkeypatch.setattr(live, "get", lambda path, **params: scoreboard if path == "scoreboard" else summary)
    st.cache_data.clear()


def test_the_day_a_scoreboard_is_about():
    assert live.slate({"day": {"date": "2026-12-25T00:00Z"}, "events": []}) == date(2026, 12, 25)
    assert live.slate({"events": [event("pre", 0, "0.0", 0, 0)]}) == date(2026, 6, 10)     # 8:30 PM Eastern
    assert live.slate({"events": []}) is None


def test_a_day_without_games_says_so(monkeypatch):
    # on a day without games ESPN answers with the next day that has some: those are not today's
    tomorrow = live.nba_today() + timedelta(days=1)
    board = {"day": {"date": tomorrow.isoformat()}, "events": [event("pre", 0, "0.0", 0, 0, "12:00 PM EST")]}
    a = open_page(monkeypatch, board)
    assert not a.exception and a.radio(key="live_mode").value == "Today's scoreboard"
    assert not html(a, "cl-tiles")
    assert a.info[0].value.startswith("No NBA games today") and f"on {tomorrow:%A}" in a.info[0].value
    a.radio(key="live_mode").set_value("Live now").run()
    assert not a.exception and a.info[0].value.startswith("No NBA games today")
    a = open_page(monkeypatch, {"events": []})
    assert not a.exception and a.info[0].value == f"No NBA games today, {live.nba_today():%A}, " \
        f"{live.nba_today():%B} {live.nba_today().day}."


def test_the_scoreboard_switches_to_a_game_in_the_clutch_once(monkeypatch):
    a = open_page(monkeypatch, {"events": [event("in", 4, "3:10", 98, 101, "3:10 - 4th")]})
    assert a.radio(key="live_mode").value == "Today's scoreboard"
    serve(monkeypatch, {"events": [event("in", 4, "12.0", 106, 105)]}, until("13.5", "Fox defensive rebound"))
    a.run()
    assert not a.exception and a.radio(key="live_mode").value == "Live now"
    assert "Spurs at Knicks" in a.toast[0].value and "Spurs at Knicks" in bug(a)
    a.radio(key="live_mode").set_value("Today's scoreboard").run()                       # going back sticks
    a.run()
    assert not a.exception and a.radio(key="live_mode").value == "Today's scoreboard"


def test_a_final_game_leaves_live_now(monkeypatch):
    a = open_page(monkeypatch, {"events": [event("in", 4, "12.0", 106, 105)]},
                  until("13.5", "Fox defensive rebound"))
    assert "Spurs at Knicks" in bug(a)
    serve(monkeypatch, {"events": [event("post", 4, "0.0", 106, 107, "Final")]}, LOG)
    a.run()
    assert not a.exception and "No game is in the clutch" in a.info[0].value and not bug(a)


def test_the_last_play_says_who_scored(monkeypatch):
    a = open_page(monkeypatch, {"events": [event("in", 4, "2.1", 106, 107)]}, until("2.1", "tip shot"))
    text = " ".join(x.value for x in a.caption)
    assert not a.exception and "Last play: OG Anunoby makes tip shot (Knicks +2)." in text
    a = open_page(monkeypatch, {"events": [event("in", 4, "13.5", 106, 105)]},
                  until("13.5", "Fox defensive rebound"))
    text = " ".join(x.value for x in a.caption)
    assert "Last play: De'Aaron Fox defensive rebound. No points. Last score: " in text and "Spurs +" in text


def test_overtime_is_followed_from_its_first_play(monkeypatch):
    ms = live.moments(overtime())
    assert ms[-1].period == 5 and ms[-1].clock == 268 and ms[-1].timeouts == {SAS: 2, NYK: 2}
    assert live.scoring(ms, ms[-2].n, ms[-1].n)[0][1:] == (NYK, 2)
    a = open_page(monkeypatch, {"events": [event("in", 5, "4:28", 106, 109, "4:28 - OT")]}, overtime())
    assert not a.exception and a.radio(key="live_mode").value == "Live now"
    assert "OT" in a.caption[1].value and "starts again with 2:00 left" in a.caption[1].value


def test_a_finished_game_can_be_replayed(monkeypatch):
    a = open_page(monkeypatch, {"events": [event("post", 4, "0.0", 106, 107)]}, LOG)
    a.radio(key="live_mode").set_value("Replay a finished game").run()
    a.date_input(key="replay_date").set_value(date(2026, 6, 10)).run()
    assert not a.exception and a.subheader[0].value.startswith("Spurs at Knicks, 106–107 · Jun 10")
    assert a.sidebar.segmented_control(key="follow_1").value == "Both teams"         # with the controls
    assert a.slider(key="step_1").max == 15
    a.slider(key="step_1").set_value(10).run()
    assert not a.exception and "13.5 left" in bug(a)
    assert html(a, "cl-pbp")[0].count('class="cl-pr') == 10                             # every play so far
    a.toggle(key="replay_play").set_value(True).run()                                    # moves on by itself
    assert not a.exception and a.slider(key="step_1").value == 11
