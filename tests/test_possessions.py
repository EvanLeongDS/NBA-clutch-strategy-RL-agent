"""Unit tests for event normalization and possession reconstruction."""

import pytest
from conftest import AWAY, HOME

from clutch.parse.events import normalize_events, parse_clock
from clutch.parse.possessions import build_possessions, fouls_to_give, timeouts_left


def run(builder):
    ev = normalize_events(builder.actions, "TEST", HOME, AWAY)
    ann, poss, dq = build_possessions(ev, HOME, AWAY)
    return ev.assign(**ann), poss, dq


def reasons(poss):
    return list(zip(poss.offense_team_id.map({HOME: "H", AWAY: "A"}), poss.end_reason, strict=True))


@pytest.mark.parametrize("s, expected", [
    ("PT12M00.00S", 720.0), ("PT01M23.40S", 83.4), ("PT00M00.00S", 0.0), ("PT00M05.90S", 5.9),
])
def test_parse_clock(s, expected):
    assert parse_clock(s) == pytest.approx(expected)


def test_made_shot_and_defensive_rebound_switch_possession(game):
    game.start().make(HOME, 700).miss(AWAY, 690, 3).reb(HOME, 688).tov(HOME, 680).end()
    _, poss, _ = run(game)
    assert reasons(poss) == [("H", "fg_made"), ("A", "dreb"), ("H", "turnover"), ("A", "period_end")]


def test_offensive_rebound_keeps_possession(game):
    game.start().miss(HOME, 700).reb(HOME, 698).make(HOME, 695, 3).end()
    ev, poss, _ = run(game)
    assert reasons(poss)[0] == ("H", "fg_made")
    assert poss.iloc[0].oreb == 1 and poss.iloc[0].points_off == 3
    assert ev.loc[ev.etype == "rebound", "rebound_kind"].tolist() == ["off"]


def test_dead_ball_rebound_after_missed_first_free_throw_is_ignored(game):
    game.start().foul(AWAY, 700, "Shooting").ft(HOME, 700, 1, 2, made=False) \
        .reb(HOME, 700, team_event=True).ft(HOME, 700, 2, 2, made=True).end()
    ev, poss, _ = run(game)
    assert ev.loc[ev.etype == "rebound", "rebound_kind"].tolist() == ["dead"]
    assert reasons(poss)[0] == ("H", "ft")
    assert poss.iloc[0].first_attempt_value == 2  # fouled 2-pt attempt


def test_missed_last_free_throw_is_live(game):
    game.start().foul(AWAY, 700, "Shooting").ft(HOME, 700, 1, 2).ft(HOME, 700, 2, 2, made=False) \
        .reb(AWAY, 698).end()
    _, poss, _ = run(game)
    assert reasons(poss)[:2] == [("H", "dreb"), ("A", "period_end")]


def test_and_one_ends_possession_after_the_free_throw(game):
    game.start().make(HOME, 700).foul(AWAY, 700, "Shooting").ft(HOME, 700, 1, 1).end()
    _, poss, _ = run(game)
    assert reasons(poss)[0] == ("H", "ft")
    assert poss.iloc[0].points_off == 3


def test_flagrant_free_throws_keep_the_ball(game):
    game.start().foul(AWAY, 700, "Flagrant Type 1") \
        .ft(HOME, 700, 1, 2, kind="Flagrant").ft(HOME, 700, 2, 2, kind="Flagrant") \
        .make(HOME, 690).end()
    _, poss, _ = run(game)
    assert reasons(poss)[0] == ("H", "fg_made")
    assert poss.iloc[0].points_off == 4


def test_loose_ball_foul_by_offense_switches_possession(game):
    game.start().miss(HOME, 700).foul(HOME, 698, "Loose Ball").make(AWAY, 690).end()
    _, poss, _ = run(game)
    assert reasons(poss)[:2] == [("H", "off_team_foul"), ("A", "fg_made")]


def test_inferred_boundary_when_feed_skips_a_change(game):
    # a jump ball the parser cannot resolve: the away team simply shoots next
    game.start().miss(HOME, 700)._add(4, 698, None, "Jump Ball", "", "Jump Ball").make(AWAY, 690).end()
    _, poss, dq = run(game)
    assert dq["inferred_boundaries"] == 1
    assert reasons(poss)[:2] == [("H", "inferred"), ("A", "fg_made")]


def test_score_is_derived_from_event_points(game):
    game.start().make(HOME, 700, 3).make(AWAY, 690).miss(HOME, 685).reb(AWAY, 683) \
        .foul(HOME, 680, "Shooting").ft(AWAY, 680, 1, 2).ft(AWAY, 680, 2, 2).end()
    ev, poss, _ = run(game)
    assert (ev.score_home.iloc[-1], ev.score_away.iloc[-1]) == (3, 4)
    assert reasons(poss) == [("H", "fg_made"), ("A", "fg_made"), ("H", "dreb"), ("A", "ft"),
                             ("H", "period_end")]
    assert poss.margin_start.tolist() == [0, -3, 1, -1, -1]


def test_intentional_foul_state_in_last_two_minutes(game):
    # home is up 3 with 30s left, away inbounds; home uses its foul to give, then fouls again
    game.start(clock=720).make(HOME, 100, 3) \
        .foul(HOME, 30, "Personal", marker="T2") \
        .foul(HOME, 28, "Personal", marker="PN").ft(AWAY, 28, 1, 2).ft(AWAY, 28, 2, 2).end()
    ev, poss, dq = run(game)
    fouls = ev[ev.etype == "foul"]
    assert fouls.ftg_before.tolist() == [1, 0]
    assert dq["ftg_marker_mismatch"] == 0
    away = poss[poss.offense_team_id == AWAY].iloc[0]
    assert away.ftg_def_start == 1 and away.first_def_foul_before_fga
    assert away.end_reason == "ft" and away.points_off == 2


@pytest.mark.parametrize("fouls, last2, period, clock, expected", [
    (0, 0, 4, 300, 4),   # early: 4 to give
    (3, 0, 4, 300, 1),
    (4, 0, 4, 300, 0),   # in the penalty
    (0, 0, 4, 120, 1),   # inside 2:00: at most 1
    (2, 1, 4, 60, 0),    # already used the one foul inside 2:00
    (4, 0, 4, 60, 0),
    (2, 0, 5, 120, 1),   # overtime limit is 3
    (3, 0, 5, 200, 0),
])
def test_fouls_to_give(fouls, last2, period, clock, expected):
    assert fouls_to_give(fouls, last2, period, clock) == expected


@pytest.mark.parametrize("game_used, period_used, last3, period, clock, expected", [
    (0, 0, 0, 4, 600, 4),  # max 4 in the 4th
    (5, 0, 0, 4, 600, 2),  # 7 per game
    (0, 0, 0, 4, 120, 2),  # max 2 after 3:00
    (3, 2, 1, 4, 120, 1),
    (7, 0, 0, 5, 200, 2),  # 2 per overtime
    (7, 2, 0, 5, 200, 0),
])
def test_timeouts_left(game_used, period_used, last3, period, clock, expected):
    assert timeouts_left(game_used, period_used, last3, period, clock) == expected


def test_event_without_a_team_does_not_crash(game):
    # e.g. "Excess Timeout Turnover" is logged with teamId 0 and personId 0
    game.start().make(HOME, 700)._add(4, 690, None, "Turnover", "Excess Timeout Turnover",
                                       "Excess Timeout Turnover").make(AWAY, 680).end()
    _, poss, _ = run(game)
    assert reasons(poss)[:2] == [("H", "fg_made"), ("A", "fg_made")]


def test_player_named_missi_makes_count(game):
    game.start()._add(4, 700, HOME, "Free Throw", "Free Throw 1 of 1",
                      "Missi Free Throw 1 of 1 (1 PTS)")
    game.miss(AWAY, 690).end()
    ev, _, _ = run(game)
    assert ev.loc[ev.etype == "ft", "points"].tolist() == [1]


def test_transition_take_foul_gives_ball_back(game):
    # since 2022-23: 1 FT + possession, outside the last 2:00
    game.start(clock=720).foul(AWAY, 600, "Transition Take") \
        .ft(HOME, 600, 1, 1).make(HOME, 590).end()
    _, poss, dq = run(game)
    assert dq["inferred_boundaries"] == 0
    assert reasons(poss)[0] == ("H", "fg_made") and poss.iloc[0].points_off == 3


def test_blocking_foul_subtypes_count_as_team_fouls(game):
    game.start().foul(AWAY, 700, "Shooting Block").ft(HOME, 700, 1, 2).ft(HOME, 700, 2, 2).end()
    ev, poss, _ = run(game)
    assert ev.loc[ev.etype == "foul", "team_foul"].all()
    assert poss.iloc[0].first_attempt_value == 2


def test_bare_free_throw_description_is_a_miss(game):
    # some 2016-17 misses are logged as just "Free Throw 2 of 2"
    game.start().foul(AWAY, 700, "Shooting")
    game._add(4, 700, HOME, "Free Throw", "Free Throw 1 of 2", "X Free Throw 1 of 2 (1 PTS)")
    game._add(4, 700, HOME, "Free Throw", "Free Throw 2 of 2", "Free Throw 2 of 2")
    game.reb(AWAY, 698).end()
    ev, poss, _ = run(game)
    assert ev.loc[ev.etype == "ft", "points"].tolist() == [1, 0]
    assert reasons(poss)[0] == ("H", "dreb")


def test_charge_with_team_foul_marker_counts_but_turnover_ends_possession(game):
    # 2016-18 era: charges carried a team-foul number, e.g. "(P2.T1)"
    game.start()._add(4, 700, HOME, "Foul", "Offensive Charge", "X Offensive Charge Foul (P2.T1) (Ref)")
    game.tov(HOME, 700).make(AWAY, 690).end()
    ev, poss, dq = run(game)
    assert ev.loc[ev.etype == "foul", "team_foul"].tolist() == [True]
    assert dq["inferred_boundaries"] == 0
    assert reasons(poss)[:2] == [("H", "turnover"), ("A", "fg_made")]


def test_inbound_foul_gives_one_shot_and_the_ball(game):
    game.start(clock=720).make(HOME, 100)._add(4, 46, HOME, "Foul", "Inbound", "X IN.FOUL (P3.PN) (Ref)")
    game.ft(AWAY, 46, 1, 1).make(AWAY, 34).end()
    _, poss, dq = run(game)
    assert dq["inferred_boundaries"] == 0
    away = poss[poss.offense_team_id == AWAY].iloc[0]
    assert away.end_reason == "fg_made" and away.points_off == 3


def test_and_one_free_throw_logged_before_its_basket(game):
    game.start().foul(AWAY, 265, "Shooting").ft(HOME, 265, 1, 1).make(HOME, 264, 3).make(AWAY, 250).end()
    _, poss, dq = run(game)
    assert dq["inferred_boundaries"] == 0
    assert reasons(poss)[:2] == [("H", "fg_made"), ("A", "fg_made")]
    assert poss.iloc[0].points_off == 4
