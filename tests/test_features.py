"""Lineups, segments and ratings on small hand-made inputs."""

import numpy as np
import pandas as pd
import pytest

from clutch.features.lineups import game_lineups
from clutch.features.outcomes import phase
from clutch.features.players import _asof
from clutch.features.segments import shot_zone, split_possession
from clutch.update import carry_forward, plain

A, B = 1, 2


def ev(num, period, clock, team, etype, person=0, name=None, on=True, poss=0):
    return (num, period, clock, team, etype, person, name, on and etype != "sub", poss)


def test_lineups_follow_substitutions():
    names = {(A, "Six"): 6, (B, "Sixty"): 60}
    events = [ev(i, 4, 700 - i, A, "fg", p) for i, p in enumerate((1, 2, 3, 4))]
    events += [ev(10 + i, 4, 600 - i, B, "rebound", p) for i, p in enumerate((10, 20, 30, 40, 50))]
    events += [ev(20, 4, 100, A, "sub", 5, "Six"),       # 5 never did anything, but goes out: he started
               ev(21, 4, 90, A, "fg", 6, poss=1), ev(22, 4, 80, B, "sub", 10, "Sixty"),
               ev(23, 4, 70, B, "fg", 60, poss=2)]
    out = list(game_lineups(events, lambda t, n: names.get((t, n)), periods_from=4))
    assert out[0][5][A] == frozenset({1, 2, 3, 4, 5})
    assert out[-1][5] == {A: frozenset({1, 2, 3, 4, 6}), B: frozenset({20, 30, 40, 50, 60})}


def test_silent_starter_carries_over_from_the_last_period():
    events = [ev(i, 3, 500 - i, A, "fg", p) for i, p in enumerate((1, 2, 3, 4, 5))]
    events += [ev(10 + i, 4, 500 - i, A, "fg", p) for i, p in enumerate((1, 2, 3, 4))]   # 5 is silent
    out = list(game_lineups(events, lambda t, n: None))
    assert out[-1][5][A] == frozenset({1, 2, 3, 4, 5})


def row(clock, team, etype, sub="", person=0, value=None, made=None, x=0, y=0, ft=(None, None), kind=None,
        foul=None, pts=0, reb=None, ftg=None):
    return (clock, team, etype, sub, person, value, made, x, y, *ft, kind, foul, pts, reb, ftg)


def test_miss_rebound_putback_and_one():
    segs = split_possession(30.0, -2, A, [
        row(20.0, A, "fg", person=7, value=3, made=False, x=0, y=250), row(18.5, A, "rebound", reb="off"),
        row(17.0, A, "fg", person=8, value=2, made=True, pts=2), row(17.0, B, "foul", "Shooting", ftg=0),
        row(17.0, A, "ft", person=8, made=True, ft=(1, 1), kind="normal", foul="Shooting", pts=1)])
    assert [(s["kind"], s["outcome"], s["m"]) for s in segs] == [("live", "shot", -2), ("orb", "shot", -2)]
    assert segs[0]["oreb"] is True and not segs[0]["made"]
    assert segs[1]["and1"] and segs[1]["person"] == 8


def test_timeout_foul_and_free_throws():
    segs = split_possession(12.0, 1, A, [
        row(12.0, A, "timeout"), row(9.0, B, "foul", "Personal", ftg=1),       # a foul to give
        row(7.5, B, "foul", "Personal Take", ftg=0),
        row(7.5, A, "ft", person=9, made=True, ft=(1, 2), kind="normal", foul="Personal Take", pts=1),
        row(7.5, A, "ft", person=9, made=True, ft=(2, 2), kind="normal", foul="Personal Take", pts=1)])
    assert [(s["kind"], s["outcome"]) for s in segs] == [("ato", "foul"), ("side", "foul")]
    assert segs[1]["person"] == 9 and segs[0]["ftg"] == 1


def test_fouled_shot_and_no_shot():
    s = split_possession(5.0, -3, A, [row(2.0, A, "ft", person=4, ft=(1, 3), kind="normal", foul="Shooting")])
    assert s[0]["fouled"] and s[0]["value"] == 3
    assert split_possession(1.0, -3, A, [])[0]["outcome"] == "end"


def test_zones_and_phases():
    assert list(shot_zone([2, 2, 3, 3], [10, 0, 230, 0], [10, 150, 20, 250])) == [
        "rim", "mid", "corner3", "above3"]
    assert list(phase(["live", "live", "orb", "live", "ato", "live"], [60, 60, 40, 9, 60, 60],
                      [55, 40, 38, 3, 55, 48])) == ["quick", "late", "putback", "le5", "gt24", "gt24"]


def test_ratings_never_see_the_game_itself():
    d = pd.DataFrame({"id": [1, 1, 1, 2], "x": [10.0, 20.0, 99.0, 5.0],
                      "game_date": pd.to_datetime(["2024-01-01", "2024-01-11", "2024-01-21", "2024-01-21"])})
    out = _asof(d, "id", ["x"], half_life=10.0)[:, 0]
    assert out == pytest.approx([0.0, 5.0, 12.5, 0.0])
    d.loc[2, "x"] = 0.0
    assert np.allclose(_asof(d, "id", ["x"], half_life=10.0)[:, 0], out)


def test_carrying_ratings_forward_equals_recomputing_them():
    rng = np.random.default_rng(0)
    days = pd.to_timedelta(np.sort(rng.integers(0, 300, 60)), unit="D")
    d = pd.DataFrame({"id": rng.integers(0, 5, 60), "x": rng.random(60), "y": rng.random(60),
                      "game_date": pd.Timestamp("2025-01-01") + days})
    d.loc[59, "id"] = 9                                                  # someone new after the cut
    cut, today = d.game_date[40], d.game_date.max() + pd.Timedelta(days=1)

    def latest(rows, when):
        """What features.players leaves on file: everyone's counts on one date."""
        end = pd.DataFrame({"id": rows.id.unique(), "x": 0.0, "y": 0.0, "game_date": when})
        a = pd.concat([rows, end]).sort_values(["id", "game_date"], kind="stable", ignore_index=True)
        a[["x", "y"]] = _asof(a, "id", ["x", "y"], half_life=60.0)
        return a.drop_duplicates("id", keep="last")

    old, new = d[d.game_date < cut], d[d.game_date >= cut]
    got = carry_forward(latest(old, cut), new, "id", ["x", "y"], ["x", "y"], 60.0, today)
    want = latest(d, today).set_index("id")[["x", "y"]].sort_index()
    assert np.allclose(got.sort_index(), want)


def test_names_match_across_sources():
    assert plain("Luka Dončić") == plain("Luka Doncic")
    assert plain("Jimmy Butler III") == plain("Jimmy Butler") and plain("P.J. Washington") == "pj washington"
    assert plain("Kevin Porter Jr.") == "kevin porter" != plain("Michael Porter Jr.")
