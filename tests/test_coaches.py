"""Who coached when, how decisions are credited, and the ranking (app/coaching.py)."""

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from clutch import config
from clutch.eval import coaches as scoring
from clutch.features import coaches, labels

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))
import coaching  # noqa: E402

P = config.PROCESSED_DIR
needs_games = pytest.mark.skipif(not (P / "possessions.parquet").exists(), reason="needs the parsed games")
SQL_LABELS = Path(__file__).parent / "data" / "sql_labels.csv"


# ------------------------------------------------------------------------------- labels
@needs_games
def test_labels_equal_the_sql_ones():
    """The labels once came from SQL in Postgres; their counts by season and choice were saved."""
    d, _ = labels.load()
    ours = d.groupby(["season", "def_action", "off_action"], dropna=False).size().rename("n").reset_index()
    ref = pd.read_csv(SQL_LABELS, keep_default_na=False).replace("", None)
    key = ["season", "def_action", "off_action"]
    a, b = (x.fillna("-").sort_values(key).reset_index(drop=True) for x in (ours, ref))
    assert a.to_dict("records") == b.to_dict("records")


@needs_games
def test_the_table_of_late_shots_by_leaders_recounts():
    d = labels.load()[0]
    d = d[d.t >= 4]
    x = d.assign(kind=scoring.shot_kinds(d)).dropna(subset=["kind"])
    e = pd.read_parquet(P / "events.parquet", columns=["game_id", "poss_num", "clock", "shot_made"],
                        filters=[("etype", "=", "fg"), ("game_id", "in", list(x.game_id.unique()))])
    e = e.drop_duplicates(["game_id", "poss_num", "clock"]).rename(columns={"clock": "first_attempt_clock"})
    y = x.merge(e, how="left", on=["game_id", "poss_num", "first_attempt_clock"])
    y = y.assign(fouled=y.shot_made.isna(), lead=np.where(y.m >= 3, "3+", "1-2"))
    share = y.groupby("lead").kind.value_counts(normalize=True)
    made = y[~y.fouled].groupby(["lead", "kind"]).shot_made.mean()
    for lead, kinds in scoring.LATE_SHOTS.items():
        for kind, (sh, _, mk) in kinds.items():
            assert sh == pytest.approx(share[lead, kind], abs=0.02)
            if kind != "jumper":                                         # 15 of them: pooled
                assert mk == pytest.approx(made[lead, kind], abs=0.02)
    layups = y[y.kind == "layup"]
    assert scoring.LATE_SHOTS["1-2"]["layup"][1] == pytest.approx(layups.fouled.mean(), abs=0.02)
    assert scoring.LATE_SHOTS["1-2"]["jumper"][2] == pytest.approx(made[:, "jumper"].mean(), abs=0.1)


def possession(**kw) -> pd.DataFrame:
    base = dict(start_clock=20.0, end_clock=0.0, margin_start=0, end_reason="made_fg",
                first_attempt_value=2.0, first_attempt_clock=12.0, tov=0,
                first_def_foul_subtype=None, first_def_foul_clock=np.nan, first_def_foul_before_fga=None,
                first_def_foul_ftg=np.nan, m=0, ftg_def=0)
    return pd.DataFrame([{**base, **kw}])


def test_a_foul_to_give_used_when_ahead_counts_as_fouling():
    foul = dict(first_def_foul_subtype="Personal", first_def_foul_clock=5.0, first_def_foul_before_fga=True)
    ahead = possession(start_clock=6.0, m=-1, ftg_def=1, first_def_foul_ftg=1.0, **foul)
    assert [bool(x.iloc[0]) for x in scoring.used_foul_to_give(ahead)] == [True, True]
    in_bonus = possession(start_clock=6.0, m=-1, ftg_def=0, first_def_foul_ftg=0.0, **foul)
    assert [bool(x.iloc[0]) for x in scoring.used_foul_to_give(in_bonus)] == [False, False]
    did_not = possession(start_clock=6.0, m=-1, ftg_def=1)
    assert [bool(x.iloc[0]) for x in scoring.used_foul_to_give(did_not)] == [True, False]


@pytest.fixture(scope="module")
def solver():
    if not (P / "sim_params_full.json").exists():
        pytest.skip("needs the fitted simulator")
    return scoring.solvers()[0]


def up_one(shot_at: float, start: float = 13.0) -> pd.DataFrame:
    return possession(start_clock=start, t=int(start), m=1, margin_start=1, first_attempt_clock=shot_at,
                      off_action="shoot2", def_action="defend", ftg_off=1, ftg_def=0, game_id="0042500404",
                      season="2025-26", season_type="Playoffs", offense_team_id=1, defense_team_id=2)


def test_a_needless_shot_costs_less_the_later_it_comes(solver):
    # ahead by 1 with the shot clock off, like the end of Game 4 of the 2026 Finals
    offense = [scoring.score(up_one(u), solver).query("ball").iloc[0] for u in (11.1, 6.0, 0.4)]
    assert offense[0].regret > offense[1].regret > offense[2].regret == 0
    assert offense[0].best == offense[1].best == "run_out" and len({x.average for x in offense}) == 1
    # against keeping the ball and probably being fouled, not against a certain win; a layup, unless known
    keep = solver.V[11, 16, 0, 1, 0]
    assert keep < 0.97
    assert np.isclose(offense[0].regret, keep - scoring.leader_shot(solver, 11, "layup", 1, 1, 0))
    dunk = scoring.score(up_one(11.1).assign(shot_kind="dunk"), solver).query("ball").iloc[0]
    assert 0 <= dunk.regret < offense[0].regret


def test_the_usual_cost_is_at_most_the_cost_of_the_earliest_shot(solver):
    usual = scoring.usual_shot_cost(solver, 13, 1, 1, 0)
    mix = lambda u: sum(sh * scoring.early_shot_cost(solver, u, k, 1, 1, 0)                      # noqa: E731
                        for k, (sh, _, _) in scoring.LATE_SHOTS["1-2"].items())
    assert 0 < usual < max(mix(u) for u in range(13))
    assert scoring.score(up_one(11.1), solver).query("ball").iloc[0].average == pytest.approx(usual)


def test_a_team_that_is_behind_has_to_foul_once_the_shot_clock_is_off(solver):
    late = lambda **kw: scoring.score(up_one(1.0, start=20.0).assign(**kw), solver).query("not ball")   # noqa: E731
    fouled = late(def_action="foul_trailing").iloc[0]
    waited = late(end_clock=8.0, off_action="run_out_clock").iloc[0]          # let the clock run 12 s
    assert (fouled.best, fouled.regret) == ("foul", 0)
    assert (waited.choice, waited.best) == ("defend", "foul") and waited.regret > 0.1
    # a shot or a steal before the foul came still counts as going after the ball
    assert late(end_clock=17.0).iloc[0].choice == "foul"
    early = scoring.score(up_one(1.0, start=40.0).assign(end_clock=30.0), solver).query("not ball").iloc[0]
    assert (early.choice, early.best, early.regret) == ("defend", "defend", 0)


def test_too_little_time_to_choose_is_not_scored(solver):
    assert len(scoring.score(up_one(1.0, start=3.4), solver)) == 0
    assert len(scoring.score(up_one(1.0, start=4.0), solver)) == 2


def test_playoff_games_are_named():
    names = {"0042500404": "Finals, Game 4", "0042300311": "Conf. finals, Game 1",
             "0041900155": "Round 1, Game 5", "0052500101": "Play-in", "0022500404": ""}
    assert {k: scoring.stage(k) for k in names} == names
    d = coaching.load()[0]
    assert (d.playoffs == (d.stage.astype(str) != "")).all()


# ------------------------------------------------------------------------------- who coached
@needs_games
def test_every_team_always_has_one_coach():
    t = coaches.tenures()
    assert t.team.nunique() == 30 and t.team_id.notna().all() and (t.start < t.end).all()
    assert (t.groupby("team").start.min() == "2016-10-01").all()
    g = coaches.by_game()                                    # raises unless it finds two coaches per game
    assert not g.duplicated(["game_id", "team_id"]).any()


@needs_games
@pytest.mark.parametrize("team,season,records", [
    ("MIL", "2023-24", {"Adrian Griffin": (30, 13), "Joe Prunty": (2, 1), "Doc Rivers": (17, 19)}),
    ("BKN", "2019-20", {"Kenny Atkinson": (28, 34), "Jacque Vaughn": (7, 3)}),
    ("CLE", "2018-19", {"Tyronn Lue": (0, 6), "Larry Drew": (19, 57)}),
    ("SAC", "2021-22", {"Luke Walton": (6, 11), "Alvin Gentry": (24, 41)})])
def test_records_after_a_change_match_the_official_ones(team, season, records):
    g = pd.read_parquet(P / "games.parquet")
    g = g[(g.season == season) & (g.season_type == "Regular Season")]
    x = coaches.by_game().merge(g[["game_id", "home_team_id", "home_team", "away_team", "home_win"]],
                                on="game_id")
    home = x.team_id == x.home_team_id
    x = x.assign(team=np.where(home, x.home_team, x.away_team), won=home == x.home_win)
    x = x[x.team == team].groupby("coach").won.agg(["sum", "size"])
    assert {c: (int(r["sum"]), int(r["size"] - r["sum"])) for c, r in x.iterrows()} == records


@needs_games
def test_coaches_on_file_match_the_technical_fouls():
    t = coaches.technicals()
    assert len(t) > 1000 and t.ok.mean() > 0.98              # the rest are former head coaches assisting


@needs_games
def test_a_new_coach_is_noticed(tmp_path, monkeypatch):
    now = coaches.tenures().groupby("team_id").coach.last()
    tid = int(now.index[0])
    monkeypatch.setattr(coaches, "RAW", tmp_path)
    monkeypatch.setattr(coaches, "NOTICED", tmp_path / "noticed.json")
    for i, c in now.items():
        name = "Someone New" if i == tid else c
        coaches.write_json_gz(tmp_path / config.CURRENT_SEASON / f"{i}.json.gz", {
            "headers": ["COACH_NAME", "COACH_TYPE"],
            "rowSet": [[name, "Head Coach"], ["An Assistant", "Assistant Coach"]]})
    coaches.refresh(date.today())                            # the files are new, so nothing is downloaded
    noticed = json.loads((tmp_path / "noticed.json").read_text(encoding="utf-8"))
    assert [(x["coach"], x["start"]) for x in noticed] == [("Someone New", date.today().isoformat())]
    assert coaches.tenures().groupby("team_id").coach.last()[tid] == "Someone New"
    coaches.refresh(date.today())                            # and only once
    assert len(json.loads((tmp_path / "noticed.json").read_text(encoding="utf-8"))) == 1


# ------------------------------------------------------------------------------- ranking
def simulated(quality: dict, games: int, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Coaches whose decisions cost 1 point more or less than average, plus noise."""
    rng, d, g = np.random.default_rng(seed), [], []
    for i, (c, q) in enumerate(quality.items()):
        for k in range(games):
            for ball in (True, False):
                d.append(dict(coach=c, game=1000 * i + k, season="2025-26", ball=ball, average=0.02, gap=0.02,
                              regret=0.02 - q + rng.normal(0, 0.02)))
            g.append(dict(coach=c, won=k % 2, expected=0.5, pts_for=4, poss_for=4, pts_against=4,
                          poss_against=4))
    return pd.DataFrame(d), pd.DataFrame(g)


def test_better_decisions_rank_higher():
    quality = {f"c{i}": q for i, q in enumerate(np.linspace(-0.01, 0.01, 9))}
    t = coaching.ranking(*simulated(quality, 200), "coach", 37)
    assert t.index[0] == "c8" and t.index[-1] == "c0" and list(t["rank"]) == list(range(1, 10))
    assert t.p_above["c8"] > 0.99 and t.p_above["c0"] < 0.01 and (t.lo < t.score).all()
    assert (t.score.abs() <= t.raw.abs() + 1e-12).all()      # pulled toward average, never past it


def test_equal_coaches_are_not_told_apart():
    stand_out = []
    for seed in range(10):
        t = coaching.ranking(*simulated({f"c{i}": 0.0 for i in range(30)}, 60, seed), "coach", 37)
        stand_out.append(((t.p_above >= 0.9) | (t.p_above <= 0.1)).mean())
    assert np.mean(stand_out) < 0.05


def test_the_average_coach_scores_zero_every_season():
    d, g, info = coaching.load()
    e = coaching.with_edge(d)
    assert np.allclose(e.groupby(["season", "ball"]).edge.sum(), 0, atol=1e-6)
    assert info["seasons"][0] == "2016-17" and len(info["current"]) == 30
    assert d.team_id.nunique() == 30 and not d.isna().any().any() and (d.regret >= -1e-6).all()
    assert (d.t > scoring.FORCED).all()
    assert np.isclose(g.expected.sum(), len(g) / 2) and g.won.sum() == len(g) / 2      # two teams per game


def test_points_per_possession_are_plausible():
    d, g, info = coaching.load()                             # small integer columns once overflowed here
    t = coaching.ranking(d, g, "team_id", info["close_games_per_82"])
    assert t.pts_for.between(90, 135).all() and t.pts_against.between(90, 135).all()
