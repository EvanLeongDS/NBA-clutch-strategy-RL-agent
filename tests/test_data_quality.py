"""Data-quality checks on the real processed data (skipped until it exists).

Run `python -m clutch.parse` first.
"""

import pandas as pd
import pytest

from clutch import config

P = config.PROCESSED_DIR
pytestmark = [
    pytest.mark.data,
    pytest.mark.skipif(not (P / "possessions.parquet").exists(), reason="no processed data"),
]


@pytest.fixture(scope="module")
def dq():
    return pd.read_parquet(P / "dq.parquet")


@pytest.fixture(scope="module")
def poss():
    return pd.read_parquet(P / "possessions.parquet")


def test_event_points_reconcile_with_box_score(dq):
    ok = (dq.pts_home_events == dq.home_pts) & (dq.pts_away_events == dq.away_pts)
    assert ok.all(), dq.loc[~ok, "game_id"].tolist()[:20]


def test_every_game_has_a_plausible_number_of_possessions(dq):
    assert dq.n_possessions.between(150, 300).all()


def test_possessions_alternate_within_each_period(poss):
    counts = poss.groupby(["game_id", "period", "offense_is_home"]).size().unstack(fill_value=0)
    diff = (counts[True] - counts[False]).abs()
    assert (diff <= 1).mean() > 0.995


def test_inferred_boundaries_are_rare(dq):
    assert dq.inferred_boundaries.sum() / dq.n_possessions.sum() < 0.002


def test_fouls_to_give_matches_scorer_penalty_markers(dq):
    assert dq.ftg_marker_mismatch.sum() / dq.ftg_marker_checked.sum() < 0.001


def test_clock_never_runs_backwards(dq):
    assert dq.clock_backwards.sum() / dq.n_events.sum() < 0.001


def test_possession_durations_are_valid(poss):
    assert (poss.duration >= 0).all()
    assert (poss.start_clock <= 720).all() and (poss.end_clock >= 0).all()


def test_fouls_to_give_inside_two_minutes_is_zero_or_one(poss):
    late = poss[poss.start_clock <= 120]
    assert late.ftg_off_start.isin([0, 1]).all() and late.ftg_def_start.isin([0, 1]).all()
