"""Dashboard data layer (app/core.py) against a solved synthetic model; no Streamlit needed."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_sim import synthetic_params

from clutch.sim.model import Params, Solver

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import core  # noqa: E402


@pytest.fixture(scope="module")
def solved():
    p = Params.from_dict(synthetic_params())
    opt, coach = Solver(p, "optimal", "optimal").solve(), Solver(p, "coach", "coach").solve()
    tab = {
        "q_off": opt.Q_off[1:, :, :, 0], "q_def": np.stack([opt.Q_defend[1:, :, 1], opt.Q_foul[1:, :, 1]], 1),
        "v_opt": opt.V[1:], "v_coach": coach.V[1:],
        "coach_off": p.policy_off[1:], "coach_def": p.policy_def[1:],
    }
    return opt, coach, tab


@pytest.mark.parametrize("state", [(30, -2, True, 0, 0), (8, 3, False, 0, 0), (50, 0, True, 0, 1),
                                   (12, 0, False, 1, 0)])
def test_matches_the_solver(solved, state):
    opt, coach, tab = solved
    t, m, ball, fs, fo = state
    s = core.State(t, m, ball, fs, fo)
    values = core.action_values(tab, s)
    best, q = opt.best_action(t, m, ball, fs, fo)
    assert core.recommendation(values)["action"] == best
    for r in values.itertuples():
        assert r.win == pytest.approx(q[r.action], abs=1e-4)   # best_action rounds to 4 places
    v_opt, v_coach = core.win_now(tab, s)
    assert v_opt == pytest.approx(opt.value(t, m, ball, fs, fo))
    assert v_coach == pytest.approx(coach.value(t, m, ball, fs, fo))
    assert v_opt >= v_coach - 1e-9
    assert core.coach_mix(tab, s).sum() == pytest.approx(1.0)


def test_no_bootstrap_bands_is_fine(solved):
    values = core.action_values(solved[2], core.State(40, -1, True))
    assert values.lo.isna().all() and values.p_best.isna().all()


def test_out_of_range_state_is_rejected(solved):
    with pytest.raises(ValueError):
        core.action_values(solved[2], core.State(0, 0, True))


def test_similar_decisions():
    dec = pd.DataFrame({
        "season": ["2024-25"] * 6, "t": [10, 11, 9, 30, 10, 10], "m": [-2, -2, -2, -2, 2, -2],
        "ftg_off": [0] * 6, "ftg_def": [0, 0, 0, 0, 0, 1],
        "offense_team_id": [1, 2, 1, 1, 1, 1], "defense_team_id": [9] * 6,
        "def_action": ["defend"] * 4 + ["foul_trailing", "defend"],
        "off_action": ["shoot2", "hold", "shoot3", "shoot2", None, "shoot2"],
        "first_attempt_value": [2, 3, 3, 2, None, 2],
    })
    shares, n = core.similar_decisions(dec, core.State(10, -2, True), window=2)
    assert n == 3 and shares["shoot2"] == pytest.approx(1 / 3) and shares["hold3"] == pytest.approx(1 / 3)
    shares, n = core.similar_decisions(dec, core.State(10, -2, True), window=2, team_id=1)
    assert n == 2
    # their ball, we are down 2: the offense is up 2 and we (the defense) fouled once
    shares, n = core.similar_decisions(dec, core.State(10, -2, False), window=2)
    assert n == 1 and shares["foul"] == 1.0
