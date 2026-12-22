"""Evaluation tests on synthetic parameters (no database needed)."""

import numpy as np
import pandas as pd
import pytest
from test_sim import synthetic_params

from clutch.eval import decisions, team
from clutch.sim.model import MARGINS, M, Params, Solver


@pytest.fixture(scope="module")
def pdict():
    return synthetic_params()


@pytest.fixture(scope="module")
def optimal(pdict):
    return Solver(Params.from_dict(pdict), "optimal", "optimal").solve()


def test_self_params_equal_to_league_change_nothing(pdict, optimal):
    p = Params.from_dict(pdict)
    s = Solver(p, "optimal", "optimal", self_params=Params.from_dict(pdict)).solve()
    assert np.allclose(s.V, optimal.V)


def test_better_own_shooting_raises_win_probability(pdict, optimal):
    better = team.apply(pdict, {"fg2": 0.3, "fg3": 0.3, "ft": 0.0, "oreb": 0.0})
    s = Solver(Params.from_dict(pdict), "optimal", "optimal", self_params=Params.from_dict(better)).solve()
    assert np.all(s.V >= optimal.V - 1e-9)
    assert s.value(60, 0, True) > optimal.value(60, 0, True) + 0.01
    # the opponent's rates are unchanged: a team that never gets the ball again gains nothing
    assert s.value(1, 0, False) == pytest.approx(optimal.value(1, 0, False), abs=1e-6)


def test_team_shift_moves_rates_on_the_log_odds_scale(pdict):
    out = team.apply(pdict, {"fg2": 0.0, "fg3": np.log(2), "ft": 0.0, "oreb": 0.0})
    p0, p1 = pdict["fg"]["3"]["normal"]["gt24"], out["fg"]["3"]["normal"]["gt24"]
    assert p1 / (1 - p1) == pytest.approx(2 * p0 / (1 - p0))
    assert out["fg"]["2"]["late"]["le5"] == pytest.approx(pdict["fg"]["2"]["late"]["le5"])
    assert out["ft_pct"] == pytest.approx(pdict["ft_pct"])


def test_team_rates_shrink_toward_league():
    rows = []
    for tid, made in ((1, 40), (2, 30)):
        for stat in ("fg2", "fg3", "ft", "oreb"):
            rows.append({"season": "2024-25", "team_id": tid, "stat": stat, "att": 100, "made": made})
    r = team.team_rates(pd.DataFrame(rows), 1, ["2024-25"]).set_index("stat")
    assert (r.league == 0.35).all() and (r.team == 0.40).all()
    assert ((r.shrunk > r.league) & (r.shrunk < r.team)).all()
    assert (r["shift"] > 0).all()


def test_foul_trailing_rule(pdict):
    p = Params.from_dict(pdict)
    s_ft = Solver(p, "coach", "foul_trailing").solve()
    s_c = Solver(p, "coach", "coach").solve()
    t = 10
    behind, ahead = MARGINS < 0, MARGINS > 0
    # trailing on defense: value is exactly the foul value
    assert np.allclose(s_ft.V[t][behind, 1], s_ft.Q_foul[t][behind, 1])
    # ahead: same behavior as the coach rule, given the same continuation values
    coach_like = s_ft.pi_foul[t] * s_ft.Q_foul[t] + (1 - s_ft.pi_foul[t]) * s_ft.Q_defend[t]
    assert np.allclose(s_ft.V[t][ahead, 1], coach_like[ahead, 1])
    assert not np.allclose(s_ft.V, s_c.V)


def test_decision_scoring(optimal):
    t, m = 30, -3     # offense down 3 with 30 s left; the defense is up 3
    d = pd.DataFrame({
        "game_id": ["g"] * 4, "season": ["2024-25"] * 4, "season_type": ["Regular Season"] * 4,
        "t": [t] * 4, "m": [m] * 4, "ftg_off": [0] * 4, "ftg_def": [0] * 4,
        "offense_team_id": [1] * 4, "defense_team_id": [2] * 4,
        "def_action": ["defend", "defend", "defend", "foul_up3"],
        "off_action": ["shoot3", "shoot2", "turnover", None],
        "first_attempt_value": [3, 2, None, None],
    })
    d["time_bin"] = pd.cut(d.t, decisions.TIME_BINS, labels=decisions.TIME_LABELS)
    sc = decisions.score(d, optimal)
    q = optimal.Q_off[t, :, M + m, 0, 0, 0]
    best = int(np.nanargmax(q))
    assert (sc.off_best == ["shoot2", "shoot3", "hold2", "hold3", "run_out"][best]).all()
    assert sc.off_regret[0] == pytest.approx(q[best] - q[1])
    assert sc.off_regret[1] == pytest.approx(q[best] - q[0])
    assert not sc.off_scored[2] and not sc.off_scored[3]          # turnover; defense fouled
    qd, qf = optimal.Q_defend[t, M - m, 1, 0, 0], optimal.Q_foul[t, M - m, 1, 0, 0]
    assert sc.def_regret[3] == pytest.approx(max(qd, qf) - qf)
    assert sc.def_regret[0] == pytest.approx(max(qd, qf) - qd)
    assert (sc[["def_regret"]].to_numpy() >= 0).all()
    lr = decisions.long_regrets(sc)
    assert len(lr) == 4 + 2
    assert set(lr[lr.side == "defense"].margin) == {3} and set(lr[lr.side == "offense"].margin) == {-3}
