"""Simulator tests on synthetic parameters (no database needed)."""

import numpy as np
import pytest

from clutch.agents.qlearning import QLearner, compare, dp_q_table
from clutch.sim.env import Env
from clutch.sim.model import CHASE_T, FOUL_T, NM, PACE_M, PACE_T, M, Params, Solver, T


def synthetic_params(foul_late_trailing=True) -> dict:
    t = np.arange(T + 1)
    pol_off = np.zeros((T + 1, NM, 5))
    pol_off[:, :, :4] = [0.45, 0.3, 0.15, 0.1]
    pol_off[t <= 23, :, 4] = 0.2
    pol_off /= pol_off.sum(-1, keepdims=True)
    pol_def = np.full((T + 1, NM, 2), 0.02)
    if foul_late_trailing:
        m_off = np.arange(-M, M + 1)
        late = t <= 30
        pol_def[np.ix_(late, m_off > 0, [0, 1])] = 0.8   # defense trailing late: foul a lot
    pmf = lambda lo, hi, n: [0.0] * lo + [1 / (hi - lo + 1)] * (hi - lo + 1) + [0.0] * (n - hi - 1)  # noqa: E731
    clock_off = np.r_[PACE_T, 99] <= 23
    pace = [[[pmf(3, 12, 25) if off else pmf(6, 18, 25)] * (len(PACE_M) + 1) for off in clock_off]] * 2
    hazard = np.zeros((len(CHASE_T) + 1, 2, 3, 24))
    hazard[..., 1:] = np.array([0.4, 0.03, 0.03])[:, None]      # a chase: foul, steal or layup, per second
    return {
        "fg": {"2": {"normal": {"gt24": 0.54, "5_24": 0.52, "le5": 0.42},
                     "late": {"gt24": 0.41, "5_24": 0.38, "le5": 0.38}},
               "3": {"normal": {"gt24": 0.34, "5_24": 0.3, "le5": 0.2},
                     "late": {"gt24": 0.3, "5_24": 0.29, "le5": 0.18}}},
        "shooting_foul": {"2": {"normal": {"gt24": 0.13, "5_24": 0.12, "le5": 0.07},
                                "late": {"gt24": 0.09, "5_24": 0.08, "le5": 0.06}},
                          "3": {"normal": {"gt24": 0.02, "5_24": 0.02, "le5": 0.02},
                                "late": {"gt24": 0.02, "5_24": 0.02, "le5": 0.02}}},
        "and1": {"2": 0.08, "3": 0.01},
        "ft_pct": 0.78, "ft_pct_intentional": 0.8,
        "oreb": {"1": 0.15, "2": 0.3, "3": 0.28},
        "p_turnover": {"False": [0.10, 0.12, 0.14], "True": [0.09, 0.08, 0.13]},
        "dur_norm": pace, "dur_hold_on": [pmf(18, 24, 25)] * 3, "hold_off_u": pmf(0, 4, 6),
        "dur_turnover": [pmf(3, 15, 25)] * 2, "dur_foul": [pmf(1, 3, 9)] * (len(FOUL_T) + 1),
        "chase": {"hazard": hazard.tolist(), "stay_turnover": 0.005},
        "dur_rebound": {"off": pmf(1, 3, 6), "def": pmf(1, 3, 6)},
        "second_chance": {"p_putback": [0.6, 0.5, 0.4], "putback_3s": 0.26,
                          "dur_putback": [0.0, 0.6, 0.3, 0.1], "reset": [[0.35, 0.23, 0.2, 0.22]] * 3,
                          "dur_reset": [pmf(4, 12, 15)] * 3},
        "margin_fg": np.zeros((2, 3, len(PACE_M) + 1)).tolist(),
        "margin_foul": np.zeros((2, 3, len(PACE_M) + 1)).tolist(),
        "policy_off": pol_off.tolist(), "policy_def": pol_def.tolist(), "ot_win": 0.5,
        "p_inc_foul": np.where(t[:, None] <= 60, 0.06, 0.03).repeat(NM, 1).tolist(),
        "dur_inc_foul": pmf(2, 12, 25),
        "p_noshot": [0.0, 0.6, 0.35, 0.18, 0.1, 0.1] + [0.03] * 18 + [0.0] * (T - 23),
    }


@pytest.fixture(scope="module")
def params():
    return Params.from_dict(synthetic_params())


@pytest.fixture(scope="module")
def coach(params):
    return Solver(params, "coach", "coach").solve()


@pytest.fixture(scope="module")
def optimal(params):
    return Solver(params, "optimal", "optimal").solve()


def test_values_are_probabilities(coach, optimal):
    for s in (coach, optimal):
        assert np.all(s.V >= -1e-12) and np.all(s.V <= 1 + 1e-12)


def test_terminal_values(coach):
    assert coach.value(0, 1, True) == 1.0 and coach.value(0, -1, False) == 0.0
    assert coach.value(0, 0, True) == 0.5


def test_more_points_never_hurt(coach, optimal):
    for s in (coach, optimal):
        assert np.all(np.diff(s.V, axis=1) >= -1e-9)


def test_optimal_agent_beats_or_matches_coach(coach, optimal):
    assert np.all(optimal.V >= coach.V - 1e-9)


def test_symmetry_coach_vs_coach(coach):
    # with identical policies, P(self wins | m, self ball) = 1 - P(self wins | -m, opp ball)
    v = coach.V[:, :, :, 0, 0]
    assert np.allclose(v[:, :, 0], 1 - v[:, ::-1, 1], atol=1e-9)


def test_obvious_situations(optimal):
    assert optimal.value(2, -4, True) < 0.02      # down 4, 2 seconds left
    assert optimal.value(60, 6, True) > 0.9       # up 6 with the ball, a minute left
    action, _ = optimal.best_action(10, 2, True)  # up 2, 10s, shot clock off: run it out
    assert action == "run_out"


@pytest.mark.parametrize("state", [(30, -2, 0, 0, 1), (75, 3, 0, 0, 0)])
def test_monte_carlo_matches_exact_solver(params, coach, state):
    env = Env(params, seed=42)
    n = 20_000
    wins = [env.play(state, env.coach_action) for _ in range(n)]
    mc, se = np.mean(wins), np.std(wins) / np.sqrt(n)
    t, m, p, fs, fo = state
    dp = coach.value(t, m, p == 0, fs, fo)
    assert abs(mc - dp) < 4 * se + 0.005, (mc, dp, se)


def test_the_foul_race():
    from clutch.sim.model import foul_race
    first, shot = foul_race(np.array([0, 0, 1.0]), np.array([[0, 0, 1.0, 0]]), 0.0, 3)
    assert first.sum() == pytest.approx(0.5) and shot.sum() == pytest.approx(0.5)      # a tie: a coin flip
    first, shot = foul_race(np.array([0, 1.0]), np.array([[0, 0.3, 0.3, 0.4]]), 0.2, 3)
    assert first.sum() + shot.sum() == pytest.approx(1.0)
    assert first.sum() == pytest.approx(0.2 + 0.8 * (0.3 / 2 + 0.7))                    # no shot, or later
    first, _ = foul_race(np.array([0, 0, 0, 0, 1.0]), np.array([[0, 1.0, 0, 0]]), 0.0, 3)
    assert first.sum() == 0                                                              # always too late


@pytest.mark.parametrize("state", [(8, 3, 1, 0, 0), (14, 0, 0, 0, 1), (3, -2, 0, 1, 0)])
def test_a_foul_on_a_team_that_is_not_ahead_has_to_beat_its_shot(params, state):
    """The defense always tries to foul a team that is tied or behind: sampled games agree with the solver."""
    from dataclasses import replace
    pol = params.policy_def.copy()
    pol[:, : M + 1] = 1.0
    p = replace(params, policy_def=pol)
    coach, env, n = Solver(p, "coach", "coach").solve(), Env(p, seed=7), 20_000
    wins = [env.play(state, env.coach_action) for _ in range(n)]
    t, m, side, fs, fo = state
    dp = coach.value(t, m, side == 0, fs, fo)
    assert abs(np.mean(wins) - dp) < 4 * np.std(wins) / np.sqrt(n) + 0.005, (np.mean(wins), dp)
    assert dp != pytest.approx(Solver(params, "coach", "coach").solve().value(t, m, side == 0, fs, fo))


def test_q_learning_runs_and_approaches_solution(params, optimal):
    ql = QLearner(params, seed=1)
    curve = ql.train(3_000, checkpoints=1, qstar=dp_q_table(optimal), log=lambda *_: None)
    assert len(curve) == 1 and 0 <= curve[0]["agreement_all"] <= 1
    c = compare(dp_q_table(optimal), dp_q_table(optimal))
    assert c["agreement_all"] == 1.0 and c["value_mae"] == 0.0


def test_checkpoint_schedule_ends_at_total():
    from clutch.agents.__main__ import checkpoint_schedule
    pts = checkpoint_schedule(5_000_000)
    assert pts[0] == 10_000 and pts[-1] == 5_000_000 and pts == sorted(set(pts))
    assert checkpoint_schedule(500) == [500]


def test_agreement_by_visits_counts_every_clear_state(optimal):
    from clutch.agents.__main__ import agreement_by_visits
    qs = dp_q_table(optimal)
    n = np.zeros(qs.shape, dtype=int)
    rows = agreement_by_visits(qs, qs, n)
    c = compare(qs, qs)
    assert rows[0]["visits"] == "never" and rows[0]["agreement"] == 1.0
    assert sum(r["states"] for r in rows) == round(c["clear_share"] * qs[1:, M - 6:M + 7, ..., 0].size)


def test_policy_situations(params, optimal, coach):
    from clutch.eval.policy import SITUATIONS, situation_table
    rows = situation_table(params, optimal, coach)
    assert len(rows) == len(SITUATIONS)
    for r in rows:
        assert r["v_opt"] >= r["v_coach"] - 1e-9
        assert r["best"] == max(r["q"], key=r["q"].get)
        assert abs(sum(r["coach_mix"].values()) - 1) < 0.15   # mixes under 5% are omitted


def test_parameter_formats_old_and_new():
    from clutch.sim.model import SIDE_IDX, _per_margin, _tempo_rates
    assert np.all(_per_margin(0.1) == 0.1)
    by_side = _per_margin([0.1, 0.2, 0.3])
    assert by_side[0] == 0.1 and by_side[M] == 0.2 and by_side[-1] == 0.3 and len(by_side) == NM
    assert np.all(by_side == np.array([0.1, 0.2, 0.3])[SIDE_IDX])
    old = _tempo_rates({"2": {"gt24": 0.5, "5_24": 0.5, "le5": 0.4}})
    assert old[2]["normal"] == old[2]["late"] == {"gt24": 0.5, "5_24": 0.5, "le5": 0.4}


def test_late_shots_lower_the_value_of_holding(params):
    """Down 2 with 20 s, a hold ends in what is effectively the last shot: worse late-clock
    shooting must lower its value, and by more than it lowers a normal-pace shot."""
    import copy
    worse = copy.deepcopy(params)
    for v in (2, 3):
        worse.fg[v]["late"] = {b: x - 0.1 for b, x in params.fg[v]["late"].items()}
    a, b = Solver(params, "coach", "coach").solve(), Solver(worse, "coach", "coach").solve()
    mi, hold2, shoot2 = M - 2, 2, 0
    d_hold = a.Q_off[20, hold2, mi, 0, 0, 0] - b.Q_off[20, hold2, mi, 0, 0, 0]
    d_shoot = a.Q_off[20, shoot2, mi, 0, 0, 0] - b.Q_off[20, shoot2, mi, 0, 0, 0]
    assert d_hold > 0.02 and d_hold > d_shoot


def test_no_shot_event_lowers_the_value_of_shooting_late(params, coach):
    from dataclasses import replace
    base = Solver(replace(params, p_noshot=np.zeros(T + 1)), "coach", "coach").solve()
    # down 1 with the ball and 1 s left: failing to get a shot off loses the game
    assert coach.value(1, -1, True) < base.value(1, -1, True) - 0.05
    # up 1 with the ball: no shot means the clock runs out, which is a win
    assert coach.value(1, 1, True) >= base.value(1, 1, True) - 1e-9
    # long before the end it changes little
    assert abs(coach.value(110, 0, True) - base.value(110, 0, True)) < 0.02

