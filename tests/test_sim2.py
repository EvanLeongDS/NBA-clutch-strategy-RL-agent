"""Simulator v2, its Monte Carlo twin and the Gymnasium environment, on synthetic parameters (no data
needed). The key test: every action's exact value equals its average result over sampled games."""

import copy
import json

import numpy as np
import pytest
from test_sim import synthetic_params

from clutch.sim.matchup import IX, PLAYER_COLS, SIDE, TEAM_COLS, side_from
from clutch.sim.model2 import ACTIONS2, DEF2, DMAX, NM, OFF2, SHAPE, M, Params2, Solver2

ZONES = ("rim", "mid", "corner3", "above3")


def synthetic_outcomes() -> dict:
    glm = {"make": {"own2": 1.0, "own3": 0.8, "def2": 0.4, "def3": 0.2},
           "foul": {"own2": 0.6, "own3": 0.4}, "oreb": {"off": 0.7, "def": -0.7},
           "turnover": {"off": 0.9, "def": 0.8}, "ft": {"intercept": 1.2, "own": 1.0, "take": 0.0}}
    c = {"zone2": -0.3, "volume": 0.8, "use": 0.2, "star": 0.2, "star_late": 0.1,
         "zone2_star": 0.2, "zone2_late": 0.8}
    lg = {"rim": 0.62, "mid": 0.41, "corner3": 0.38, "above3": 0.35, "ft": 0.78, "sf": 0.08}
    return {"glm": glm, "choice": {"2": c, "3": c}, "fouled": {"use": 0.7, "ft": 0.6, "star": 0.1},
            "shrink": {k: {"league": v} for k, v in lg.items()}}


def five(**changes) -> np.ndarray:
    """An ordinary lineup: one high-usage star, four others. changes: {column: five values}."""
    base = {"p_rim": 0.62, "p_mid": 0.41, "p_corner3": 0.38, "p_above3": 0.35, "p_ft": 0.78, "p_sf": 0.08,
            "v_rim": 3.0, "v_mid": 3.0, "v_corner3": 1.0, "v_above3": 3.0, "use": 12.0}
    x = np.array([[base[c] for c in PLAYER_COLS]] * 5)
    x[0, PLAYER_COLS.index("use")] = 25.0
    for c, v in changes.items():
        x[:, PLAYER_COLS.index(c)] = v
    return x


def side(**changes) -> np.ndarray:
    team, home = np.zeros((1, len(TEAM_COLS))), np.zeros(1)
    return side_from(five(**changes)[None], team, home, synthetic_outcomes())[0]


def synthetic_params2() -> dict:
    v1 = json.loads(json.dumps(synthetic_params(), default=lambda x: np.asarray(x).tolist()))
    n = DMAX + 1
    ramp = lambda top: (np.minimum(np.arange(n), 10) / 10 * top).tolist()                # noqa: E731
    pmf = lambda lo, hi: (lambda a: (a / a.sum()).tolist())(                              # noqa: E731
        ((np.arange(n) >= lo) & (np.arange(n) <= hi)).astype(float))
    hunt = {f"{k}|{s}|{e}": ramp(v) for k in ("live", "ato") for s in ("short", "long")
            for e, v in (("2", 0.14), ("3", 0.15), ("to", 0.015))}
    look = {f"{g}|{k}|{e}": ramp(v * x) for g, x in (("hurry", 1.0), ("close", 0.5)) for k in ("live", "ato")
            for e, v in (("2", 0.07), ("3", 0.05), ("to", 0.01))}
    ns = np.zeros(121)
    ns[1:6] = [0.6, 0.3, 0.1, 0.05, 0.02]
    timing = {
        "hunt": hunt, "look": look, "p_putback": [0.5, 0.35, 0.3], "dur_putback": [0.0, 0.6, 0.3, 0.1],
        "putback_zone": [0.7, 0.1, 0.05, 0.15], "noshot": {"live": ns.tolist(), "ato": (ns / 2).tolist()},
        "dur": np.repeat(v1["dur_norm"], 2, axis=0).tolist(),              # [2 or 3 x live / ato, ...]
        "p_timeout": np.stack([np.tile([0.0, 0.2, 0.3], (3, 1))] * 121).tolist()}
    z = np.zeros((4, 6)) + np.array([0.5, -0.4, -0.5, -0.7])[:, None] - np.array([0, 0, 0.4, 0.3, -0.2, 0.1])
    out = {"make": z.tolist(), "foul": [[-1.9] * 6, [-3.8] * 6], "foul_zone": [0.3, -0.7, 0, 0],
           "and1": [0.09, 0.05, 0.01, 0.01], "oreb": [-0.5, -0.7, -0.8, -0.8], "make_ato": [-0.05, -0.1],
           "make_need3": -0.25, "make_home": 0.02, "foul_ato": 0.1, "foul_need3": 0.5,
           "margin_make": np.zeros((2, 3, 6)).tolist(), "margin_foul": np.zeros((2, 3, 6)).tolist(),
           "margin_rim": np.zeros((2, 6)).tolist(),
           "rush": [[-1.2, -0.85, -0.2, -0.25], [-0.3, -0.4, -0.2, -0.4]]}
    keys = ("policy_off", "policy_def", "p_turnover", "dur_hold_on", "hold_off_u", "dur_turnover", "dur_foul",
            "chase", "dur_rebound", "second_chance")
    base = {k: v1[k] for k in keys}
    base["ot_win"] = 0.5
    base["p_inc_foul"] = v1.get("p_inc_foul", np.full((121, NM), 0.03).tolist())
    base["dur_inc_foul"] = v1.get("dur_inc_foul", pmf(1, 6))
    return {"timing": timing, "outcomes": out, "v1": base, "oreb_ft": 0.15, "average_side": side().tolist(),
            "chase_make": 0.86, "chase_foul": 0.14,
            "side_names": SIDE}


@pytest.fixture(scope="module")
def prm():
    return Params2.from_dict(synthetic_params2())


@pytest.fixture(scope="module")
def solved(prm):
    a, b = side(p_ft=[0.85, 0.8, 0.78, 0.75, 0.55]), side(p_above3=[0.40, 0.38, 0.33, 0.30, 0.25])
    return Solver2(prm, a, b).solve(40), a, b


def test_probability_is_conserved(prm):
    """If every ending is worth 1, every state is worth exactly 1: nothing leaks."""
    p = copy.copy(prm)
    p.ot_win = 1.0
    s = Solver2(p, p.average_side, p.average_side)
    s.end = np.ones(SHAPE, np.float32)
    s.V[0] = s.W[0] = 1.0
    s.solve(30)
    assert np.allclose(s.V[:31], 1.0, atol=1e-4)
    for q in (s.Q_off[1:31], s.Q_def[1:31]):
        assert np.allclose(q[~np.isnan(q)], 1.0, atol=1e-4)


def test_equal_teams_are_symmetric(prm):
    """Two identical teams playing alike: my chance with the ball and yours without add to 1."""
    c = Solver2(prm, prm.average_side, prm.average_side, "coach", "coach").solve(40)
    mine, yours = c.V[1:41, 0, 0], c.V[1:41, 1, 0, ::-1].transpose(0, 1, 3, 2, 5, 4)
    assert np.allclose(mine + yours, 1.0, atol=1e-4)


def test_values_are_probabilities_and_rise_with_margin(solved):
    v = solved[0].V[:41]
    assert v.min() >= -1e-6 and v.max() <= 1 + 1e-6
    assert (np.diff(v, axis=3) >= -1e-4).all()


def test_optimal_beats_every_fixed_policy(prm, solved):
    s, a, b = solved
    coach = Solver2(prm, a, b, "coach", "coach").solve(40)
    assert (s.V[1:41] >= coach.V[1:41] - 1e-5).all()
    # replaying the optimal actions as a fixed policy gives back the optimal values
    off = np.nan_to_num(s.Q_off, nan=-1.0).argmax(1)
    dfn = np.nan_to_num(s.Q_def, nan=-1.0).argmax(1)
    again = Solver2(prm, a, b, off, dfn).solve(40)
    assert np.allclose(again.V[:41], s.V[:41], atol=1e-5)


@pytest.mark.parametrize("state", [
    (20, -2, 0, 0, 0, 1, 1, 0), (7, -3, 0, 0, 1, 0, 2, 1), (30, 0, 0, 1, 0, 2, 0, 0),
    (9, 3, 1, 0, 1, 1, 1, 0), (25, -1, 1, 1, 0, 0, 2, 0), (3, -1, 0, 0, 0, 1, 0, 0),
    (5, 2, 1, 0, 0, 1, 1, 0), (3, 3, 1, 0, 0, 0, 1, 1), (12, 3, 1, 0, 0, 1, 0, 0)])
def test_monte_carlo_matches_exact_values(prm, solved, state):
    from clutch.sim.vec_env import States, VecGame
    s, a, b = solved
    t, m, p, fs, fo, ts, to, k = state
    game = VecGame(prm, a, b, seed=1)
    qo, qd = np.nan_to_num(s.Q_off, nan=-1).argmax(1), np.nan_to_num(s.Q_def, nan=-1).argmax(1)
    n = 20_000
    for name, q in s.actions(t, m, p == 0, fs, fo, ts, to, k).items():
        full = lambda v: np.full(n, v)                                                    # noqa: E731
        x = States(full(0), full(t), full(m), full(p), full(k), full(fs), full(fo), full(ts), full(to))
        act, total, alive = full(ACTIONS2.index(name)), np.zeros(n), np.arange(n)
        while len(alive):
            x, done, r = game.step(x, act)
            total[alive] += r
            x, alive = x.take(~done), alive[~done]
            i = (x.t, x.k, x.m + M, x.fs, x.fo, x.ts, x.to)
            act = np.where(x.p == 0, qo[i], len(OFF2) + qd[i])
        assert total.mean() == pytest.approx(q, abs=4.5 * max(total.std(), 0.02) / np.sqrt(n)), name


def test_fewer_choices_never_help(prm, solved):
    s, a, b = solved
    basic = ("shoot2", "shoot3", "hold2", "hold3", "run_out", "defend", "foul")
    few = Solver2(prm, a, b, allowed=basic).solve(40)
    assert (few.V[1:41] <= s.V[1:41] + 1e-5).all()
    assert set(few.actions(20, -2, True)) == {"shoot2", "shoot3", "hold2", "hold3", "run_out"}
    # leaving timeouts to the coaches' habits changes nothing once there are none left, and something before
    rules = [np.zeros((121, 2, *SHAPE), int) for _ in range(2)]
    own, theirs = (Solver2(prm, a, b, *rules, coach_timeouts=x).solve(20) for x in (False, True))
    assert np.allclose(own.V[1:21, :, :, :, :, :, 0], theirs.V[1:21, :, :, :, :, :, 0], atol=1e-6)
    assert not np.allclose(own.V[1:21], theirs.V[1:21], atol=1e-4)


def test_zone_scenario_moves_looks_to_threes(prm):
    from clutch.sim.model2 import Scheme
    a, b = side(), side()
    schemes = (None, Scheme.zone(0), Scheme.zone(0.3))
    base, same, zone = (Solver2(prm, a, b, scheme=x).solve(20) for x in schemes)
    assert np.array_equal(base.V, same.V)
    q, z = base.actions(18, -2, True), zone.actions(18, -2, True)
    assert z["shoot3"] - z["shoot2"] > q["shoot3"] - q["shoot2"]
    from clutch.sim.model2 import J2, J3
    share = zone.off[0].share[0]                                            # [margin cell, type]
    assert np.allclose(share[:, J2].sum(-1), 1.0) and np.allclose(share[:, J3].sum(-1), 1.0)


def test_a_bad_free_throw_shooter_gets_fouled(prm):
    """Up 3 with 8 seconds left: the worse their worst shooter, the more fouling him gains."""
    gain = []
    for ft in (0.75, 0.35):
        s = Solver2(prm, side(), side(p_ft=[0.85, 0.85, 0.85, 0.85, ft], use=[25, 12, 12, 12, 20])).solve(10)
        q = s.actions(8, 3, False)
        gain.append(q["foul_worst"] - q["foul"])
    assert gain[1] > gain[0]


def test_better_shooters_make_threes_more_attractive(prm):
    edge = []
    for p3 in (0.30, 0.45):
        q = Solver2(prm, side(p_above3=p3, p_corner3=p3), side()).solve(20).actions(18, -2, True)
        edge.append(q["shoot3"] - q["shoot2"])
    assert edge[1] > edge[0]


def test_side_vector():
    x = side(p_ft=[0.9, 0.8, 0.8, 0.8, 0.5])
    shares = [x[IX[f"share_{z}_{w}"]] for z in ZONES for w in ("star", "other")]
    assert sum(shares[:4]) == pytest.approx(1) and sum(shares[4:]) == pytest.approx(1)
    assert x[IX["ft_star"]] > x[IX["ft_fouled"]] > x[IX["ft_worst"]]
    assert abs(x[IX["own_rim_star"]]) < 1e-9        # a league-average shooter shifts nothing


def test_gym_environment(prm):
    gym = pytest.importorskip("gymnasium")
    from gymnasium.utils.env_checker import check_env

    from clutch.sim.gym_env import ClutchEnv
    env = ClutchEnv(prm, np.stack([side(), side(p_ft=0.6)]), np.stack([side(), side()]))
    check_env(env, skip_render_check=True)
    env = gym.wrappers.TimeLimit(env, 200)
    rng = np.random.default_rng(0)
    for seed in range(30):
        obs, info = env.reset(seed=seed)
        done = False
        while not done:
            legal = np.flatnonzero(info["action_mask"])
            assert set(legal) <= (set(range(len(OFF2))) if env.unwrapped.s.p[0] == 0
                                  else set(range(len(OFF2), len(OFF2) + len(DEF2))))
            obs, r, done, cut, info = env.step(rng.choice(legal))
            assert np.isfinite(obs).all() and not cut
        assert r in (0.0, 0.5, 1.0)
