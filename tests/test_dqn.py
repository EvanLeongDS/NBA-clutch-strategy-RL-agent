"""The pieces of the DQN that can be checked without training it."""

import numpy as np
import pytest
from test_sim2 import side, synthetic_params2

from clutch.sim.matchup import SIDE, fit_support, support_distance
from clutch.sim.model2 import DEF2, NM, OFF2, Params2, Solver2

torch = pytest.importorskip("torch")
pytest.importorskip("gymnasium")
from clutch.agents import dqn  # noqa: E402
from clutch.sim.gym_env import observe  # noqa: E402
from clutch.sim.vec_env import VecGame, action_mask  # noqa: E402


@pytest.fixture(scope="module")
def prm():
    return Params2.from_dict(synthetic_params2())


@pytest.fixture(scope="module")
def states(prm):
    return VecGame(prm, side(), side(), seed=0).random_states(3000)


def test_replay_samples_by_priority(states):
    rng = np.random.default_rng(0)
    r = dqn.Replay(4096, alpha=1.0, rng=rng)
    n = len(states)
    r.add(states, np.zeros(n, int), np.arange(n, dtype=np.float32), np.zeros(n, bool), states)
    err = np.where(np.arange(n) < 100, 0.99, 0.0)          # the first 100 are 100 times as surprising
    r.update(np.arange(n), err)
    assert r.tree[1] == pytest.approx((err + 0.01).sum())
    i, s, _, rew, _, _, w = r.sample(20_000, beta=1.0)
    assert (i < n).all() and (rew == i).all() and (s.t == states.t[i]).all()
    assert (i < 100).mean() == pytest.approx(100 / (100 + 0.01 * (n - 100)), abs=0.02)
    # with beta = 1 the weights undo the priorities
    assert (w * (i < 100)).sum() / w.sum() == pytest.approx(100 / n, rel=0.15)


@pytest.mark.parametrize("dueling", [True, False])
def test_network_never_picks_an_illegal_action(states, dueling):
    torch.manual_seed(0)
    net, mask = dqn.QNet(32, 2, dueling), action_mask(states)
    sides = np.random.default_rng(0).normal(size=(2, 1, len(SIDE))).astype(np.float32)
    x = observe(states, *sides)
    q = dqn.predict(net, x, mask)
    assert mask[np.arange(len(q)), q.argmax(1)].all()
    assert (q[mask] > 0).all() and (q[mask] < 1).all() and (q[~mask] == 0).all()


def test_crossed_inputs_match_the_plain_formula(states):
    torch.manual_seed(0)
    net = dqn.QNet(32, 2)
    x = torch.from_numpy(observe(states, *(np.zeros((1, len(SIDE)), np.float32),) * 2))
    margin, clock = x[:, dqn.N_CLOCK: dqn.N_CLOCK + NM], x[:, : dqn.N_CLOCK]
    theirs = torch.from_numpy(np.asarray(states.p, np.float32))[:, None]
    where = torch.cat([margin * (1 - theirs), margin * theirs], 1)
    full = torch.cat([x, (where[:, :, None] * clock[:, None]).flatten(1)], 1)
    assert torch.allclose(net._first(x), net.body[0](full), atol=1e-5)


def test_policy_rules_can_be_evaluated(prm):
    torch.manual_seed(0)
    net = dqn.QNet(16, 1)
    a, b = side(), side(p_ft=0.6)
    off, dfn = dqn.policy_rules(net, np.zeros(len(SIDE)), np.ones(len(SIDE)), a, b, t_max=15)
    assert off.max() < len(OFF2) and dfn.max() < len(DEF2)
    assert (dfn[:, :, :, 1] != DEF2.index("foul_worst")).all()        # not with a foul to give
    fixed, best = Solver2(prm, a, b, off, dfn).solve(15), Solver2(prm, a, b).solve(15)
    assert not np.isnan(fixed.V[:16]).any()
    assert (fixed.V[1:16] <= best.V[1:16] + 1e-5).all()


def test_grading(prm):
    a, b = side(), side()
    s = Solver2(prm, a, b).solve(30)
    rng = np.random.default_rng(0)
    n = 500
    st = np.stack([rng.integers(1, 31, n), rng.integers(-6, 7, n), rng.integers(0, 2, n), np.zeros(n, int),
                   np.zeros(n, int), np.zeros(n, int), np.ones(n, int), np.ones(n, int)], 1)
    q = np.full((n, dqn.N_ACTIONS), np.nan, np.float32)
    for i, (t, m, p, k, fs, fo, ts, to) in enumerate(st):
        ix = (k, m + dqn.M, fs, fo, ts, to)
        if p == 0:
            q[i, : len(OFF2)] = s.Q_off[(t, slice(None), *ix)]
        else:
            q[i, len(OFF2):] = s.Q_def[(t, slice(None), *ix)]
    key = dqn.AnswerKey(np.zeros(len(SIDE)), np.ones(len(SIDE)),
                        {"a": a[None], "b": b[None], "states": st[None], "q": q[None]})
    good = key.grade(np.nan_to_num(q, nan=-np.inf))["average"]
    assert good["same_action"] == 1 and good["regret_pp"] == 0 and good["error_pp"] == pytest.approx(0)
    bad = key.grade(-np.nan_to_num(q, nan=np.inf))["average"]
    assert bad["same_action"] < 0.1 and bad["regret_pp"] > 1


def test_support_flags_lineups_far_from_training():
    rng = np.random.default_rng(0)
    x = side() + rng.normal(0, 0.1, (2000, len(SIDE)))
    s = fit_support(x)
    assert (support_distance(x, s) > s["limit"]).mean() == pytest.approx(0.01, abs=0.005)
    assert (support_distance(x + 0.5, s) > s["limit"]).all()
