"""The dashboard's lineup page computes what the trained network computes (no data or training needed)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_sim2 import five, side, synthetic_outcomes

from clutch.sim import matchup

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))
import engine  # noqa: E402

torch = pytest.importorskip("torch")
pytest.importorskip("gymnasium")


def test_matchup_copy_is_current():
    """Rerun `python -m clutch.eval.bundle` after changing sim/matchup.py."""
    assert (APP / "matchup.py").read_text() == Path(matchup.__file__).read_text()


@pytest.fixture(scope="module")
def nets(tmp_path_factory):
    from clutch.agents.dqn import QNet
    from clutch.eval.bundle import network_arrays
    torch.manual_seed(3)
    rng = np.random.default_rng(3)
    sides = side() + rng.normal(0, 0.1, (400, len(matchup.SIDE)))
    out = {}
    for dueling in (True, False):
        net = QNet(32, 2, dueling, cross=dueling)
        d = tmp_path_factory.mktemp("net")
        np.savez(d / "dqn.npz", **network_arrays(net, sides.mean(0), sides.std(0), sides[0],
                                                 matchup.fit_support(sides)))
        out[dueling] = (net, sides, engine.Network(d))
    return out


@pytest.mark.parametrize("dueling", [True, False])
def test_same_values_as_the_network(nets, dueling):
    from clutch.agents.dqn import predict
    from clutch.sim.gym_env import observe
    from clutch.sim.vec_env import States, action_mask
    net, sides, app = nets[dueling]
    rng = np.random.default_rng(0)
    z = ((sides - sides.mean(0)) / sides.std(0)).astype(np.float32)
    for _ in range(60):
        t, m, p = rng.integers(1, 121), rng.integers(-8, 9), rng.integers(0, 2)
        k = rng.integers(0, 2) if p == 0 else 0
        fs, fo, ts, to = rng.integers(0, 2), rng.integers(0, 2), rng.integers(0, 3), rng.integers(0, 3)
        i, j = rng.integers(0, 400, 2)
        s = States(*(np.array([x]) for x in (0, t, m, p, k, fs, fo, ts, to)))
        mask = action_mask(s)
        want = predict(net, observe(s, z[[i]], z[[j]]), mask)[0]
        now = engine.Situation(int(t), int(m), p == 0, bool(k), int(fs), int(fo), int(ts), int(to))
        got = app.values(now, sides[i], sides[j])
        assert (np.isnan(got) == ~mask[0]).all()
        assert np.allclose(got[mask[0]], want[mask[0]], atol=1e-5)
    many = [engine.Situation(t, m, p, False, 0, 1, 2, 1)
            for t in (1, 30, 90) for m in (-2, 0, 3) for p in (0, 1)]
    both = app.values_many(many, sides[0], sides[1])
    one = np.array([app.values(s, sides[0], sides[1]) for s in many])
    assert np.allclose(both, one, atol=1e-6, equal_nan=True)                         # in one pass, the same


def test_side_and_table():
    x = pd.DataFrame(five(p_ft=[0.9, 0.8, 0.8, 0.8, 0.5]), columns=matchup.PLAYER_COLS)
    team = pd.Series(0.0, index=matchup.TEAM_COLS)
    assert np.allclose(engine.side(x, team, 0.0, synthetic_outcomes()), side(p_ft=[0.9, 0.8, 0.8, 0.8, 0.5]))
    assert engine.star_of(x) == 0 and engine.worst_free_throws(x) == 4
    q = np.full(18, np.nan)
    q[15:] = 0.6, 0.7, 0.75
    t = engine.action_table(q, "A", "B")
    assert t.label.tolist() == ["Wait to foul B", "Foul whoever has it", "Defend"]
    # behind, the wait also goes for the ball
    assert engine.action_table(q, "A", "B", behind=True).label[0] == "Press, foul B if he gets it"
    assert t.behind_best.tolist() == pytest.approx([0, 0.05, 0.15])


def test_unusual_lineups_are_flagged(nets):
    _, sides, app = nets[True]
    assert app.unusual(sides.mean(0), sides.mean(0) + 3) == (False, True)
