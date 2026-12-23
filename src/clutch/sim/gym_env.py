"""ClutchEnv-v1: simulator v2 as a Gymnasium environment with action masking.

    import gymnasium as gym, clutch.sim.gym_env
    env = gym.make("clutch/ClutchEnv-v1")
    obs, info = env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(action)   # info["action_mask"]: legal actions

One episode is one end of game between two real lineups. Reward is 1 for a win, 0 for a loss and 0.5 for
overtime, at the end only. An illegal action falls back to the safe default (first_look with the ball,
defend without it), so agents that cannot mask still run.
"""

from __future__ import annotations

import json

import gymnasium as gym
import numpy as np

from clutch import config
from clutch.sim.matchup import SIDE
from clutch.sim.model2 import NM, M, Params2
from clutch.sim.vec_env import DEFEND, N_ACTIONS, States, VecGame, action_mask

T_BUMPS = np.linspace(np.log(1.0), np.log(121.0), 12)
N_STATE = 3 + len(T_BUMPS) + 2 + NM + 1 + 4 + 6
N_OBS = N_STATE + 2 * len(SIDE)


def side_scale(sides: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and spread of each side entry over real lineups, to standardize the network's inputs."""
    return sides.mean(0), np.maximum(sides.std(0), 1e-3)


def observe(s: States, self_z: np.ndarray, opp_z: np.ndarray) -> np.ndarray:
    """[n, N_OBS] network inputs; self_z / opp_z are standardized side vectors per matchup."""
    n = len(s)
    t = s.t.astype(np.float32)
    lt = np.log(t + 1.0)
    m = np.zeros((n, NM), np.float32)
    m[np.arange(n), s.m + M] = 1.0
    count = lambda x: np.stack([x == i for i in range(3)], 1)            # noqa: E731
    return np.concatenate([
        np.stack([t / 120, np.minimum(t, 24) / 24, t < 24], 1),
        np.exp(-(((lt[:, None] - T_BUMPS) / 0.35) ** 2)),
        np.stack([t < 14, t <= 5], 1), m, (s.m / 8.0)[:, None], np.stack([s.p, s.k, s.fs, s.fo], 1),
        count(s.ts), count(s.to), self_z[s.mu], opp_z[s.mu]], 1).astype(np.float32)


def load_matchups(full: bool = True, seasons: list[str] | None = None
                  ) -> tuple[Params2, np.ndarray, np.ndarray]:
    """Parameters and the real lineup pairs (one per close late possession, both perspectives)."""
    tag = "_full" if full else ""
    p = Params2.from_dict(json.loads((config.PROCESSED_DIR / f"sim2_params{tag}.json").read_text()))
    z = np.load(config.PROCESSED_DIR / f"sides{tag}.npz")
    k = np.isin(z["season"], seasons) if seasons else np.ones(len(z["season"]), bool)
    o, d = z["offense"][k], z["defense"][k]
    return p, np.concatenate([o, d]), np.concatenate([d, o])


class ClutchEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, params: Params2 | None = None, self_sides=None, opp_sides=None, start: str = "real"):
        if params is None:
            params, self_sides, opp_sides = load_matchups()
        self.game = VecGame(params, self_sides, opp_sides)
        mean, std = side_scale(np.concatenate([np.atleast_2d(self_sides), np.atleast_2d(opp_sides)]))
        self.self_z = ((np.atleast_2d(self_sides) - mean) / std).astype(np.float32)
        self.opp_z = ((np.atleast_2d(opp_sides) - mean) / std).astype(np.float32)
        self.start = start
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (N_OBS,), np.float32)
        self.action_space = gym.spaces.Discrete(N_ACTIONS)
        self.s: States | None = None

    def action_masks(self) -> np.ndarray:
        return action_mask(self.s)[0]

    def _out(self):
        return observe(self.s, self.self_z, self.opp_z)[0], {"action_mask": self.action_masks()}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.game.rng = np.random.default_rng(seed)
        self.s = self.game.random_states(1)
        if self.start == "real":        # about two minutes left, within 6, a possession just starting
            r = self.game.rng
            self.s.t[:], self.s.m[:], self.s.k[:] = r.integers(100, 121), r.integers(-6, 7), 0
        for k, v in (options or {}).items():
            getattr(self.s, k)[:] = v
        return self._out()

    def step(self, action):
        a = int(action)
        if not self.action_masks()[a]:
            a = 0 if self.s.p[0] == 0 else DEFEND
        self.s, done, reward = self.game.step(self.s, np.array([a]))
        obs, info = self._out()
        return obs, float(reward[0]), bool(done[0]), False, info


gym.register(id="clutch/ClutchEnv-v1", entry_point="clutch.sim.gym_env:ClutchEnv")
