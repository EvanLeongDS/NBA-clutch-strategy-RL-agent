"""Sanity baseline: Stable-Baselines3's DQN on the same game, graded on the same answer key.

    python -m clutch.agents.sb3_baseline --steps 3e6

SB3's DQN has no action masking, dueling head or prioritized replay. Illegal actions fall back to the safe
default, as in ClutchEnv-v1, and are masked when it is graded. Its network and batch size match ours.
"""

from __future__ import annotations

import argparse
import json
import logging
import time

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecEnv

from clutch.agents.dqn import RUNS, AnswerKey, training_matchups
from clutch.perf import full_speed
from clutch.sim.gym_env import N_OBS, observe, side_scale
from clutch.sim.vec_env import DEFEND, N_ACTIONS, VecGame, action_mask

log = logging.getLogger(__name__)


class ClutchVecEnv(VecEnv):
    """Many end games at once, in the interface SB3 expects (finished games restart by themselves)."""

    def __init__(self, n: int, seed: int = 0):
        p, a, b = training_matchups(seed=seed)
        self.mean, self.std = side_scale(np.concatenate([a, b]))
        self.az = ((a - self.mean) / self.std).astype(np.float32)
        self.bz = ((b - self.mean) / self.std).astype(np.float32)
        self.game = VecGame(p, a, b, seed=seed)
        self.render_mode = None
        super().__init__(n, gym.spaces.Box(-np.inf, np.inf, (N_OBS,), np.float32),
                         gym.spaces.Discrete(N_ACTIONS))

    def _obs(self, s):
        return observe(s, self.az, self.bz)

    def reset(self):
        self.s = self.game.random_states(self.num_envs)
        return self._obs(self.s)

    def step_async(self, actions):
        legal = action_mask(self.s)[np.arange(self.num_envs), actions]
        self.a = np.where(legal, actions, np.where(self.s.p == 0, 0, DEFEND))

    def step_wait(self):
        s, done, r = self.game.step(self.s, self.a)
        infos = [{} for _ in range(self.num_envs)]
        if done.any():
            last = self._obs(s)
            for i in np.flatnonzero(done):
                infos[i] = {"terminal_observation": last[i], "TimeLimit.truncated": False}
            s.put(done, self.game.random_states(int(done.sum())))
        self.s = s
        return self._obs(s), r, done, infos

    def close(self):
        pass

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name, None)] * self.num_envs

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        raise NotImplementedError(method_name)

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs


class Grade(BaseCallback):
    """Score the network against the answer key a few times during training."""

    def __init__(self, key: AnswerKey, every: int):
        super().__init__()
        self.key, self.every, self.history, self.t0 = key, every, [], time.time()

    def _on_step(self) -> bool:
        if self.num_timesteps // self.every > len(self.history):
            with torch.no_grad():
                parts = np.array_split(self.key.x, max(len(self.key.x) // 65_536, 1))
                q = np.concatenate([self.model.q_net(torch.from_numpy(x)).numpy() for x in parts])
            g = self.key.grade(q)
            self.history.append({"step": self.num_timesteps, "minutes": (time.time() - self.t0) / 60, **g})
            u = g["unseen"]
            log.info("sb3 %.2fM unseen: within tie %.3f clear %.3f regret %.3f pp error %.2f pp (%.1f min)",
                     self.num_timesteps / 1e6, u["within_tie"], u["clear"], u["regret_pp"], u["error_pp"],
                     self.history[-1]["minutes"])
        return True


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m clutch.agents.sb3_baseline")
    ap.add_argument("--steps", type=float, default=3e6)
    ap.add_argument("--envs", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    full_speed()
    torch.set_num_threads(4)
    env = ClutchVecEnv(args.envs, args.seed)
    key = AnswerKey(env.mean, env.std)
    model = DQN("MlpPolicy", env, learning_rate=lambda left: 1e-5 + left * 1e-3, buffer_size=500_000,
                learning_starts=20_000, batch_size=1024, tau=0.05,
                target_update_interval=args.envs, gamma=1.0,
                train_freq=1, gradient_steps=1, exploration_fraction=0.4, exploration_final_eps=0.1,
                policy_kwargs={"net_arch": [256, 256, 256]}, seed=args.seed, device="cpu")
    grade = Grade(key, int(args.steps // 5))
    model.learn(int(args.steps) + args.envs, callback=grade, log_interval=None)
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "sb3.json").write_text(json.dumps({"steps": args.steps, "history": grade.history}))


if __name__ == "__main__":
    main()
