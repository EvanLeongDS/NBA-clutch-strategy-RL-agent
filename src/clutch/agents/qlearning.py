"""Tabular Q-learning on the Monte Carlo simulator.

The agent learns only from simulated games (it never sees the model's
equations); we then measure how close it gets to the exact backward-induction
answer. Q is stored as a flat Python list for speed.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

import numpy as np

from clutch.sim.env import Env
from clutch.sim.model import NM, OFF_ACTIONS, M, Params, Solver, T

N_ACT = len(OFF_ACTIONS)  # defense uses actions 0 (defend) and 1 (foul)
SHAPE = (T + 1, NM, 2, 2, 2, N_ACT)


def _sidx(t, m, p, fs, fo) -> int:
    mi = max(-M, min(M, m)) + M
    return ((((t * NM + mi) * 2 + p) * 2 + fs) * 2 + fo) * N_ACT


def dp_q_table(solver: Solver) -> np.ndarray:
    """Exact Q*(state, action) for the agent's decisions, same layout as SHAPE."""
    Q = np.full(SHAPE, np.nan)
    pf = solver.pi_foul[:, :, 0]
    for a in range(N_ACT):
        Q[:, :, 0, :, :, a] = pf * solver.Q_foul[:, :, 0] + (1 - pf) * solver.Q_off[:, a, :, 0]
    Q[:, :, 1, :, :, 0] = solver.Q_defend[:, :, 1]
    Q[:, :, 1, :, :, 1] = solver.Q_foul[:, :, 1]
    return Q


def compare(Q: np.ndarray, Qstar: np.ndarray, max_margin: int = 6, min_gap: float = 0.01) -> dict:
    """Policy agreement and value error over t = 1..120, |margin| <= max_margin."""
    sl = (slice(1, T + 1), slice(M - max_margin, M + max_margin + 1))
    q, qs = Q[sl], Qstar[sl]
    legal = ~np.isnan(qs)
    q = np.where(legal, q, -np.inf)
    qs_m = np.where(legal, qs, -np.inf)
    best, best_star = q.argmax(-1), qs_m.argmax(-1)
    srt = np.sort(qs_m, axis=-1)
    gap = srt[..., -1] - srt[..., -2]
    clear = gap >= min_gap
    v, vs = q.max(-1), qs_m.max(-1)
    qerr = np.abs(q - qs)[legal]
    # cost of acting greedily on Q for one decision, then optimally afterwards
    regret = vs - np.take_along_axis(qs_m, best[..., None], -1)[..., 0]
    return {
        "agreement_all": float((best == best_star).mean()),
        "agreement_clear": float((best == best_star)[clear].mean()),
        "clear_share": float(clear.mean()),
        "value_mae": float(np.abs(v - vs).mean()),
        "value_max_err": float(np.abs(v - vs).max()),
        "q_mae": float(qerr.mean()),
        "q_max_err": float(qerr.max()),
        "q_p99_err": float(np.quantile(qerr, 0.99)),
        "regret_mean": float(regret.mean()),
        "regret_max": float(regret.max()),
    }


@dataclass
class QLearner:
    params: Params
    seed: int = 0
    Q: list = field(init=False)
    N: list = field(init=False)

    def __post_init__(self):
        size = int(np.prod(SHAPE))
        self.Q = [0.5] * size
        self.N = [0] * size
        self.env = Env(self.params, seed=self.seed)
        self.rng = random.Random(self.seed + 1)

    def _greedy(self, base: int, legal: list[int]) -> int:
        Q = self.Q
        return max(legal, key=lambda a: Q[base + a])

    def train(self, episodes: int, eps_start=1.0, eps_end=0.05, alpha_pow=0.6,
              checkpoints: int | list[int] = 10, qstar: np.ndarray | None = None, log=print):
        """Run `episodes` simulated games. `checkpoints` is a count (evenly spaced) or
        explicit episode numbers at which to compare against `qstar`."""
        env, rng, Q, N = self.env, self.rng, self.Q, self.N
        if isinstance(checkpoints, int):
            step = max(1, episodes // checkpoints)
            checks = set(range(step, episodes + 1, step))
        else:
            checks = {c for c in checkpoints if 0 < c <= episodes}
        curve = []
        start = time.time()
        for ep in range(1, episodes + 1):
            eps = max(eps_end, eps_start - (eps_start - eps_end) * ep / (0.8 * episodes))
            # exploring starts: a random state (any time in the last 2:00, margin within 8) AND a
            # random first action, so every state-action pair keeps being sampled as eps decays
            state = (rng.randint(1, T), rng.randint(-8, 8), rng.randint(0, 1),
                     rng.randint(0, 1), rng.randint(0, 1))
            first = True
            while state is not None:
                base = _sidx(*state)
                legal = env.legal_actions(state)
                if first or rng.random() < eps:
                    a, first = rng.choice(legal), False
                else:
                    a = self._greedy(base, legal)
                nxt, r = env.step(state, a)
                if nxt is None:
                    target = r
                else:
                    nb = _sidx(*nxt)
                    target = max(Q[nb + x] for x in env.legal_actions(nxt))
                i = base + a
                N[i] += 1
                Q[i] += (target - Q[i]) / (N[i] ** alpha_pow)
                state = nxt
            if qstar is not None and ep in checks:
                c = compare(self.q_array(), qstar)
                c.update(episodes=ep, seconds=round(time.time() - start, 1))
                curve.append(c)
                log(f"  {ep:>9,} episodes  agreement(clear)={c['agreement_clear']:.3f}  "
                    f"value MAE={c['value_mae']:.4f}  ({c['seconds']}s)")
        return curve

    def q_array(self) -> np.ndarray:
        return np.array(self.Q, dtype=float).reshape(SHAPE)

    def visits(self) -> np.ndarray:
        return np.array(self.N).reshape(SHAPE)
