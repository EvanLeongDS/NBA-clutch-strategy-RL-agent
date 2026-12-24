"""The trained network, in numpy: win probability of every action for two real lineups. Reads the files
`python -m clutch.eval.bundle` writes to app/data/."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import matchup
import numpy as np
import pandas as pd
from matchup import PLAYER_COLS, TEAM_COLS

try:    # the network's matrices are small: one thread is faster, and many times faster on a busy machine
    from threadpoolctl import threadpool_limits
    threadpool_limits(1, user_api="blas")
except ImportError:
    pass

DATA = Path(__file__).resolve().parent / "data"
M = 15
OFFENSE = ("first_look", "shoot2", "shoot3", "rim", "mid", "corner3", "above3", "star2", "star3",
           "hold2", "hold3", "hold_star2", "hold_star3", "run_out", "timeout")
DEFENSE = ("defend", "foul", "foul_worst")
LABELS = {
    "first_look": "Take the first good look", "shoot2": "Hunt a 2", "shoot3": "Hunt a 3",
    "rim": "Attack the rim", "mid": "Hunt a mid-range 2", "corner3": "Hunt a corner 3",
    "above3": "Hunt an above-the-break 3", "star2": "Hunt a 2 for {star}", "star3": "Hunt a 3 for {star}",
    "hold2": "Hold, then a 2", "hold3": "Hold, then a 3", "hold_star2": "Hold, then a 2 for {star}",
    "hold_star3": "Hold, then a 3 for {star}", "run_out": "Run out the clock", "timeout": "Call a timeout",
    "defend": "Defend", "foul": "Foul whoever has it", "foul_worst": "Wait to foul {worst}",
}
# foul_worst for a defense that is behind: the leader can run out the clock, so while it waits it also goes
# for the ball (a steal, or a layup given up), and after 8 seconds it fouls whoever has it
PRESS = "Press, foul {worst} if he gets it"
NEAR_TIE = 0.005            # the network's own error is about this size
MAX_MARGIN = 8              # margins it was trained on
_BUMPS = np.linspace(np.log(1.0), np.log(121.0), 12)


@dataclass(frozen=True)
class Situation:
    t: int                  # seconds left, 1..120
    margin: int             # our score minus theirs
    has_ball: bool
    after_timeout: bool = False
    ftg_us: int = 0
    ftg_them: int = 0
    timeouts_us: int = 1    # 0, 1, 2 (= 2 or more)
    timeouts_them: int = 1


def load_ratings(data_dir: Path = DATA) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    m = json.loads((data_dir / "side_models.json").read_text(encoding="utf-8"))
    return (pd.read_parquet(data_dir / "players.parquet").set_index("person_id"),
            pd.read_parquet(data_dir / "teams.parquet").set_index("team_id"), m)


def side(five: pd.DataFrame, team: pd.Series | None, home: float, models: dict) -> np.ndarray:
    """Five players (rows of the players table) and their team's ratings as network inputs."""
    t = np.zeros((1, len(TEAM_COLS))) if team is None else team[TEAM_COLS].to_numpy(float)[None]
    return matchup.side_from(five[PLAYER_COLS].to_numpy(float)[None], t, np.array([home]), models)[0]


def star_of(five: pd.DataFrame) -> int:
    return int(five.use.to_numpy().argmax())


def worst_free_throws(five: pd.DataFrame) -> int:
    return int(five.p_ft.to_numpy().argmin())


def encode(s: Situation, us_z: np.ndarray, them_z: np.ndarray) -> np.ndarray:
    t = float(s.t)
    m = np.zeros(2 * M + 1)
    m[int(np.clip(s.margin, -M, M)) + M] = 1.0
    count = lambda x: [float(x == i) for i in range(3)]                       # noqa: E731
    return np.concatenate([
        [t / 120, min(t, 24) / 24, t < 24], np.exp(-(((np.log(t + 1.0) - _BUMPS) / 0.35) ** 2)),
        [t < 14, t <= 5], m, [s.margin / 8.0], [not s.has_ball, s.after_timeout, s.ftg_us, s.ftg_them],
        count(s.timeouts_us), count(s.timeouts_them), us_z, them_z]).astype(np.float32)


def legal(s: Situation) -> np.ndarray:
    ok = np.zeros(len(OFFENSE) + len(DEFENSE), bool)
    if s.has_ball:
        ok[: len(OFFENSE)] = True
        ok[OFFENSE.index("run_out")] = s.t < 24
        ok[OFFENSE.index("timeout")] = not s.after_timeout and s.timeouts_us > 0
    else:
        ok[len(OFFENSE):] = [True, True, not s.ftg_us]
    return ok


class Network:
    def __init__(self, data_dir: Path = DATA):
        with np.load(data_dir / "dqn.npz") as z:
            self.z = {k: z[k] for k in z.files}
        self.depth = sum(k.startswith("w") for k in self.z) - 2
        self.support = {k[8:]: v for k, v in self.z.items() if k.startswith("support_")}
        self.average = self.z["average"]

    def values(self, s: Situation, us: np.ndarray, them: np.ndarray) -> np.ndarray:
        """Win probability per action (NaN = not allowed)."""
        return self.values_many([s], us, them)[0]

    def values_many(self, ss: list[Situation], us: np.ndarray, them: np.ndarray) -> np.ndarray:
        """values() of several situations with the same two lineups, in one pass: (situations, actions)."""
        z, d = self.z, self.depth
        us_z, them_z = (((v - z["mean"]) / z["std"]).astype(np.float32) for v in (us, them))
        rows = []
        for s in ss:
            x = encode(s, us_z, them_z)
            if z.get("cross", False):        # the clock inputs again, for this margin and side of the ball
                clock, margin = x[: len(_BUMPS) + 5], x[len(_BUMPS) + 5: len(_BUMPS) + 5 + 2 * M + 1]
                where = np.concatenate([margin * s.has_ball, margin * (not s.has_ball)])
                x = np.concatenate([x, np.outer(where, clock).ravel()])
            rows.append(x)
        x = np.stack(rows)
        for i in range(d):
            x = np.maximum(x @ z[f"w{i}"].T + z[f"b{i}"], 0.0)
        ok = np.stack([legal(s) for s in ss])
        a = x @ z[f"w{d + 1}"].T + z[f"b{d + 1}"]
        if z["dueling"]:
            mean = (a * ok).sum(1, keepdims=True) / ok.sum(1, keepdims=True)
            a = (x @ z[f"w{d}"].T + z[f"b{d}"])[:, :1] + a - mean
        return np.where(ok, 1 / (1 + np.exp(-a.astype(float))), np.nan)

    def unusual(self, us: np.ndarray, them: np.ndarray) -> tuple[bool, bool]:
        """Is each lineup further from the training lineups than 99% of them are?"""
        return tuple(bool(matchup.support_distance(x, self.support)[0] > self.support["limit"])
                     for x in (us, them))


def label(action: str, star: str, worst: str, behind: bool = False) -> str:
    """What an action is called; behind: the team that chooses trails."""
    return (PRESS if behind and action == "foul_worst" else LABELS[action]).format(star=star, worst=worst)


def action_table(q: np.ndarray, star: str, worst: str, behind: bool = False) -> pd.DataFrame:
    """Best action first; actions that are not allowed (NaN) are left out."""
    d = pd.DataFrame({"action": OFFENSE + DEFENSE, "win": q}).dropna()
    d["label"] = [label(a, star, worst, behind) for a in d.action]
    d["behind_best"] = d.win.max() - d.win
    return d.sort_values("win", ascending=False, ignore_index=True)
