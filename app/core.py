"""Data access for the dashboard. Reads the tables `python -m clutch.eval.compare` (league) and
`python -m clutch.eval.teams` (every team) write to app/data/; needs no database and no project package, so
the container stays small."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
M = 15                       # margins -15..15 are stored
OFF_ACTIONS = ["shoot2", "shoot3", "hold2", "hold3", "run_out"]
DEF_ACTIONS = ["defend", "foul"]
LABELS = {
    "shoot2": "Shoot a 2 now", "shoot3": "Shoot a 3 now", "hold2": "Hold, then shoot a 2",
    "hold3": "Hold, then shoot a 3", "run_out": "Run out the clock",
    "defend": "Defend", "foul": "Foul intentionally",
    "turnover": "Turned it over", "fouled": "Fouled before choosing", "other": "Other",
}
NEAR_TIE = 0.0025


@dataclass(frozen=True)
class State:
    t: int            # seconds left, 1..120
    margin: int       # our score minus theirs
    has_ball: bool
    ftg_us: int = 0   # we have a foul to give
    ftg_them: int = 0

    def describe(self) -> str:
        score = "tied" if self.margin == 0 else (f"up {self.margin}" if self.margin > 0
                                                  else f"down {-self.margin}")
        ball = "our ball" if self.has_ball else "their ball"
        return f"{self.t} s left, {score}, {ball}"


def load_tables(key: str, data_dir: Path = DATA) -> dict[str, np.ndarray]:
    with np.load(data_dir / f"q_{key}.npz") as z:
        return {k: z[k] for k in z.files}


def load_meta(data_dir: Path = DATA) -> dict:
    return json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))


def load_teams(data_dir: Path = DATA) -> dict:
    return json.loads((data_dir / "teams.json").read_text(encoding="utf-8"))


def team_groups(teams: dict[str, dict]) -> dict[str, list[str]]:
    """Menu of conferences, then their divisions, each with its teams in alphabetical order."""
    keys = sorted(teams, key=lambda k: teams[k]["name"])
    pick = lambda field, v: [k for k in keys if teams[k][field] == v]                      # noqa: E731
    out = {"All teams": keys}
    for c in sorted({x["conference"] for x in teams.values()}):
        out[f"{c}ern Conference"] = pick("conference", c)
    for d in sorted({(x["conference"], x["division"]) for x in teams.values()}):
        out[f"{d[1]} Division"] = pick("division", d[1])
    return out


def load_decisions(data_dir: Path = DATA) -> pd.DataFrame:
    return pd.read_parquet(data_dir / "decisions.parquet")


def _idx(s: State) -> tuple[int, int]:
    if not (1 <= s.t <= 120 and -M <= s.margin <= M):
        raise ValueError(f"state out of range: {s}")
    return s.t - 1, M + s.margin


def must_foul(s: State) -> bool:
    """The rule of engine.must_foul: behind, without the ball, shot clock off."""
    return not s.has_ball and s.margin < 0 and s.t < 24


def action_values(tab: dict, s: State) -> pd.DataFrame:
    """One row per legal action: win probability if we take it now and play optimally after,
    its 95% bootstrap band, and the share of bootstrap refits in which it is the best action."""
    i, mi = _idx(s)
    fs, fo = int(s.ftg_us), int(s.ftg_them)
    if s.has_ball:
        names, key = OFF_ACTIONS, "off"
        q = tab["q_off"][i, :, mi, fs, fo]
        pb = tab["p_best_off"][i, :, mi, fs, fo] if "p_best_off" in tab else np.full(len(names), np.nan)
    else:
        names, key = DEF_ACTIONS, "def"
        q = tab["q_def"][i, :, mi, fs, fo]
        if "p_best_def" in tab:
            pf = float(tab["p_best_def"][i, mi, fs, fo])
            pb = np.array([1 - pf, pf])
        else:
            pb = np.full(2, np.nan)
    lo = tab[f"q_{key}_lo"][i, :, mi, fs, fo] if f"q_{key}_lo" in tab else np.full(len(names), np.nan)
    hi = tab[f"q_{key}_hi"][i, :, mi, fs, fo] if f"q_{key}_hi" in tab else np.full(len(names), np.nan)
    df = pd.DataFrame({"action": names, "label": [LABELS[a] for a in names], "win": q.astype(float),
                       "lo": lo.astype(float), "hi": hi.astype(float), "p_best": pb.astype(float)})
    if must_foul(s):
        df = df[df.action != "defend"].assign(p_best=np.nan)
    df = df[df.win.notna()].reset_index(drop=True)
    df["best"] = df.win == df.win.max()
    df["behind_best"] = df.win.max() - df.win
    return df


def win_now(tab: dict, s: State) -> tuple[float, float]:
    """Win probability from this state: playing optimally, and playing like real coaches."""
    i, mi = _idx(s)
    p = 0 if s.has_ball else 1
    best = tab["q_def"][i, 1, mi, s.ftg_us, s.ftg_them] if must_foul(s) else tab["v_opt"][
        i, mi, p, s.ftg_us, s.ftg_them]
    return (float(best),
            float(tab["v_coach"][i, mi, p, s.ftg_us, s.ftg_them]))


def coach_mix(tab: dict, s: State) -> pd.Series:
    """The simulator's (smoothed) coach policy at this state."""
    i, _ = _idx(s)
    if s.has_ball:
        mix = tab["coach_off"][i, M + s.margin]
        return pd.Series(mix, index=OFF_ACTIONS, dtype=float)
    pf = float(tab["coach_def"][i, M - s.margin, s.ftg_us])   # defense's foul-to-give
    return pd.Series([1 - pf, pf], index=DEF_ACTIONS)


def window_for(t: int) -> int:
    return 2 if t <= 12 else (4 if t <= 36 else 8)


def similar_decisions(dec: pd.DataFrame, s: State, window: int | None = None,
                      team_id: int | None = None, seasons: list[str] | None = None) -> tuple[pd.Series, int]:
    """What real teams did in states like this one: same margin and possession, the same foul-
    to-give for the defense, within `window` seconds. Returns (shares by choice, count)."""
    w = window_for(s.t) if window is None else window
    near = (dec.t - s.t).abs() <= w
    if seasons is not None:
        near &= dec.season.isin(seasons)
    if s.has_ball:
        x = dec[near & (dec.m == s.margin) & (dec.ftg_def == s.ftg_them)]
        if team_id is not None:
            x = x[x.offense_team_id == team_id]
        a = x.off_action.fillna("fouled").astype(str)
        hold = a == "hold"
        a = a.where(~hold, np.where(x.first_attempt_value == 3, "hold3", "hold2"))
        a = a.replace({"run_out_clock": "run_out"})
        order = OFF_ACTIONS + ["turnover", "fouled", "other"]
    else:
        x = dec[near & (dec.m == -s.margin) & (dec.ftg_def == s.ftg_us)]
        if team_id is not None:
            x = x[x.defense_team_id == team_id]
        a = pd.Series(np.where(x.def_action == "defend", "defend", "foul"), index=x.index)
        order = DEF_ACTIONS
    shares = a.value_counts(normalize=True).reindex(order).fillna(0.0)
    return shares, len(x)


def recommendation(values: pd.DataFrame) -> dict:
    best = values[values.best].iloc[0]
    runner = values[~values.best].win.max() if (~values.best).any() else np.nan
    gap = float(best.win - runner) if not np.isnan(runner) else np.nan
    return {"action": best.action, "label": best.label, "win": float(best.win), "gap": gap,
            "near_tie": bool(gap < NEAR_TIE) if not np.isnan(gap) else False,
            "confidence": float(best.p_best)}
