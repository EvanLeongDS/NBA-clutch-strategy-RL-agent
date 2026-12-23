"""How well teams and coaches handle the last two minutes: the numbers behind two dashboard pages.

Reads the files `python -m clutch.eval.coaches build` writes to app/data/. A decision's cost is the win
probability it gave up against the best action. It is compared with what the average coach gives up in the
same situations, so facing hard ones does not count against anybody.

One season of close games is mostly noise, so `ranking` pulls every coach toward the average, the more so
the fewer close games there are (empirical Bayes), and gives a range with it.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
CLOSE_CALL = 0.0025          # within a quarter point of the best action counts as right
CLEAR = 0.01                 # a clear decision: the best action leads by at least a point
Z = 1.96

THREES, HOLDS = ("shoot3", "hold3"), ("hold2", "hold3")
# (situation, what is counted, our ball, margin from-to, seconds from-to, choices counted)
HABITS = [
    ("Any shot, last 2:00", "Shoot a 3", True, (-6, 6), (1, 120), THREES),
    ("Behind by 1 or 2, last 24 s", "Shoot a 3", True, (-2, -1), (1, 24), THREES),
    ("Behind by 3, last 30 s", "Shoot a 3", True, (-3, -3), (1, 30), THREES),
    ("Tied or ahead, 25 to 60 s", "Hold the ball first", True, (0, 6), (25, 60), HOLDS),
    ("Ahead by 3, 4 to 12 s", "Foul on purpose", False, (3, 3), (4, 12), ("foul",)),
    ("Behind, last 60 s", "Foul on purpose", False, (-6, -1), (1, 60), ("foul",)),
]


def load(data_dir: Path = DATA) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(scored decisions, close games, info)."""
    d, g = (pd.read_parquet(data_dir / f"clutch_{x}.parquet") for x in ("decisions", "games"))
    for x in (d, g):
        x["coach"], x["season"] = x.coach.astype(str), x.season.astype(str)
        small = x.select_dtypes(["int16", "int32", "float32"]).columns      # small on disk; sums need room
        x[small] = x[small].astype({c: "float64" if x[c].dtype == "float32" else "int64" for c in small})
    return d, g, json.loads((data_dir / "coaches.json").read_text(encoding="utf-8"))


def between(x: pd.DataFrame, first: str, last: str) -> pd.DataFrame:
    return x[(x.season >= first) & (x.season <= last)]


def with_edge(d: pd.DataFrame) -> pd.DataFrame:
    """Add `edge`: win probability saved against that season's average coach in the same situation. Season by
    season, because the whole league changes (more 3s); otherwise the ranking would compare eras."""
    k = d.groupby(["season", "ball"])[["regret", "average"]].transform("sum")
    return d.assign(edge=d.average * k.regret / k.average - d.regret)


def shrink(mean: np.ndarray, n: np.ndarray, noise: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Pull group means toward 0 by how noisy they are. `noise` is the variance of a single game. Returns
    (estimate, standard deviation, variance of the true differences between groups)."""
    w = n / noise
    centre = (w * mean).sum() / w.sum()
    spread = ((w * (mean - centre) ** 2).sum() - (len(mean) - 1)) / (w.sum() - (w ** 2).sum() / w.sum())
    spread = max(float(spread), 0.0)
    pull = spread / (spread + noise / n)
    return pull * mean, np.sqrt(spread * (1 - pull)), spread


def ranking(d: pd.DataFrame, g: pd.DataFrame, by: str, per82: float, min_games: int = 1) -> pd.DataFrame:
    """One row per team or coach (`by`), best decisions first. `score` is wins per 82 games against the
    average coach in the same situations, after shrinking; `lo` and `hi` are its 95% range."""
    d = with_edge(d)
    x = d.groupby([by, "game"], observed=True).edge.sum()
    k = x.groupby(level=0).agg(["mean", "size"])
    noise = float(((x - x.groupby(level=0).transform("mean")) ** 2).sum() / (len(x) - len(k)))
    k = k[k["size"] >= min_games]
    if len(k) < 3:
        return pd.DataFrame()
    est, sd, spread = shrink(k["mean"].to_numpy(), k["size"].to_numpy(), noise)
    out = pd.DataFrame({"games": k["size"], "score": per82 * est, "lo": per82 * (est - Z * sd),
                        "hi": per82 * (est + Z * sd), "raw": per82 * k["mean"]}, index=k.index)
    out["p_above"] = [0.5 * (1 + math.erf(e / s / math.sqrt(2))) if s > 0 else 0.5
                      for e, s in zip(est, sd, strict=True)]
    f = d.assign(right=d.regret <= CLOSE_CALL, clear=d.gap >= CLEAR).groupby(by, observed=True)
    out["decisions"], out["right"] = f.size(), f.right.mean()
    out["lost82"] = per82 * f.regret.sum() / out.games
    c = d[d.gap >= CLEAR]
    out["clear_right"] = (c.regret <= CLOSE_CALL).groupby(c[by], observed=True).mean()
    for ball, name in ((True, "offense"), (False, "defense")):
        out[name] = per82 * d[d.ball == ball].groupby(by, observed=True).edge.sum() / out.games
    r = g.groupby(by, observed=True).agg(
        won=("won", "sum"), played=("won", "size"), expected=("expected", "sum"), pf=("pts_for", "sum"),
        nf=("poss_for", "sum"), pa=("pts_against", "sum"), na=("poss_against", "sum"))
    out["won"], out["lost"] = r.won, r.played - r.won
    out["above"] = r.won - r.expected
    out["pts_for"], out["pts_against"] = 100 * r.pf / r.nf, 100 * r.pa / r.na
    out = out.sort_values(["score", "raw"], ascending=False)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    out.attrs.update(spread=per82 * math.sqrt(spread), noise=per82 * math.sqrt(noise))
    return out


def verdict(p_above: float) -> str:
    if p_above >= 0.9:
        return "likely above average"
    return "likely below average" if p_above <= 0.1 else "too close to call"


def _share(choice: pd.Series, counted: tuple) -> float:
    return float(choice.isin(counted).mean()) if len(choice) else np.nan


def habits(d: pd.DataFrame, mine: pd.Series) -> pd.DataFrame:
    """How often this team or coach makes a choice in known spots, everybody else, and the model."""
    d, rows = with_edge(d), []
    for name, what, ball, (m0, m1), (t0, t1), counted in HABITS:
        here = (d.ball == ball) & d.m.between(m0, m1) & d.t.between(t0, t1)
        x, rest = d[here & mine], d[here & ~mine]
        rows.append({"situation": name, "what": what, "n": len(x), "ours": _share(x.choice, counted),
                     "others": _share(rest.choice, counted),
                     "model": _share(x.best if len(x) else rest.best, counted),
                     "edge": 100 * float(x.edge.mean()) if len(x) else np.nan})
    return pd.DataFrame(rows)


def costliest(d: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    return d.nlargest(n, "regret")
