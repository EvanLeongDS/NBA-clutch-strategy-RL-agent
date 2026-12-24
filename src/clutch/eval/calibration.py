"""Do the simulators get the win probability right at every moment of the clutch, and for every choice?

The first version of the simulators was only tested at 2:00 with both teams playing like real coaches. That
hides two kinds of errors: those in the last seconds, and those in the value of choices real coaches rarely
make, such as not fouling when behind with the shot clock off, which it rated better than fouling. So
eval/validate.py and eval/validate2.py also check
  - every labeled possession of the last 2:00 (4th quarter or overtime, within 6 points): how often did the
    team with the ball win from there, against the model with both teams playing like real coaches
  - every choice: how often did the teams that made it win, against the value the model puts on it
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from clutch import config
from clutch.features import labels
from clutch.features.segments import usable_games
from clutch.sim.model import PACE_M, M

TIMES, TIME_LABELS = [0, 5, 12, 23, 35, 60, 120], ["1-5 s", "6-12 s", "13-23 s", "24-35 s", "36-60 s",
                                                   "61-120 s"]
MARGINS, MARGIN_LABELS = [-7, -4, -1, 0, 3, 6], ["down 4-6", "down 1-3", "tied", "up 1-3", "up 4-6"]
MIN_N, MAX_GAP = 200, 0.05            # no situation with this many real possessions may be off by more


def logloss(p, y) -> float:
    p, y = np.clip(np.asarray(p, float), 1e-3, 1 - 1e-3), np.asarray(y)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def possessions() -> pd.DataFrame:
    """Every clutch possession of the completed seasons: its state, and whether the offense won the game."""
    d, _ = labels.load()
    to = pd.read_parquet(config.PROCESSED_DIR / "possessions.parquet",
                         columns=["game_id", "poss_num", "to_off_start", "to_def_start"])
    d = d.merge(to, on=["game_id", "poss_num"])
    d["win"] = (d.offense_is_home == d.game_id.map(usable_games().set_index("game_id").home_win)).astype(int)
    for c in ("to_off", "to_def"):
        d[c] = d[f"{c}_start"].fillna(1).clip(0, 2).astype(int)
    d["time"] = pd.cut(d.t, TIMES, labels=TIME_LABELS)
    d["score"] = pd.cut(d.m, MARGINS, labels=MARGIN_LABELS)
    return d


def _interval(x: pd.DataFrame) -> pd.DataFrame:
    """Add the 95% range of the real rate, whether the prediction is in it, and the gap."""
    k, z = x.actual * x.n, 1.96
    mid = (k + z * z / 2) / (x.n + z * z)
    half = z * np.sqrt(x.n * x.actual * (1 - x.actual) + z * z / 4) / (x.n + z * z)
    lo, hi = mid - half, mid + half
    return x.assign(lo=lo, hi=hi, inside=(lo <= x.predicted) & (x.predicted <= hi),
                    gap=x.predicted - x.actual)


def cells(d: pd.DataFrame, pred: str) -> pd.DataFrame:
    """Real and predicted win rate per score and clock."""
    g = d.groupby(["score", "time"], observed=True)
    return _interval(g.agg(n=("win", "size"), actual=("win", "mean"), predicted=(pred, "mean")).reset_index())


def values_v1(d: pd.DataFrame, s) -> dict[str, np.ndarray]:
    """What simulator v1 (both teams like real coaches) says at each possession: winning with the ball, the
    defense's two choices, and the shot that was taken, at the second it was taken."""
    t, m, fo, fd = (d[c].to_numpy().astype(int) for c in ("t", "m", "ftg_off", "ftg_def"))
    u, three, held = _shot(d)
    return {"win": s.V[t, M + m, 0, fo, fd], "defend": s.Q_defend[t, M - m, 1, fd, fo],
            "foul": s.Q_foul[t, M - m, 1, fd, fo], "shot": s.R[u, held, three, M + m, 0, fo, fd]}


def values_v2(d: pd.DataFrame, s) -> dict[str, np.ndarray]:
    """The same for simulator v2; s: Solver2(...).solve(keep_q=True)."""
    t, m, fo, fd = (d[c].to_numpy().astype(int) for c in ("t", "m", "ftg_off", "ftg_def"))
    u, three, held = _shot(d)
    to, td = d.to_off.to_numpy(), d.to_def.to_numpy()
    kind = s.R[u, 0, 2 * held, :, M + m, fo, fd, to, td]                           # [n, type of shot]
    cell = np.searchsorted(PACE_M, m)
    mix = np.where(held[:, None], s.off[0].late[0][cell], s.off[0].share[0][cell])
    mix = mix * ((np.arange(8) >= 4) == three[:, None])
    return {"win": s.V[t, 0, 0, M + m, fo, fd, to, td], "shot": (mix * kind).sum(1) / mix.sum(1),
            **{k: s.Q_def[t, i, 0, M - m, fd, fo, td, to] for i, k in enumerate(("defend", "foul"))}}


def _shot(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(clock, a 3, held first) of the possession's first shot; 0 where there was none."""
    return (np.floor(d.first_attempt_clock.fillna(0)).to_numpy().astype(int).clip(0, 120),
            (d.first_attempt_value == 3).to_numpy().astype(int),
            (d.off_action == "hold").to_numpy().astype(int))


def choices(d: pd.DataFrame, v: dict[str, np.ndarray]) -> pd.DataFrame:
    """Real win rate of the teams that made each choice, and the model's value of it. d: possessions(),
    v: values_v1 or values_v2."""
    fouled, known = labels.defense_choice(d)
    late, near = d.t < 24, d.m <= 3
    spot = np.select([(d.m > 0) & late & near, (d.m > 0) & late, (d.m > 0) & (d.t <= 60) & near,
                      (d.m > 0) & (d.t <= 60), (d.m == -3) & (d.t <= 12)],
                     ["down 1-3, shot clock off", "down 4-6, shot clock off", "down 1-3, 24-60 s",
                      "down 4-6, 24-60 s", "up 3, last 12 s"], "")
    dfn = pd.DataFrame({"side": "defense", "spot": spot, "choice": np.where(fouled, "foul", "do not foul"),
                        "win": 1 - d.win, "value": np.where(fouled, v["foul"], v["defend"])})
    _, three, held = _shot(d)
    took = d.off_action.isin(["shoot2", "shoot3", "hold"]) & ~labels.chase_state(d.start_clock, d.m)
    margin = pd.cut(d.m, [-7, -4, -3, -1, 0, 6], labels=["down 4-6", "down 3", "down 1-2", "tied", "ahead"])
    clock = pd.cut(d.t, [0, 23, 60, 120], labels=["last 23 s", "24-60 s", "61-120 s"])
    name = np.array([["shoot a 2", "shoot a 3"], ["hold, then a 2", "hold, then a 3"]])[held, three]
    off = pd.DataFrame({"side": "offense", "spot": margin.astype(str) + ", " + clock.astype(str),
                        "choice": name, "win": d.win, "value": v["shot"]})
    x = pd.concat([dfn[known & (spot != "")], off[took & (d.t > 3)]], ignore_index=True)
    g = x.groupby(["side", "spot", "choice"])
    out = g.agg(n=("win", "size"), actual=("win", "mean"), predicted=("value", "mean")).reset_index()
    return _interval(out[out.n >= 20].reset_index(drop=True))


def test(d: pd.DataFrame, v: dict[str, np.ndarray], holdout: str) -> dict:
    """d: possessions(), v: values_v1 or values_v2 from a model that never saw the holdout season."""
    d, pred = d.assign(pred=v["win"]), "pred"
    made = choices(d, v)
    held, fit = d[d.season == holdout], d[d.season != holdout]
    rate = fit.groupby(["m", "time"], observed=True).win.agg(["sum", "size"])
    rate = ((rate["sum"] + 1) / (rate["size"] + 2)).rename("lookup")
    look = held.merge(rate.reset_index(), on=["m", "time"], how="left").lookup.fillna(0.5)
    every, new = cells(d, pred), cells(held, pred)
    big = every[every.n >= MIN_N]
    out = {"held": new, "all": every, "possessions": len(held),
           "mean_gap": float((held[pred] - held.win).mean()),
           "logloss": logloss(held[pred], held.win), "logloss_lookup": logloss(look, held.win),
           "inside": float(new.inside.mean()), "worst": float(big.gap.abs().max()), "choices": made,
           "choices_inside": float(made.inside.mean())}
    out["checks"] = {
        "Every possession: mean win rate within 2 percentage points": abs(out["mean_gap"]) <= 0.02,
        "Every possession: log loss no worse than a lookup by margin and clock (+0.005)":
            out["logloss"] <= out["logloss_lookup"] + 0.005,
        "Every possession: at least 90% of situations inside the 95% interval": out["inside"] >= 0.9,
        f"All seasons: no situation with {MIN_N}+ possessions off by more than {100 * MAX_GAP:.0f} points":
            out["worst"] <= MAX_GAP,
        "All seasons: the value of at least 80% of choices inside the 95% interval":
            out["choices_inside"] >= 0.8}
    return out


def report(r: dict, holdout: str) -> list[str]:
    """Markdown for the validation reports."""
    t = r["all"].assign(cell=lambda x: [f"{100 * p:.0f}% / {100 * a:.0f}%" + ("" if i else " ✱")
                                        for p, a, i in zip(x.predicted, x.actual, x.inside, strict=True)])
    t = t.pivot(index="score", columns="time", values="cell").fillna("")
    t.index.name = "team with the ball"
    return [
        "## At every possession", "",
        f"The same test for every labeled possession of the last 2:00, {r['possessions']:,} of them in the "
        f"held-out season. Mean difference {100 * r['mean_gap']:+.1f} pp; log loss {r['logloss']:.4f} "
        f"against {r['logloss_lookup']:.4f} for a lookup by margin and clock; {r['inside']:.0%} of the "
        f"{len(r['held'])} situations inside the real rate's 95% interval.", "",
        f"All seasons, simulator / real win rate (✱: outside the 95% interval; {holdout} was not used in the "
        "fit):", "", t.to_markdown(), "",
        "## For every choice", "",
        "How often the teams that made a choice went on to win, against the model's value of that choice "
        "(for shots: at the second they were taken), with both teams playing like real coaches afterward. "
        f"All seasons; {r['choices_inside']:.0%} of the {len(r['choices'])} rows are inside the 95% "
        "interval.", "",
        *_choice_table(r["choices"]), ""]


def _choice_table(c: pd.DataFrame) -> list[str]:
    rows = ["| Side | Situation | Choice | Possessions | Real win rate (95% interval) | Simulator |",
            "|---|---|---|---|---|---|"]
    for x in c.itertuples():
        real = f"{100 * x.actual:.1f}% ({100 * x.lo:.1f}–{100 * x.hi:.1f})"
        model = f"{100 * x.predicted:.1f}%" + ("" if x.inside else " ✱")
        rows.append(f"| {x.side} | {x.spot} | {x.choice} | {x.n:,} | {real} | {model} |")
    return rows
