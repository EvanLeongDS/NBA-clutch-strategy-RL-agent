"""Validation gate for simulator v2: same test as v1, now with the real lineups on the floor.

    python -m clutch.eval.validate2          # writes results/VALIDATION_V2.md + a figure (~4 min)

Every held-out 2025-26 game is solved with both actual lineups (ratings as of that day), both teams
following the coach policy, and the prediction is compared with who won. Pass criteria:
  - the three v1 checks: mean within 2 points, Brier no worse than the lookup (+0.005), at least 80% of
    margin rows inside the 95% interval
  - with league-average lineups on both sides, v2 agrees with v1: mean gap under 1 point
  - the tests of eval/calibration.py with league-average lineups: every possession, and every choice
"""

from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd

from clutch import config
from clutch.eval import calibration
from clutch.eval.validate import RESULTS, brier, logloss, wilson
from clutch.features import segments
from clutch.perf import pool
from clutch.sim import params2
from clutch.sim.matchup import IX

log = logging.getLogger(__name__)
CACHE = config.PROCESSED_DIR / "validation2.parquet"
_P = {}


def entry_states(sides: dict, average: np.ndarray) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """First possession inside 2:00 of the 4th quarter within 6 points, per game, with both sides."""
    g = segments.usable_games()
    p = pd.read_parquet(config.PROCESSED_DIR / "possessions.parquet",
                        columns=["game_id", "poss_num", "period", "start_clock", "margin_start",
                                 "offense_is_home",
                                 "offense_team_id", "defense_team_id", "inferred_start", "ftg_off_start",
                                 "ftg_def_start", "to_off_start", "to_def_start"],
                        filters=[("period", "=", 4), ("start_clock", "<=", 120)])
    p = p[~p.inferred_start].sort_values(["game_id", "poss_num"]).drop_duplicates("game_id")
    e = p[p.margin_start.abs() <= 6].merge(g, on="game_id").reset_index(drop=True)
    e["win"] = (e.offense_is_home == e.home_win).astype(int)
    e["t"] = np.clip(np.floor(e.start_clock), 1, 120).astype(int)
    for a, b in (("fs", "ftg_off_start"), ("fo", "ftg_def_start")):
        e[a] = e[b].clip(0, 1).astype(int)
    for a, b in (("ts", "to_off_start"), ("to", "to_def_start")):
        e[a] = e[b].clip(0, 2).astype(int)
    row = {k: i for i, k in enumerate(zip(sides["game_id"], sides["poss_num"], strict=True))}
    i = np.array([row.get((a, b), -1) for a, b in zip(e.game_id, e.poss_num, strict=True)])
    e["has_lineups"] = i >= 0
    off, dfn = sides["offense"][i].copy(), sides["defense"][i].copy()
    off[i < 0], dfn[i < 0] = average, average         # no lineup recovered: league average, but keep home
    h = np.where(e.neutral_site, 0.0, np.where(e.offense_is_home, 0.5, -0.5))
    off[:, IX["home"]], dfn[:, IX["home"]] = h, -h
    return e, off, dfn


def _init(params_path: str) -> None:
    from clutch.sim.model2 import Params2
    _P["p"] = Params2.from_dict(json.loads(open(params_path).read()))


def _predict(job) -> float:
    from clutch.sim.model2 import M, Solver2
    off, dfn, t, m, fs, fo, ts, to = job
    s = Solver2(_P["p"], off, dfn, "coach", "coach").solve(int(t))
    return float(s.V[t, 0, 0, m + M, fs, fo, ts, to])


def run(fit_sample: int = 800, workers: int = 10) -> dict:
    from clutch.sim.model import Params, Solver
    from clutch.sim.model2 import M, Params2, Solver2
    f_v1, _, f_params, f_sides = params2.FILES[False]
    base = json.loads(f_v1.read_text())
    sides = dict(np.load(f_sides))
    prm = Params2.from_dict(json.loads(f_params.read_text()))
    e, off, dfn = entry_states(sides, prm.average_side)
    hold = base["meta"]["holdout"]
    keep = (e.season == hold).to_numpy().copy()
    fit = np.flatnonzero(~keep)
    keep[np.random.default_rng(0).choice(fit, min(fit_sample, len(fit)), replace=False)] = True

    s1 = Solver(Params.from_dict(base), "coach", "coach").solve()
    e["v1"] = s1.V[e.t, e.margin_start + M, 0, e.fs, e.fo]
    s2 = Solver2(prm, prm.average_side, prm.average_side, "coach", "coach").solve(keep_q=True)
    x = calibration.possessions()
    every = calibration.test(x, calibration.values_v2(x, s2), base["meta"]["holdout"])
    e["average"] = s2.V[e.t, 0, 0, e.margin_start + M, e.fs, e.fo, e.ts, e.to]
    w = e.season.map(base["meta"]["season_weights"])
    tr = e[e.season != hold]
    lookup = (tr.win * w[tr.index]).groupby(tr.margin_start).sum()
    lookup = lookup / w[tr.index].groupby(tr.margin_start).sum()
    e["lookup"] = e.margin_start.map(lookup)

    d = e[keep].copy()
    jobs = [(off[i], dfn[i], r.t, r.margin_start, r.fs, r.fo, r.ts, r.to) for i, r in zip(
        np.flatnonzero(keep), d.itertuples(), strict=True)]
    with pool(workers, _init, (str(f_params),)) as ex:
        d["v2"] = list(ex.map(_predict, jobs, chunksize=4))
    d.to_parquet(CACHE, index=False)
    e[["game_id", "season", "v1", "average"]].to_parquet(
        CACHE.with_name("validation2_average.parquet"), index=False)
    return report_numbers(d, e, hold, every)


def report_numbers(d: pd.DataFrame, e: pd.DataFrame, hold: str, every: dict) -> dict:
    out = {"holdout_season": hold, "every": every}
    for name, x in (("holdout", d[d.season == hold]), ("fit", d[d.season != hold])):
        out[name] = {"games": len(x), "actual": x.win.mean(), "lineups": x.has_lineups.mean(),
                     **{f"mean_{c}": x[c].mean() for c in ("v2", "average", "v1", "lookup")},
                     **{f"brier_{c}": brier(x[c], x.win) for c in ("v2", "average", "v1", "lookup")},
                     **{f"logloss_{c}": logloss(x[c], x.win) for c in ("v2", "average", "v1", "lookup")}}
    h = d[d.season == hold]
    rng = np.random.default_rng(0)
    gap = ((h.average - h.win) ** 2 - (h.v2 - h.win) ** 2).to_numpy()
    out["lineup_gain"] = (gap.mean(), *np.quantile(gap[rng.integers(0, len(gap), (4000, len(gap)))].mean(1),
                                                   [0.025, 0.975]))
    rows = []
    for m, x in h.groupby("margin_start"):
        lo, hi = wilson(x.win.sum(), len(x))
        rows.append({"margin": int(m), "games": len(x), "actual": x.win.mean(), "ci_lo": lo, "ci_hi": hi,
                     "v2": x.v2.mean(), "v1": x.v1.mean(), "inside_ci": lo <= x.v2.mean() <= hi})
    out["by_margin"] = pd.DataFrame(rows)
    # calibration over predicted probability, all games solved
    b = pd.cut(d.v2, np.linspace(0, 1, 11), include_lowest=True)
    cal = d.groupby(b, observed=True).agg(games=("win", "size"), predicted=("v2", "mean"),
                                          actual=("win", "mean"),
                                          wins=("win", "sum")).reset_index(drop=True)
    cal[["ci_lo", "ci_hi"]] = [wilson(r.wins, r.games) for r in cal.itertuples()]
    out["calibration"] = cal
    hm = out["holdout"]
    out["v1_gap"] = (float((e.average - e.v1).mean()), float((e.average - e.v1).abs().mean()))
    out["checks"] = {
        "Mean win rate within 2 percentage points": abs(hm["mean_v2"] - hm["actual"]) <= 0.02,
        "Brier score no worse than the lookup baseline (+0.005)":
            hm["brier_v2"] <= hm["brier_lookup"] + 0.005,
        "At least 80% of margin rows inside the 95% interval": out["by_margin"].inside_ci.mean() >= 0.8,
        "With average lineups, agrees with v1 within 1 point on average": out["v1_gap"][1] < 0.01,
        **every["checks"],
    }
    out["passed"] = all(out["checks"].values())
    return out


def write_report(r: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from clutch.eval import style
    style.apply(plt)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    d = r["by_margin"]
    ax[0].fill_between(d.margin, d.ci_lo, d.ci_hi, color=style.BLUE_LIGHT, lw=0, label="actual, 95% interval")
    ax[0].plot(d.margin, d.actual, "o", color=style.SERIES[0], ms=5, label="actual")
    ax[0].plot(d.margin, d.v2, "-", color=style.SERIES[1], label="simulator v2, real lineups")
    ax[0].set(xlabel="margin for the team with the ball", ylabel="win probability",
              title=f"Held-out season ({r['holdout_season']})")
    ax[0].legend(loc="upper left", fontsize=8, frameon=False)
    c = r["calibration"]
    ax[1].plot([0, 1], [0, 1], color="#999999", lw=1)
    ax[1].errorbar(c.predicted, c.actual, yerr=[c.actual - c.ci_lo, c.ci_hi - c.actual], fmt="o",
                   color=style.SERIES[0], ms=5, lw=1.2)
    ax[1].set(xlabel="predicted win probability", ylabel="share of games won",
              title=f"Calibration ({int(c.games.sum()):,} games, fit and held out)")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "figures" / "validation2_calibration.png", dpi=150)
    plt.close(fig)

    h, f = r["holdout"], r["fit"]

    def row(name: str, k: str) -> str:
        return (f"| {name} | {h['mean_' + k]:.3f} | {100 * (h['mean_' + k] - h['actual']):+.1f} pp | "
                f"{h['brier_' + k]:.4f} | {h['logloss_' + k]:.4f} | {f['brier_' + k]:.4f} |")
    g = [1000 * x for x in r["lineup_gain"]]
    lines = [
        "# Simulator v2 validation (week 5)", "", f"**Result: {'PASS' if r['passed'] else 'FAIL'}**", "",
        "Same test as v1 (results/VALIDATION.md): the first possession inside the last 2:00 of the 4th "
        "quarter with the score within 6, both teams following the empirical coach policy, predicted win "
        "probability against who won. v2 plays each game with the ten players actually on the floor. "
        f"{h['games']} held-out games ({r['holdout_season']}; {h['actual']:.3f} won by the team with the "
        f"ball) and a random {f['games']} of the games it was fit on. Lineups were recovered for "
        f"{h['lineups']:.1%} of held-out games; the rest use league-average players.", "",
        "| Prediction | Mean | Off by | Brier, held out | Log loss, held out | Brier, fit games |",
        "|---|---|---|---|---|---|",
        row("Simulator v2, real lineups", "v2"), row("Simulator v2, average lineups", "average"),
        row("Simulator v1", "v1"), row("Historical lookup by margin", "lookup"), "", "Checks:", "",
        *[f"- {'✅' if ok else '❌'} {k}" for k, ok in r["checks"].items()], "",
        f"With average lineups, v2 is {100 * r['v1_gap'][0]:+.2f} points from v1 on average over all real "
        f"entry states ({100 * r['v1_gap'][1]:.2f} in absolute value), although it models possessions "
        "differently.", "",
        f"Knowing the lineups changes the held-out Brier score by {-g[0]:+.1f} thousandths (95% interval "
        f"{-g[2]:+.1f} to {-g[1]:+.1f}; negative is better).", "",
        "![calibration](figures/validation2_calibration.png)", "",
        f"## By margin ({r['holdout_season']})", "", r["by_margin"].round(3).to_markdown(index=False), "",
        *calibration.report(r["every"], r["holdout_season"])]
    (RESULTS / "VALIDATION_V2.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m clutch.eval.validate2")
    ap.add_argument("--fit-sample", type=int, default=800, help="games from the fit seasons to solve as well")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    r = run(args.fit_sample, args.workers)
    write_report(r)
    print("PASS" if r["passed"] else "FAIL", r["checks"])
    for k in ("holdout", "fit"):
        print(k, {a: round(float(b), 4) for a, b in r[k].items()})
    print("v1 gap", r["v1_gap"], "lineup gain", r["lineup_gain"])
    print(r["by_margin"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
