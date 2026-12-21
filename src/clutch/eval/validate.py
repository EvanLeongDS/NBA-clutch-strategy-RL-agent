"""Validation gate: does the simulator reproduce real outcomes?

For every real game, take the first possession that starts inside the last 2:00
of the 4th quarter with the score within 6. Evaluate that state (time, margin,
fouls to give) with BOTH teams following the empirical coach policy, and compare
the predicted win probability for the team with the ball with what happened.

The possession already in progress at 2:00 is not used: possessions that straddle
a fixed moment are biased toward long ones, which end in poor late-clock shots,
so treating that team as starting a fresh possession overrates it.

    python -m clutch.eval.validate     # writes results/VALIDATION.md + a figure

Pass criteria on the held-out season (never used for fitting):
  - mean predicted win rate within 2 percentage points of the actual rate
  - Brier score no worse than a historical lookup baseline (+0.005)
  - at least 80% of margin rows inside the actual rate's 95% interval
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from clutch import config
from clutch.db import connect
from clutch.eval import style
from clutch.sim import params as sim_params
from clutch.sim.model import M, Params, Solver

log = logging.getLogger(__name__)
RESULTS = config.REPO_ROOT / "results"


def entry_states() -> pd.DataFrame:
    with connect() as conn:
        es = pd.read_sql(
            """WITH first_in AS (
                   SELECT DISTINCT ON (p.game_id) p.game_id, p.start_clock, p.margin_start,
                          p.offense_is_home, p.ftg_off_start, p.ftg_def_start
                   FROM staging.possessions p
                   WHERE p.period = 4 AND p.start_clock <= 120 AND NOT p.inferred_start
                   ORDER BY p.game_id, p.poss_num)
               SELECT g.season, g.season_type, f.start_clock,
                      f.margin_start AS margin_offense,
                      least(f.ftg_off_start, 1) AS ftg_offense,
                      least(f.ftg_def_start, 1) AS ftg_defense,
                      (CASE WHEN f.offense_is_home THEN g.home_pts > g.away_pts
                            ELSE g.away_pts > g.home_pts END)::int AS win
               FROM first_in f
               JOIN raw.games g USING (game_id)
               JOIN staging.game_quality q USING (game_id)
               WHERE q.dq_ok AND NOT q.bubble AND abs(f.margin_start) <= 6""", conn)
    es["t"] = np.clip(np.floor(es.start_clock), 1, 120).astype(int)
    return es


def wilson(k: float, n: float, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def brier(p, y) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def logloss(p, y) -> float:
    p = np.clip(np.asarray(p), 1e-6, 1 - 1e-6)
    y = np.asarray(y)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def run(params_dict: dict) -> dict:
    meta = params_dict["meta"]
    holdout, fit = meta["holdout"], meta["fit_seasons"]
    solver = Solver(Params.from_dict(params_dict), off_rule="coach", def_rule="coach").solve()

    es = entry_states()
    es["pred"] = solver.V[es.t, es.margin_offense.clip(-M, M) + M, 0, es.ftg_offense, es.ftg_defense]

    # baseline: historical win rate by margin in the fitting seasons (season-weighted)
    tr = es[es.season.isin(fit)].copy()
    tr["w"] = tr.season.map(meta["season_weights"])
    lookup = tr.groupby("margin_offense").apply(lambda d: np.average(d.win, weights=d.w),
                                                include_groups=False)
    es["baseline"] = es.margin_offense.map(lookup)

    out = {"holdout_season": holdout}
    for name, d in [("holdout", es[es.season == holdout]), ("fit", es[es.season.isin(fit)])]:
        out[name] = {
            "games": len(d),
            "actual": float(d.win.mean()), "predicted": float(d.pred.mean()),
            "diff_pp": 100 * float(d.pred.mean() - d.win.mean()),
            "brier": brier(d.pred, d.win), "brier_baseline": brier(d.baseline, d.win),
            "logloss": logloss(d.pred, d.win), "logloss_baseline": logloss(d.baseline, d.win),
        }

    h = es[es.season == holdout]
    rows = []
    for m, d in h.groupby("margin_offense"):
        lo, hi = wilson(d.win.sum(), len(d))
        rows.append({"margin": int(m), "games": len(d), "actual": d.win.mean(),
                     "ci_lo": lo, "ci_hi": hi, "predicted": d.pred.mean(),
                     "baseline": d.baseline.mean(), "inside_ci": lo <= d.pred.mean() <= hi})
    by_margin = pd.DataFrame(rows)

    # pooled over all seasons, for a tighter look at calibration
    rows = []
    for m, d in es.groupby("margin_offense"):
        lo, hi = wilson(d.win.sum(), len(d))
        rows.append({"margin": int(m), "games": len(d), "actual": d.win.mean(), "ci_lo": lo,
                     "ci_hi": hi, "predicted": d.pred.mean(), "inside_ci": lo <= d.pred.mean() <= hi})
    pooled = pd.DataFrame(rows)

    hm = out["holdout"]
    out["checks"] = {
        "mean_within_2pp": abs(hm["diff_pp"]) <= 2.0,
        "brier_vs_baseline": hm["brier"] <= hm["brier_baseline"] + 0.005,
        "margin_rows_in_ci": float(by_margin.inside_ci.mean()) >= 0.80,
    }
    out["passed"] = all(out["checks"].values())
    out["by_margin"], out["pooled"] = by_margin, pooled
    out["solver"] = solver
    return out


def _plot(res: dict, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style.apply(plt)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, key, title in [(axes[0], "by_margin", f"Held-out season ({res['holdout_season']})"),
                           (axes[1], "pooled", "All seasons (fit + holdout)")]:
        d = res[key]
        ax.fill_between(d.margin, d.ci_lo, d.ci_hi, color=style.BLUE_LIGHT, lw=0,
                        label="actual, 95% interval")
        ax.plot(d.margin, d.actual, "o", color=style.SERIES[0], ms=5, label="actual")
        ax.plot(d.margin, d.predicted, "-", color=style.SERIES[1], label="simulator (coach policy)")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("margin for the team with the ball (first possession inside 2:00)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("win probability")
    axes[0].legend(loc="upper left", fontsize=8, frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_report(res: dict, params_dict: dict) -> None:
    fig = RESULTS / "figures" / "validation_calibration.png"
    _plot(res, fig)
    h, f = res["holdout"], res["fit"]
    meta = params_dict["meta"]
    screen = pd.DataFrame(meta["game_screen"]).drop(columns="w", errors="ignore")
    lines = [
        "# Simulator validation",
        "",
        f"**Result: {'PASS' if res['passed'] else 'FAIL'}**",
        "",
        "For every real game, the first possession that starts inside the last 2:00 of the 4th "
        "quarter with the score within 6 is replayed in the simulator from its actual clock, "
        "margin and fouls to give, with both teams following the empirical coach policy. The "
        "predicted win probability for the team with the ball is compared with what actually "
        f"happened. The {res['holdout_season']} season was held out of fitting.",
        "",
        "| | Held out | Fit seasons |",
        "|---|---|---|",
        f"| Games | {h['games']:,} | {f['games']:,} |",
        f"| Actual win rate (team with the ball) | {h['actual']:.3f} | {f['actual']:.3f} |",
        f"| Simulator win rate | {h['predicted']:.3f} | {f['predicted']:.3f} |",
        f"| Difference | {h['diff_pp']:+.1f} pp | {f['diff_pp']:+.1f} pp |",
        f"| Brier score: simulator | {h['brier']:.4f} | {f['brier']:.4f} |",
        f"| Brier score: historical lookup | {h['brier_baseline']:.4f} | {f['brier_baseline']:.4f} |",
        f"| Log loss: simulator / lookup | {h['logloss']:.4f} / {h['logloss_baseline']:.4f} | "
        f"{f['logloss']:.4f} / {f['logloss_baseline']:.4f} |",
        "",
        "Checks on the held-out season:",
        "",
    ]
    labels = {"mean_within_2pp": "Mean win rate within 2 percentage points",
              "brier_vs_baseline": "Brier score no worse than the lookup baseline (+0.005)",
              "margin_rows_in_ci": "At least 80% of margin rows inside the 95% interval"}
    lines += [f"- {'✅' if ok else '❌'} {labels[k]}" for k, ok in res["checks"].items()]
    lines += ["", "![calibration](figures/validation_calibration.png)", "",
              f"## By margin ({res['holdout_season']})", "",
              res["by_margin"].round(3).to_markdown(index=False), "",
              "## Fitting data", "",
              f"Seasons {meta['fit_seasons'][0]} to {meta['fit_seasons'][-1]}, weighted by recency "
              f"(half-life {meta['half_life']} seasons): "
              + ", ".join(f"{s} {w:.2f}" for s, w in meta["season_weights"].items()) + ".", "",
              "Games screened out before fitting:", "",
              screen.to_markdown(index=False), ""]
    (RESULTS / "VALIDATION.md").write_text("\n".join(lines), encoding="utf-8")
    log.info("wrote %s", RESULTS / "VALIDATION.md")


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m clutch.eval.validate")
    ap.add_argument("--params", default=str(sim_params.PARAMS_PATH))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from pathlib import Path
    pdict = sim_params.load(Path(args.params))
    res = run(pdict)
    write_report(res, pdict)
    h = res["holdout"]
    print(f"{'PASS' if res['passed'] else 'FAIL'}: holdout actual {h['actual']:.3f} vs simulator "
          f"{h['predicted']:.3f} ({h['diff_pp']:+.1f} pp); Brier {h['brier']:.4f} vs lookup "
          f"{h['brier_baseline']:.4f}; checks {res['checks']}")


if __name__ == "__main__":
    main()
