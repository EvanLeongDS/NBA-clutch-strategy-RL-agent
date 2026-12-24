"""Train tabular Q-learning on the simulator and compare it with the exact solution.

    python -m clutch.agents                      # 30M episodes, about 70 minutes
    python -m clutch.agents --episodes 200000    # quick look

Writes results/QLEARNING.md, results/qlearning_curve.json, two figures, and the
learned table to data/processed/qlearning_q.npz.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np

from clutch import config
from clutch.agents.qlearning import QLearner, dp_q_table
from clutch.eval import style
from clutch.sim import params as sim_params
from clutch.sim.model import M, Params, Solver, T

log = logging.getLogger(__name__)
RESULTS = config.REPO_ROOT / "results"
SHOW_M = 6   # margins reported: -6..6


def checkpoint_schedule(episodes: int, first: int = 10_000, n: int = 16) -> list[int]:
    pts = np.unique(np.rint(np.geomspace(min(first, episodes), episodes, n)).astype(int))
    return [int(x) for x in pts]


def _region(a: np.ndarray) -> np.ndarray:
    """t = 1..120, margins -SHOW_M..SHOW_M."""
    return a[1:T + 1, M - SHOW_M:M + SHOW_M + 1]


def agreement_by_visits(Q: np.ndarray, Qstar: np.ndarray, N: np.ndarray, min_gap=0.01) -> list[dict]:
    """Policy agreement on clear decisions, bucketed by how often the state was visited."""
    q, qs, n = _region(Q), _region(Qstar), _region(N).sum(-1)
    legal = ~np.isnan(qs)
    qs_m = np.where(legal, qs, -np.inf)
    agree = np.where(legal, q, -np.inf).argmax(-1) == qs_m.argmax(-1)
    srt = np.sort(qs_m, -1)
    clear = (srt[..., -1] - srt[..., -2]) >= min_gap
    rows = []
    edges = [0, 1, 100, 1_000, 10_000, np.inf]
    labels = ["never", "1-99", "100-999", "1k-10k", "10k+"]
    for lo, hi, lab in zip(edges[:-1], edges[1:], labels, strict=True):
        sel = clear & (n >= lo) & (n < hi)
        rows.append({"visits": lab, "states": int(sel.sum()),
                     "agreement": float(agree[sel].mean()) if sel.any() else float("nan")})
    return rows


def _plots(curve: list[dict], Q, Qstar, N, fig_dir: Path) -> tuple[Path, Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    style.apply(plt)
    fig_dir.mkdir(parents=True, exist_ok=True)
    ep = [c["episodes"] for c in curve]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    a1.plot(ep, [c["agreement_clear"] for c in curve], "-o", color=style.SERIES[0],
            label="clear decisions (gap ≥ 1 pp)")
    a1.plot(ep, [c["agreement_all"] for c in curve], "-o", color=style.SERIES[1], label="all decisions")
    a1.set(xscale="log", ylim=(0, 1.02), xlabel="training episodes", ylabel="agreement with exact policy",
           title="(a) Policy agreement")
    a1.legend(fontsize=8, frameon=False, loc="lower right")
    a2.plot(ep, [c["q_max_err"] for c in curve], "-o", color=style.SERIES[0], label="max |Q − Q*|")
    a2.plot(ep, [c["q_p99_err"] for c in curve], "-o", color=style.SERIES[1], label="99th pct |Q − Q*|")
    a2.plot(ep, [c["q_mae"] for c in curve], "-o", color=style.SERIES[2], label="mean |Q − Q*|")
    a2.plot(ep, [c["regret_mean"] for c in curve], "-o", color=style.SERIES[3],
            label="mean regret of greedy action")
    a2.set(xscale="log", yscale="log", xlabel="training episodes", ylabel="win probability",
           title="(b) Error against the exact solution")
    a2.legend(fontsize=8, frameon=False, loc="lower left")
    for ax in (a1, a2):
        ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    conv = fig_dir / "qlearning_convergence.png"
    fig.savefig(conv, dpi=150)
    plt.close(fig)

    # visit counts and disagreement, t on x (time running out to the right), margin on y
    n = _region(N).sum(-1)                         # [t, m, p, fs, fo]
    q, qs = _region(Q), _region(Qstar)
    legal = ~np.isnan(qs)
    qs_m = np.where(legal, qs, -np.inf)
    srt = np.sort(qs_m, -1)
    clear = (srt[..., -1] - srt[..., -2]) >= 0.01
    wrong = (np.where(legal, q, -np.inf).argmax(-1) != qs_m.argmax(-1)) & clear
    extent = [0.5, T + 0.5, -SHOW_M - 0.5, SHOW_M + 0.5]   # column 0 is t = 1
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, pp, title in [(axes[0], 0, "Visits: agent on offense"), (axes[1], 1, "Visits: agent on defense")]:
        img = n[:, :, pp].sum((-1, -2)).T + 1
        im = ax.imshow(img, aspect="auto", origin="lower", extent=extent,
                       cmap=style.cmap(style.SEQ_BLUE, "seq_blue"),
                       norm=LogNorm(vmin=1, vmax=img.max()))
        ax.set(title=title, xlabel="seconds left")
        fig.colorbar(im, ax=ax, label="visits + 1")
    share = wrong.sum((2, 3, 4)) / np.maximum(clear.sum((2, 3, 4)), 1)
    im = axes[2].imshow(share.T, aspect="auto", origin="lower", extent=extent,
                         cmap=style.cmap(style.SEQ_ORANGE, "seq_orange"), vmin=0, vmax=1)
    axes[2].set(title="Share of clear decisions still wrong", xlabel="seconds left")
    fig.colorbar(im, ax=axes[2])
    axes[0].set_ylabel("agent's margin")
    for ax in axes:
        ax.invert_xaxis()   # time runs out to the right
    fig.tight_layout()
    vis = fig_dir / "qlearning_visits.png"
    fig.savefig(vis, dpi=150)
    plt.close(fig)
    return conv, vis


def wrong_decisions(Q: np.ndarray, Qstar: np.ndarray, V: np.ndarray, min_gap=0.01) -> dict:
    """Where the clear decisions Q-learning still gets wrong sit, and how close they are."""
    q, qs = _region(Q), _region(Qstar)
    legal = ~np.isnan(qs)
    qs_m = np.where(legal, qs, -np.inf)
    srt = np.sort(qs_m, -1)
    gap = srt[..., -1] - srt[..., -2]
    clear = gap >= min_gap
    wrong = (np.where(legal, q, -np.inf).argmax(-1) != qs_m.argmax(-1)) & clear
    margin = np.broadcast_to(np.arange(-SHOW_M, SHOW_M + 1)[None, :, None, None, None], wrong.shape)
    v = np.broadcast_to(_region(V), wrong.shape)
    return {
        "n_wrong": int(wrong.sum()), "n_clear": int(clear.sum()),
        "close_share": float((np.abs(margin[wrong]) <= 2).mean()) if wrong.any() else float("nan"),
        "gap_wrong": float(np.median(gap[wrong])) if wrong.any() else float("nan"),
        "gap_right": float(np.median(gap[clear & ~wrong])),
        "v_wrong": float(v[wrong].mean()) if wrong.any() else float("nan"),
    }


def write_report(curve, by_visits, args, seconds: float, wrong: dict, solve_seconds: float) -> Path:
    last = curve[-1]
    lines = [
        "# Q-learning vs. the exact solution",
        "",
        "A tabular Q-learning agent plays simulated end-of-game situations against the empirical "
        "coach policy. It never sees the model's equations, only sampled outcomes. Its greedy policy "
        "and values are compared with the exact backward-induction answer for every state with "
        f"1–120 seconds left and the margin within {SHOW_M}.",
        "",
        f"- Episodes: {args.episodes:,} ({seconds / 60:.1f} minutes, seed {args.seed})",
        "- Exploring starts: random time (1–120 s), margin (−8..8), possession, fouls to give, "
        "and a random first action",
        f"- ε-greedy, ε from 1.0 to 0.05 over the first 80% of episodes; step size 1/N^{args.alpha_pow}",
        "",
        "| Metric | Final |",
        "|---|---|",
        f"| Policy agreement, clear decisions (best action ≥ 1 pp better) | {last['agreement_clear']:.1%} |",
        f"| Policy agreement, all decisions | {last['agreement_all']:.1%} |",
        f"| Share of decisions that are clear | {last['clear_share']:.1%} |",
        f"| Mean regret of the greedy action | {last['regret_mean']:.4f} |",
        f"| Worst-case regret of the greedy action | {last['regret_max']:.3f} |",
        f"| Mean \\|V − V*\\| | {last['value_mae']:.4f} |",
        f"| Mean \\|Q − Q*\\| | {last['q_mae']:.4f} |",
        f"| 99th percentile \\|Q − Q*\\| | {last['q_p99_err']:.3f} |",
        f"| Max \\|Q − Q*\\| | {last['q_max_err']:.3f} |",
        "",
        "Regret is the win probability lost by taking Q-learning's choice once and then playing "
        "optimally, so it measures how much the remaining errors matter.",
        "",
        "![convergence](figures/qlearning_convergence.png)",
        "",
        "## Where it is still wrong",
        "",
        "Agreement on clear decisions, by how often the agent visited the state:",
        "",
        "| Visits | States | Agreement |",
        "|---|---|---|",
    ]
    lines += [f"| {r['visits']} | {r['states']:,} | "
              + ("–" if np.isnan(r["agreement"]) else f"{r['agreement']:.1%}") + " |" for r in by_visits]
    lines += [
        "",
        "![visits](figures/qlearning_visits.png)",
        "",
        f"{wrong['n_wrong']:,} of {wrong['n_clear']:,} clear decisions are still wrong. "
        f"{wrong['close_share']:.0%} of them are in close games (margin within 2), where the outcome "
        f"is nearest a coin flip (mean win probability {wrong['v_wrong']:.2f}), so each simulated "
        "game is the noisiest possible sample. They are also closer calls: the best action's edge is "
        f"a median {100 * wrong['gap_wrong']:.1f} pp, against {100 * wrong['gap_right']:.1f} pp for the "
        "decisions it gets right. Agreement rises with visits, so more episodes keep helping, slowly.",
        "",
        f"The exact solver computes the whole table in {solve_seconds:.2f} seconds; Q-learning needed "
        f"{seconds / 60:.0f} minutes of simulated games to get within this distance of it. With a "
        "model this small, solving it exactly is the right tool, and it is the reference policy for "
        "Phase 1. Phase 2's richer state (players, lineups, shot locations) cannot be enumerated, "
        "and that is where a learned value function is needed.",
        "",
        "## Learning curve",
        "",
        "| Episodes | Agreement (clear) | Agreement (all) | Mean regret "
        "| Mean \\|Q − Q*\\| | Max \\|Q − Q*\\| |",
        "|---|---|---|---|---|---|",
    ]
    lines += [f"| {c['episodes']:,} | {c['agreement_clear']:.3f} | {c['agreement_all']:.3f} | "
              f"{c['regret_mean']:.4f} | {c['q_mae']:.4f} | {c['q_max_err']:.3f} |" for c in curve]
    path = RESULTS / "QLEARNING.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m clutch.agents")
    ap.add_argument("--params", default=str(sim_params.PARAMS_PATH))
    ap.add_argument("--episodes", type=int, default=30_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alpha-pow", type=float, default=0.6)
    ap.add_argument("--report-only", action="store_true",
                    help="rebuild the report and figures from the last saved run")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    params = Params.from_dict(sim_params.load(Path(args.params)))
    t0 = time.time()
    solver = Solver(params, "optimal", "optimal").solve()
    solve_seconds = time.time() - t0
    qstar = dp_q_table(solver)
    curve_path, table_path = RESULTS / "qlearning_curve.json", config.PROCESSED_DIR / "qlearning_q.npz"
    if args.report_only:
        curve = json.loads(curve_path.read_text(encoding="utf-8"))
        saved = np.load(table_path)
        Q, N = saved["Q"], saved["N"]
        args.episodes = curve[-1]["episodes"]
    else:
        agent = QLearner(params, seed=args.seed)
        log.info("training %s episodes", f"{args.episodes:,}")
        curve = agent.train(args.episodes, alpha_pow=args.alpha_pow,
                            checkpoints=checkpoint_schedule(args.episodes), qstar=qstar,
                            log=lambda msg: log.info(msg.strip()))
        Q, N = agent.q_array(), agent.visits()
        RESULTS.mkdir(exist_ok=True)
        curve_path.write_text(json.dumps(curve, indent=1), encoding="utf-8")
        np.savez_compressed(table_path, Q=Q, N=N)
    by_visits = agreement_by_visits(Q, qstar, N)
    _plots(curve, Q, qstar, N, RESULTS / "figures")
    path = write_report(curve, by_visits, args, curve[-1]["seconds"],
                        wrong_decisions(Q, qstar, solver.V),
                        solve_seconds)
    log.info("wrote %s", path)
    last = curve[-1]
    print(f"agreement(clear) {last['agreement_clear']:.3f}, mean regret {last['regret_mean']:.4f}, "
          f"mean |Q-Q*| {last['q_mae']:.4f}")


if __name__ == "__main__":
    main()
