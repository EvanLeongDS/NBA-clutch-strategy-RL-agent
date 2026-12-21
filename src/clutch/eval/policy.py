"""The exact optimal policy: maps and key situations.

    python -m clutch.eval.policy     # writes results/POLICY.md + results/figures/optimal_policy.png

The agent plays optimally; the opponent follows the empirical coach policy. The
"coach" column is the same team following the coach policy itself, so the gap
is what better decisions from that moment on are worth.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from clutch import config
from clutch.eval import style
from clutch.sim import params as sim_params
from clutch.sim.model import DEF_ACTIONS, OFF_ACTIONS, M, Params, Solver, T

log = logging.getLogger(__name__)
RESULTS = config.REPO_ROOT / "results"
SHOW_M = 6
FADE_GAP = 0.0025   # options within 0.25 pp are drawn faded

# (label, seconds left, agent margin, agent has ball, agent ftg, opponent ftg)
SITUATIONS = [
    ("Tied, ball, 20 s", 20, 0, True, 0, 0),
    ("Tied, ball, 40 s", 40, 0, True, 0, 0),
    ("Up 1, ball, 40 s", 40, 1, True, 0, 0),
    ("Up 3, ball, 30 s", 30, 3, True, 0, 0),
    ("Down 1, ball, 15 s", 15, -1, True, 0, 0),
    ("Down 2, ball, 30 s", 30, -2, True, 0, 0),
    ("Down 2, ball, 8 s", 8, -2, True, 0, 0),
    ("Down 3, ball, 30 s", 30, -3, True, 0, 0),
    ("Down 3, ball, 8 s", 8, -3, True, 0, 0),
    ("Down 5, ball, 40 s", 40, -5, True, 0, 0),
    ("Up 3, defense, 10 s", 10, 3, False, 0, 0),
    ("Up 3, defense, 5 s", 5, 3, False, 0, 0),
    ("Up 2, defense, 10 s", 10, 2, False, 0, 0),
    ("Down 1, defense, 30 s", 30, -1, False, 0, 0),
    ("Down 2, defense, 30 s", 30, -2, False, 0, 0),
    ("Down 3, defense, 40 s", 40, -3, False, 0, 0),
    ("Down 4, defense, 40 s", 40, -4, False, 0, 0),
    ("Down 6, defense, 60 s", 60, -6, False, 0, 0),
    ("Tied, defense, 12 s, foul to give", 12, 0, False, 1, 0),
]


def situation_table(params: Params, opt: Solver, coach: Solver) -> list[dict]:
    rows = []
    for label, t, m, ball, fs, fo in SITUATIONS:
        best, q = opt.best_action(t, m, ball, fs, fo)
        mi = int(np.clip(m, -M, M)) + M
        if ball:
            mix = params.policy_off[t, mi]
            coach_mix = {a: float(p) for a, p in zip(OFF_ACTIONS, mix, strict=True) if p >= 0.05}
        else:
            pf = float(params.policy_def[t, int(np.clip(-m, -M, M)) + M, fs])
            coach_mix = {"foul": pf, "defend": 1 - pf}
        rows.append({
            "situation": label, "best": best,
            "q": {a: float(v) for a, v in q.items() if not np.isnan(v)},
            "coach_mix": coach_mix,
            "v_opt": opt.value(t, m, ball, fs, fo), "v_coach": coach.value(t, m, ball, fs, fo),
        })
    return rows


def _maps(opt: Solver):
    """Best action and its margin over the runner-up, for t = 1..T and |m| <= SHOW_M."""
    ms = slice(M - SHOW_M, M + SHOW_M + 1)
    out = {}
    for fs, fo in ((0, 0), (0, 1)):
        q = opt.Q_off[1:, :, ms, 0, fs, fo]                     # [t, a, m]
        qm = np.where(np.isnan(q), -np.inf, q)
        s = np.sort(qm, axis=1)
        out[("off", fo)] = (qm.argmax(1), s[:, -1] - s[:, -2])
    for fs in (0, 1):
        qd, qf = opt.Q_defend[1:, ms, 1, fs, 0], opt.Q_foul[1:, ms, 1, fs, 0]
        out[("def", fs)] = ((qf > qd).astype(int), np.abs(qf - qd))
    return out


def _plot(opt: Solver, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Patch

    style.apply(plt)
    blue, orange, aqua = (np.array(to_rgb(c)) for c in style.SERIES[:3])
    off_rgb = [blue, orange, blue, orange, aqua]            # shoot2, shoot3, hold2, hold3, run_out
    def_rgb = [np.array(to_rgb(style.NEUTRAL)), blue]       # defend, foul
    maps = _maps(opt)
    t_edges = np.arange(0.5, T + 1.5)
    m_edges = np.arange(-SHOW_M - 0.5, SHOW_M + 1.5)

    fig = plt.figure(figsize=(12, 7.8), layout="constrained")
    rows = fig.subfigures(2, 1, hspace=0.04)
    axes = np.array([r.subplots(1, 2, sharey=True) for r in rows])
    for ax in axes.ravel()[1:]:
        ax.sharex(axes[0, 0])
    panels = [
        (axes[0, 0], ("off", 0), off_rgb, "(a) Agent has the ball"),
        (axes[0, 1], ("off", 1), off_rgb, "(b) Agent has the ball, opponent has a foul to give"),
        (axes[1, 0], ("def", 0), def_rgb, "(c) Agent on defense, no foul to give"),
        (axes[1, 1], ("def", 1), def_rgb, "(d) Agent on defense, has a foul to give"),
    ]
    for ax, key, rgbs, title in panels:
        best, gap = maps[key]
        img = np.stack([rgbs[a] for a in best.ravel()]).reshape(*best.shape, 3)   # [t, m, 3]
        faded = gap < FADE_GAP
        img[faded] = 0.35 * img[faded] + 0.65
        ax.imshow(img.transpose(1, 0, 2), origin="lower", aspect="auto", interpolation="nearest",
                  extent=[t_edges[0], t_edges[-1], m_edges[0], m_edges[-1]])
        if key[0] == "off":
            hold = np.isin(best, (2, 3)).astype(float)
            coll = ax.pcolor(t_edges, m_edges, np.ma.masked_where(hold.T == 0, hold.T))
            coll.set_facecolor("none")
            coll.set_edgecolor("white")
            coll.set_linewidth(0)
            coll.set_hatch("////")
        ax.axvline(23.5, color=style.TEXT_2, lw=0.8, ls=":")
        ax.set_title(title, loc="left")
        ax.set_yticks(range(-SHOW_M, SHOW_M + 1, 2))
    for ax in axes[1]:
        ax.set_xlabel("seconds left")
    for ax in axes[:, 0]:
        ax.set_ylabel("agent's margin")
    axes[0, 0].invert_xaxis()   # shared: time runs out to the right
    axes[0, 0].text(23, SHOW_M + 0.2, "shot clock off", fontsize=7, color=style.TEXT_2, va="bottom")
    fade = Patch(facecolor=(0.35 * blue + 0.65), label=f"faded: options within {FADE_GAP:.2%}")
    off_handles = [Patch(facecolor=style.SERIES[0], label="shoot 2"),
                   Patch(facecolor=style.SERIES[1], label="shoot 3"),
                   Patch(facecolor=style.SERIES[0], hatch="////", edgecolor="white", label="hold, then 2"),
                   Patch(facecolor=style.SERIES[1], hatch="////", edgecolor="white", label="hold, then 3"),
                   Patch(facecolor=style.SERIES[2], label="run out the clock"), fade]
    def_handles = [Patch(facecolor=style.SERIES[0], label="intentional foul"),
                   Patch(facecolor=style.NEUTRAL, label="defend"), fade]
    for sub, handles in ((rows[0], off_handles), (rows[1], def_handles)):
        sub.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _fmt_mix(d: dict) -> str:
    return ", ".join(f"{k} {v:.0%}" for k, v in sorted(d.items(), key=lambda kv: -kv[1]))


def write_report(rows: list[dict], params_dict: dict, fig: Path) -> Path:
    meta = params_dict["meta"]
    lines = [
        "# The optimal policy",
        "",
        "Exact backward induction over every state in the last two minutes (time, margin, "
        "possession, fouls to give). The agent picks the action with the highest win probability; "
        "the opponent follows the coach policy estimated from "
        f"{meta['fit_seasons'][0]} to {meta['fit_seasons'][-1]}.",
        "",
        f"![optimal policy](figures/{fig.name})",
        "",
        "Panels (a) and (b) show the agent's choice when it has the ball and the defense doesn't "
        "foul; (c) and (d) show whether it should foul when the opponent has the ball. Faded cells "
        "are near-ties, where the choice matters little.",
        "",
        "## Key situations",
        "",
        "Win probability for the agent if it plays optimally from here, against the same team "
        "following the coach policy from here.",
        "",
        "| Situation | Optimal | Win % (optimal) | Win % (coach) | Gain | Action values | Coaches did |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        qs = ", ".join(f"{a} {v:.3f}" for a, v in sorted(r["q"].items(), key=lambda kv: -kv[1]))
        lines.append(f"| {r['situation']} | **{r['best']}** | {r['v_opt']:.1%} | {r['v_coach']:.1%} | "
                     f"{100 * (r['v_opt'] - r['v_coach']):+.1f} pp | {qs} | {_fmt_mix(r['coach_mix'])} |")
    lines += [
        "",
        "Action values are win probabilities if the agent takes that action now and plays optimally "
        f"afterward. Offensive actions are {', '.join(OFF_ACTIONS)}; defensive actions are "
        f"{', '.join(DEF_ACTIONS)}. \"Coaches did\" is the smoothed empirical mix at that time and "
        "margin (actions under 5% omitted).",
        "",
    ]
    path = RESULTS / "POLICY.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m clutch.eval.policy")
    ap.add_argument("--params", default=str(sim_params.PARAMS_PATH))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    pdict = sim_params.load(Path(args.params))
    params = Params.from_dict(pdict)
    opt = Solver(params, "optimal", "optimal").solve()
    coach = Solver(params, "coach", "coach").solve()
    fig = RESULTS / "figures" / "optimal_policy.png"
    _plot(opt, fig)
    path = write_report(situation_table(params, opt, coach), pdict, fig)
    log.info("wrote %s", path)


if __name__ == "__main__":
    main()
