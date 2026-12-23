"""Tables and figures for the week 7 evaluation (python -m clutch.eval.compare2 report)."""

from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

from clutch import config
from clutch.eval import style
from clutch.eval.compare import GAMES
from clutch.eval.compare2 import M_KEEP, OUT, POLICIES, SENS, T_KEEP, gains
from clutch.sim.matchup import IX
from clutch.sim.model2 import DEF2, OFF2

RESULTS = config.REPO_ROOT / "results"
FIGS = RESULTS / "figures"
THREE = np.array([a.endswith("3") for a in OFF2])
TWO = np.array([a.endswith("2") or a in ("rim", "mid") for a in OFF2])
# (label, seconds, margin, we have the ball, options compared: (name, actions), (name, actions))
CHOICES = [
    ("Up 3, defending, 5 s: foul or defend", 5, 3, False, ("foul", (1, 2)), ("defend", (0,))),
    ("Up 3, defending, 10 s: foul or defend", 10, 3, False, ("foul", (1, 2)), ("defend", (0,))),
    ("Up 3, defending, 20 s: foul or defend", 20, 3, False, ("foul", (1, 2)), ("defend", (0,))),
    ("Up 2, defending, 10 s: foul or defend", 10, 2, False, ("foul", (1, 2)), ("defend", (0,))),
    ("Down 1, defending, 20 s: foul or defend", 20, -1, False, ("foul", (1, 2)), ("defend", (0,))),
    ("Down 2, defending, 30 s: foul or defend", 30, -2, False, ("foul", (1, 2)), ("defend", (0,))),
    ("Down 3, ball, 20 s: 3 or 2", 20, -3, True, ("3", THREE), ("2", TWO)),
    ("Down 2, ball, 10 s: 3 or 2", 10, -2, True, ("3", THREE), ("2", TWO)),
    ("Down 2, ball, 24 s: 3 or 2", 24, -2, True, ("3", THREE), ("2", TWO)),
    ("Down 1, ball, 10 s: 3 or 2", 10, -1, True, ("3", THREE), ("2", TWO)),
]


def load() -> tuple[dict, dict | None]:
    return pickle.loads(OUT.read_bytes()), pickle.loads(SENS.read_bytes()) if SENS.exists() else None


def _index(options) -> np.ndarray:
    o = np.asarray(options)
    return np.flatnonzero(o) if o.dtype == bool else o


def edge(d: dict, t: int, m: int, ball: bool, first, second) -> np.ndarray:
    """Win probability of the best action in the first group minus the second, per lineup pair, in points."""
    q = (d["q_off"] if ball else d["q_def"])[:, list(T_KEEP).index(t), :, list(M_KEEP).index(m)]
    return 100 * (np.nanmax(q[:, _index(first)], 1) - np.nanmax(q[:, _index(second)], 1))


def personnel_table(d: dict) -> pd.DataFrame:
    rows = []
    for label, t, m, ball, (a, i), (_, j) in CHOICES:
        e = edge(d, t, m, ball, i, j)
        rows.append({"situation": label, "option": a, "share": float((e > 0).mean()), "median": np.median(e),
                     "p5": np.quantile(e, 0.05), "p95": np.quantile(e, 0.95)})
    return pd.DataFrame(rows)


def foul_by_shooter(d: dict, t: int = 10, m: int = 3) -> pd.DataFrame:
    """Up 3 on defense: what fouling adds over defending, by the free-throw percentage of the man fouled."""
    k = list(T_KEEP).index(t), slice(None), list(M_KEEP).index(m)
    q = d["q_def"][(slice(None), *k)]
    b = d["b"]
    rows = [pd.DataFrame({"who": who, "ft": 100 * b[:, IX[col]],
                          "gain": 100 * (q[:, DEF2.index(a)] - q[:, DEF2.index("defend")])})
            for who, col, a in (("whoever has it", "ft_fouled", "foul"),
                                ("the weakest shooter", "ft_worst", "foul_worst"))]
    return pd.concat(rows, ignore_index=True)


def lineup_loss(d: dict) -> pd.DataFrame:
    """On real decisions: how often each policy's action is not the best one for these ten players, and what
    that costs per decision."""
    x = d["decisions"]
    return x.assign(differs=(x.pick != x.best) & (x.regret > 0.0025)).groupby("policy").agg(
        decisions=("regret", "size"), differs=("differs", "mean"),
        cost_pp=("regret", lambda r: 100 * r.mean()))


def zone_table(s: dict) -> pd.DataFrame:
    """How the choice of shot moves as the defense gives up more 3s and fewer looks inside."""
    rows = []
    for label, t, m, ball, (_, i), (_, j) in CHOICES:
        if not ball:
            continue
        q = s["zone"][:, :, list(T_KEEP).index(t), :, list(M_KEEP).index(m)]           # [lineup, x, action]
        e = 100 * (np.nanmax(q[:, :, _index(i)], 2) - np.nanmax(q[:, :, _index(j)], 2))
        v = 100 * np.nanmax(q, 2)
        for xi, x in enumerate(s["x"]):
            rows.append({"situation": label.split(":")[0], "x": x, "share3": float((e[:, xi] > 0).mean()),
                         "edge": e[:, xi].mean(), "win": v[:, xi].mean()})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------- figures
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style.apply(plt)
    return plt


def plot_gains(g: pd.DataFrame, path) -> None:
    plt = _plt()
    g = g.drop(index="coaches")
    fig, ax = plt.subplots(figsize=(8, 3.1), layout="constrained")
    y = np.arange(len(g))[::-1]
    colors = [style.SERIES[1] if k == "dqn" else style.SERIES[0] for k in g.index]
    ax.barh(y, g.wins82, height=0.6, color=colors)
    ax.errorbar(g.wins82, y, xerr=[g.wins82 - g.lo, g.hi - g.wins82], fmt="none", ecolor=style.TEXT,
                elinewidth=1, capsize=3)
    for yi, v, hi in zip(y, g.wins82, g.hi, strict=True):
        ax.text(hi + 0.03, yi, f"+{v:.2f}", va="center", fontsize=8.5, color=style.TEXT)
    ax.set_yticks(y, [POLICIES[k] for k in g.index])
    ax.set_xlim(0, g.hi.max() * 1.12)
    ax.set_xlabel("wins per team per 82 games, compared with real coaches")
    ax.grid(axis="x", lw=0.5)
    ax.set_axisbelow(True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_foul_up3(d: dict, path) -> None:
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True, layout="constrained")
    for ax, t in zip(axes, (5, 10, 20), strict=True):
        f = foul_by_shooter(d, t)
        for (who, x), c in zip(f.groupby("who", sort=False), style.SERIES, strict=False):
            ax.scatter(x.ft, x.gain, s=9, color=c, alpha=0.45, lw=0, label=f"foul {who}")
        ax.axhline(0, color=style.TEXT, lw=1)
        ax.set_title(f"{t} seconds left", loc="left")
        ax.set_xlabel("free-throw % of the player(s) fouled")
        ax.grid(lw=0.5)
    axes[0].set_ylabel("win probability, foul minus defend (points)")
    leg = axes[0].legend(loc="best", frameon=False, fontsize=8, markerscale=2)
    for h in leg.legend_handles:
        h.set_alpha(1)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------------------- report
STEPS = [("phase1", "coaches", "Phase 1 policy instead of coaching instincts"),
         ("basic", "phase1", "Same choices, re-solved in the better simulator"),
         ("timeouts", "basic", "Choosing when to call timeout"),
         ("blind", "timeouts", "A richer menu: where to shoot from, the star, whom to foul"),
         ("exact", "blind", "Knowing which ten players are on the floor"),
         ("dqn", "phase1", "**DQN over the Phase 1 policy, in all**"),
         ("exact", "dqn", "What the DQN still leaves on the table")]


def steps_table(v: pd.DataFrame, rate: float, reps: int = 4000) -> list[str]:
    """What each addition is worth: paired differences, resampling games."""
    x = v.groupby("game").mean()
    i = np.random.default_rng(1).integers(0, len(x), (reps, len(x)))
    rows = ["| Step | Win probability | Wins per team per 82 games |", "|---|---|---|"]
    for a, b, label in STEPS:
        d = (x[a] - x[b]).to_numpy()
        lo, hi = np.quantile(d[i].mean(1), [0.025, 0.975])
        k = rate * GAMES
        rows.append(f"| {label} | {100 * d.mean():+.2f} pp | "
                    f"{k * d.mean():+.2f} ({k * lo:+.2f} to {k * hi:+.2f}) |")
    return rows


def foul_table(d: dict) -> list[str]:
    """Fouling when up 3 against defending, by who is fouled."""
    bins = [0, 55, 65, 75, 85, 100]
    names = ["under 55%", "55 to 65%", "65 to 75%", "75 to 85%", "85% and up"]
    rows = ["| Free-throw % of the player fouled | " + " | ".join(f"{t} s left" for t in (5, 10, 20)) + " |",
            "|---|---|---|---|"]
    got = {t: foul_by_shooter(d, t) for t in (5, 10, 20)}
    for i, n in enumerate(names):
        cell = []
        for f in got.values():
            g = f.gain[(f.ft >= bins[i]) & (f.ft < bins[i + 1])]
            cell.append(f"{g.mean():+.1f} pp" if len(g) >= 10 else "")
        if any(cell):
            rows.append(f"| {n} | " + " | ".join(cell) + " |")
    return rows


def write() -> None:
    d, s = load()
    g = gains(d["values"], d["rate"])
    n = d["values"].game.nunique()
    plot_gains(g, FIGS / "phase2_gains.png")
    plot_foul_up3(d, FIGS / "foul_up3_by_shooter.png")
    policy = ["| Policy | Win % in games close at 2:00 | Wins per team per 82 games, vs real coaches |",
              "|---|---|---|"]
    for k, r in g.iterrows():
        w = "reference" if k == "coaches" else f"{r.wins82:+.2f} ({r.lo:.2f} to {r.hi:.2f})"
        policy.append(f"| {POLICIES[k]} | {100 * r.win:.1f}% | {w} |")
    loss = ["| Policy | Not the best choice for these ten players | Win probability lost per decision |",
            "|---|---|---|"]
    t = lineup_loss(d)
    for k in ("phase1", "blind", "dqn"):
        loss.append(f"| {POLICIES[k]} | {100 * t.differs[k]:.1f}% | {t.cost_pp[k]:.3f} pp |")
    person = ["| Situation | How often the first option is better | "
              "Its edge: median (5th to 95th percentile of lineups) |", "|---|---|---|"]
    for r in personnel_table(d).itertuples():
        person.append(f"| {r.situation} | {100 * r.share:.0f}% | {r.median:+.1f} pp ({r.p5:+.1f} to "
                      f"{r.p95:+.1f}) |")
    z = zone_table(s)
    xs = sorted(z.x.unique())
    zone = ["| 3 over 2, points of win probability | " + " | ".join(
        "man (as measured)" if x == 0 else f"zone, {100 * x:.0f}%" for x in xs) + " |",
        "|---|" + "---|" * len(xs)]
    for k, r in z.groupby("situation", sort=False):
        zone.append(f"| {k} | " + " | ".join(f"{e:+.1f}" for e in r.sort_values("x").edge) + " |")
    slow = 100 * (s["slow"][:, 1:] - s["slow"][:, :1]).mean(0)
    text = TEMPLATE.format(
        n=n, decisions=f"{int(t.decisions['dqn']):,}", policy="\n".join(policy),
        steps="\n".join(steps_table(d["values"], d["rate"])), loss="\n".join(loss),
        foul="\n".join(foul_table(d)), person="\n".join(person), zone="\n".join(zone),
        fast=slow[0], slow=slow[1], n_sens=len(s["slow"]) // 2)
    (RESULTS / "EVALUATION_V2.md").write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {RESULTS / 'EVALUATION_V2.md'}")


TEMPLATE = """# Phase 2 evaluation (week 7)

DRAFT

{n} {decisions}
{policy}

{steps}

{loss}

{foul}

{person}

{zone}

{fast:.2f} {slow:.2f} {n_sens}
"""


def main_numbers() -> None:
    d, s = load()
    pd.set_option("display.width", 200)
    print(gains(d["values"], d["rate"]).round(3).to_string())
    print(lineup_loss(d).round(4).to_string())
    print(personnel_table(d).round(2).to_string(index=False))
    for t in (5, 10, 20):
        f = foul_by_shooter(d, t)
        f["bin"] = pd.cut(f.ft, [0, 50, 60, 70, 75, 80, 85, 100])
        print(t, f.groupby(["who", "bin"], observed=True).gain.agg(["size", "mean", "min", "max"]).round(2))
    if s:
        print(zone_table(s).round(3).to_string(index=False))
        x = 100 * (s["slow"][:, 1:] - s["slow"][:, :1]).mean(0)
        print("hunting", x)


if __name__ == "__main__":
    main_numbers()
