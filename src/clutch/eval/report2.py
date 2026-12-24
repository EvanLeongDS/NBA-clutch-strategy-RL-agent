"""Tables and figures for the week 7 evaluation (python -m clutch.eval.compare2 report)."""

from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd

from clutch import config
from clutch.eval import style
from clutch.eval.compare import GAMES
from clutch.eval.compare2 import M_KEEP, OUT, POLICIES, SENS, T_KEEP, gains
from clutch.sim.matchup import IX
from clutch.sim.model import M as V1_M
from clutch.sim.model import Params, Solver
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


def zone_text(z: pd.DataFrame) -> str:
    """Where a zone changes the best shot, from the table: the strength at which 3 over 2 changes sign."""
    flips, still = [], []
    for k, r in z.groupby("situation", sort=False):
        e = r.sort_values("x")
        x, edge = e.x.to_numpy(), e.edge.to_numpy()
        cross = np.flatnonzero(np.sign(edge[1:]) != np.sign(edge[:-1]))
        name = k.split(",")[0].lower() + f" with {k.split(', ')[-1].replace(' s', ' seconds')} left"
        if len(cross):
            i = cross[0]
            turn = "a 2 to a 3" if edge[i] < 0 else "a 3 to a 2"
            flips.append(f"{name}, the best shot changes from {turn} between {100 * x[i]:.0f}% and "
                         f"{100 * x[i + 1]:.0f}%")
        else:
            still.append(f"{name} ({'a 3' if edge[0] > 0 else 'a 2'})")
    out = ("; ".join(flips)[0].upper() + "; ".join(flips)[1:] + ". ") if flips else ""
    if still:
        where = "Elsewhere" if flips else "In every situation here"
        out += f"{where}, no zone in this range changes the answer: " + ", ".join(still) + "."
    step = z.groupby("situation").apply(lambda r: np.polyfit(r.x, r.edge, 1)[0] / 10, include_groups=False)
    return out + f" Each 10% of zone moves the 3 by about {step.min():+.1f} to {step.max():+.1f} points."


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
    for ax, t in zip(axes, (5, 10, 24), strict=True):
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


def foul_edge(d: dict, t: int, m: int = 3) -> np.ndarray:
    """Win probability of the better foul minus defending, per lineup pair, in points."""
    return edge(d, t, m, False, (1, 2), (0,))


FOUL_T = (3, 5, 8, 10, 12, 15, 20, 24, 36)


def foul_when(d: dict) -> list[str]:
    """Up 3 on defense, second by second: how many lineup pairs should foul."""
    rows = ["| Seconds left | Lineup pairs that should foul | Average edge (lowest to highest) |",
            "|---|---|---|"]
    for t in FOUL_T:
        e = foul_edge(d, t)
        span = f"{e.min():+.2f} to {e.max():+.2f}"
        rows.append(f"| {t} | {(e > 0).sum()} of {len(e)} | {e.mean():+.2f} pp ({span}) |")
    return rows


def foul_split(d: dict) -> tuple[int | None, int | None, int | None]:
    """Up 3: the most seconds left at which every lineup pair should foul, the time at which the pairs are
    closest to evenly split (None if they never split), and the fewest seconds at which none should."""
    share = {t: (foul_edge(d, t) > 0).mean() for t in FOUL_T}
    every = max((t for t in FOUL_T if share[t] == 1), default=None)
    split = [t for t in FOUL_T if 0 < share[t] < 1]
    after = [t for t in FOUL_T if all(share[u] == 0 for u in FOUL_T if u >= t)]
    none = min(after, default=None)
    return every, min(split, key=lambda t: abs(share[t] - 0.5)) if split else None, none


def foul_text(d: dict) -> str:
    """Section 3 after its first table: when the players decide it, and how."""
    every, split, none = foul_split(d)
    late = ("Late, there is no time for both trips to the line and an answer, so fouling wins with every "
            "real lineup" + (f" ({every} seconds or less)" if every else "") + ".")
    if split is None:
        return late + " Whether to foul never depends on the players here."
    e = foul_edge(d, split)
    ours = np.corrcoef(d["a"][:, IX["ft_fouled"]], e)[0, 1]
    theirs = np.corrcoef(d["b"][:, IX["ft_worst"]], e)[0, 1]
    when = f"With {split} seconds left it is a close call, and then the players decide it:"
    return f"""{late}{f" From {none} seconds on, defending is better for every pair." if none else ""} {when}

{chr(10).join(foul_whom(d, split))}

Our own free throws matter too, because the other team fouls us back: the edge at {split} seconds \
correlates {ours:+.2f} with the free-throw percentage of the players we would have fouled, and \
{theirs:+.2f} with their weakest shooter's. The stakes there are small: the edge runs from \
{e.min():+.2f} to {e.max():+.2f} points of win probability."""


def foul_headline(d: dict) -> str:
    every, split, none = foul_split(d)
    parts = [f"with {every} seconds or less, every lineup pair should foul" if every else "",
             f"around {split} seconds it depends on the players" if split else "",
             f"from {none} seconds on, none should" if none else ""]
    text = "; ".join(x for x in parts if x)
    return text[0].upper() + text[1:] + "."


def foul_whom(d: dict, t: int = 24) -> list[str]:
    """The same decision at t seconds, by their weakest free-throw shooter."""
    e, ft = foul_edge(d, t), 100 * d["b"][:, IX["ft_worst"]]
    rows = ["| Their weakest free-throw shooter | Lineup pairs | Should foul | Average edge |",
            "|---|---|---|---|"]
    for lo, hi, name in ((0, 55, "under 55%"), (55, 60, "55 to 60%"), (60, 65, "60 to 65%"),
                         (65, 70, "65 to 70%"), (70, 101, "70% and up")):
        x = e[(ft >= lo) & (ft < hi)]
        rows.append(f"| {name} | {len(x)} | {100 * (x > 0).mean():.0f}% | {x.mean():+.2f} pp |")
    return rows


def phase1_in_v1(d: dict) -> tuple[float, float, float]:
    """The Phase 1 policy's gain in its own simulator, on the same games: wins per 82 games, and the gain in
    points of win probability that v2 takes away when behind and when ahead."""
    prm = Params.from_dict(json.loads((config.PROCESSED_DIR / "sim_params_full.json").read_text()))
    coach, best = Solver(prm, "coach", "coach").solve().V, Solver(prm).solve().V
    t, m, fs, fo = (d["games"][c].to_numpy().astype(int) for c in ("t", "margin_start", "fs", "fo"))
    at = lambda V: np.stack([V[t, V1_M + m, 0, fs, fo], V[t, V1_M - m, 1, fo, fs]], 1).ravel()   # noqa: E731
    gain, v = at(best) - at(coach), d["values"]
    lost = 100 * (gain - (v.phase1 - v.coaches).to_numpy())
    behind, ahead = ((v.m < 0).to_numpy(), (v.m > 0).to_numpy())
    return d["rate"] * GAMES * gain.mean(), lost[behind].mean(), lost[ahead].mean()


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
        share = "over 99%" if 0.995 <= r.share < 1 else f"{100 * r.share:.0f}%"
        person.append(f"| {r.situation} | {share} | {r.median:+.1f} pp ({r.p5:+.1f} to "
                      f"{r.p95:+.1f}) |")
    z = zone_table(s)
    xs = sorted(z.x.unique())
    zone = ["| 3 over 2, points of win probability | " + " | ".join(
        "man (as measured)" if x == 0 else f"zone, {100 * x:.0f}%" for x in xs) + " |",
        "|---|" + "---|" * len(xs)]
    for k, r in z.groupby("situation", sort=False):
        zone.append(f"| {k} | " + " | ".join(f"{e:+.1f}" for e in r.sort_values("x").edge) + " |")
    slow = 100 * (s["slow"][:, 1:] - s["slow"][:, :1]).mean(0)
    x = d["decisions"]
    rim = x[(x.policy == "blind") & x.offense].pick == OFF2.index("rim")
    k = d["rate"] * GAMES
    v = d["values"].drop(columns="game").mean()
    v1_wins, behind, ahead = phase1_in_v1(d)
    text = TEMPLATE.format(
        phase1=k * (v.phase1 - v.coaches), v1_wins=v1_wins, behind=behind, ahead=ahead,
        menu=k * (v.blind - v.phase1), lineups=k * (v.exact - v.blind), rim=100 * rim.mean(),
        dqn_share=100 * (v.dqn - v.coaches) / (v.exact - v.coaches), dqn_text=DQN_TEXT.format(
            gain=k * (v.dqn - v.phase1), short=k * (v.exact - v.dqn), blind=k * (v.dqn - v.blind)),
        foul_when="\n".join(foul_when(d)), foul_text=foul_text(d), foul_headline=foul_headline(d),
        zone_n=len(s["zone"]), zone_text=zone_text(z),
        up2=100 * personnel_table(d).set_index("situation").share["Up 2, defending, 10 s: foul or defend"],
        n=n, decisions=f"{int(t.decisions['dqn']):,}", policy="\n".join(policy),
        steps="\n".join(steps_table(d["values"], d["rate"])), loss="\n".join(loss),
        person="\n".join(person), zone="\n".join(zone),
        fast=slow[0], slow=slow[1], n_sens=len(s["slow"]) // 2)
    (RESULTS / "EVALUATION_V2.md").write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {RESULTS / 'EVALUATION_V2.md'}")


DQN_TEXT = ("It is worth {gain:+.2f} wins per season over the Phase 1 policy and {short:.2f} less than the "
            "exact optimum. Against the best policy that ignores the lineups, the difference is "
            "{blind:+.2f}.")
TEMPLATE = """# Phase 2 evaluation: what player-level detail adds (week 7)

**Giving the agent more choices is worth {menu:.2f} wins per team per season on top of Phase 1. Knowing \
which ten players are on the floor adds {lineups:.2f}.** The end of a game is decided mostly by the clock \
and the score.

{n} regular-season games that were within 6 at 2:00 (all ten seasons, sampled at random) are replayed from \
both teams' side with their real lineups in simulator v2. One team switches policy; the other keeps \
playing like real coaches. Every policy is evaluated exactly, by backward induction, so there is no \
simulation noise. The intervals resample games. They do not cover errors in the simulator, so read every \
gain as an upper bound.

## 1. How much do player-level details add?

{policy}

![gains by policy](figures/phase2_gains.png)

{steps}

- **Phase 1 overstated its own gain.** On these same games its policy is worth {v1_wins:.2f} wins in the \
Phase 1 simulator and {phase1:.2f} here. Most of the drop comes when the team is behind ({behind:.1f} points \
of win probability, against {ahead:.1f} when ahead). The two simulators fit the real games equally well, \
and a shot takes as long to get off in both. They differ in what the shot is worth: league make rates in \
Phase 1, shot locations in Phase 2. Down 2 with 15 to 35 seconds left, for example, Phase 1 rates a 2 and \
a 3 about even and Phase 2 prefers the 3 by 1 to 2 points, so the Phase 1 policy's 2s cost it here. Real \
games are too few to settle calls that close, so the size of either simulator's gains could be off by about \
a factor of two.
- **The richer menu** is where Phase 2 pays off. Instead of "a 2", the agent can ask for a shot at the \
rim, and does on {rim:.0f}% of its possessions. It can also call timeout, and choose whom to foul.
- **The lineups** change little. The ratings of players who finish games are closer together than their \
raw percentages suggest, the actions already say "the star" and "their weakest free-throw shooter", and \
the best action usually leads by more than any lineup moves it. The validation says the same thing: real \
lineups improve the simulator's held-out Brier score by an amount that cannot be told apart from zero \
([VALIDATION_V2.md](VALIDATION_V2.md)).
- **The DQN** gets {dqn_share:.0f}% of the possible gain over coaches. {dqn_text}

## 2. How often does the lineup change the decision?

{decisions} real decisions from these games, each scored with its own ten players. A choice counts as \
wrong when it gives up more than 0.25 points of win probability.

{loss}

## 3. Foul up 3?

{foul_headline}

{foul_when}

{foul_text}

![foul up 3](figures/foul_up3_by_shooter.png)

Up 2 with 10 seconds left, fouling is better for {up2:.0f}% of lineup pairs.

## 4. Other decisions by lineup

One timeout each, no fouls to give.

{person}

## 5. If the opponent plays zone

Public data does not say when a team plays zone, so this is a scenario, not a measurement (option 3 in \
[PLAN.md](../PLAN.md) §7.5). A zone of strength 20% means 20% more good looks at 3s, 20% fewer at 2s, and \
20% less of the rim among those 2s. The table shows how much better a 3 is than a 2, averaged over \
{zone_n} lineup pairs:

{zone}

{zone_text}

## Caveats

- **Finding the shot you want.** The agent's gain depends on how fast a team that hunts for one shot gets \
it. That rate comes from teams that had to have a 2 or a 3. If hunting were no faster than normal offense, \
the best policy would gain {slow:.1f} points of win probability over coaches instead of {fast:.1f} \
({n_sens} games).
- **Selection bias.** Shots at the rim were taken when the rim was open. The model charges time for \
finding one, but a defense that expects it would give up fewer.
- **The opponent** follows the average coach whatever the lineups, and does not adapt.
- **Not modeled:** who guards whom, play calls and fatigue. Those are the places where lineups could \
matter more than they do here.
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
