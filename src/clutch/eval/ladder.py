"""The DQN's validation ladder (PLAN.md 7.7).

    python -m clutch.eval.ladder --names dqn cross_s1 cross_s2  # writes results/DQN.md + figures (~1 min)

1. Reduce to tabular: with league-average players the network must agree with the exact solution in at
   least 95% of states, with a win-probability error under 1 pp. Repeated on 24 real matchups that were
   neither trained on nor used to choose settings (the final answer key).
2. Known edge cases: with a poor free-throw shooter on the floor, does it foul him in particular? With an
   elite shooter, does it take more 3s when down 3?
3. Out of support: lineups unlike anything in training are flagged, and the flag is worth something: the
   network is less accurate on them.
"""

from __future__ import annotations

import argparse
import json
import logging

import numpy as np

from clutch import config
from clutch.agents import dqn
from clutch.features.current import Ratings
from clutch.perf import pool
from clutch.sim.gym_env import observe
from clutch.sim.matchup import PLAYER_COLS, fit_support, support_distance
from clutch.sim.model2 import DEF2, OFF2, SHAPE, M, Params2, Solver2
from clutch.sim.vec_env import States, action_mask

log = logging.getLogger(__name__)
RESULTS = config.REPO_ROOT / "results"
OUT = config.PROCESSED_DIR / "ladder.json"
FT, USE = PLAYER_COLS.index("p_ft"), PLAYER_COLS.index("use")
THREES = [i for i, a in enumerate(OFF2) if a.endswith("3")]
TWOS = [i for i, a in enumerate(OFF2)
        if not a.endswith("3") and a not in ("timeout", "first_look", "run_out")]
STAR3 = [OFF2.index("star3"), OFF2.index("hold_star3")]


def _params() -> Params2:
    return Params2.from_dict(json.loads((config.PROCESSED_DIR / "sim2_params_full.json").read_text()))


def typical_five(r: Ratings, average: np.ndarray, support: dict) -> list[int]:
    """The real team whose five most-used players are closest to a league-average lineup."""
    best = None
    for _, d in r.players[r.players.gp >= 30].groupby("team_id"):
        ids = list(d.sort_values("minutes", ascending=False).index[:5])
        x = (r.side(r.five(ids)) - average)[: len(average) - 1] / support["sd"]
        if best is None or x @ x < best[0]:
            best = (x @ x, ids)
    return best[1]


def _down3(q: np.ndarray) -> dict:
    """Down 3 with the ball, 5 to 60 s left, no timeout: how much better the best 3 is than the best 2, and
    how often the best choice is a 3. q: [states, actions]."""
    three, two = q[:, THREES].max(1), q[:, TWOS].max(1)
    look = q[:, OFF2.index("first_look")]
    return {"edge": 100 * (three - two).mean(), "three": (three >= np.maximum(two, look)).mean(),
            "star3": (q[:, STAR3].max(1) >= np.delete(q, [*STAR3, OFF2.index("timeout")], 1).max(1)).mean()}


def _choices(job) -> dict:
    """Exact and network choices over a grid of states for one matchup."""
    names, a, b, kind = job
    s = Solver2(_params(), a, b).solve(60)
    if kind == "three":
        grid = np.indices((56, *SHAPE)).reshape(1 + len(SHAPE), -1)
        t, (_, *rest) = grid[0] + 5, grid[1:]
        keep = grid[1] == 0                             # one margin only; the rest of the grid is flags
        t, rest = t[keep], [x[keep] for x in rest]
        z = np.zeros_like(t)
        out = {"exact": s.Q_off[(t, slice(None), 0, M - 3, *rest)]}
        st = States(z, t, z - 3, z, z, *rest)
        for n in names:
            net, mean, std = dqn.load(n)
            side = [((np.atleast_2d(x) - mean) / std).astype(np.float32) for x in (a, b)]
            out[n] = dqn.predict(net, observe(st, *side), action_mask(st))[:, : len(OFF2)]
        legal = ~np.isnan(out["exact"])
        out = {k: _down3(np.where(legal, q, -1.0)) for k, q in out.items()}
        return {k: {c: float(x) for c, x in v.items()} for k, v in out.items()}
    rules = {"exact": tuple(np.nan_to_num(q, nan=-1.0).argmax(1) for q in (s.Q_off, s.Q_def))}
    for n in names:
        rules[n] = dqn.policy_rules(*dqn.load(n), a, b, 60)
    out = {}
    q = np.nan_to_num(s.Q_def[3:25, :, 0, M + 3, 0], nan=-1.0)       # [t 3-24, action, fo, ts, to]
    t = np.broadcast_to(np.arange(3, 25)[:, None, None, None], q[:, 0].shape).ravel()
    to = np.broadcast_to(np.arange(q.shape[-1]), q[:, 0].shape).ravel()
    q = np.moveaxis(q, 1, -1).reshape(-1, q.shape[1])
    best, late = q.max(1), t <= 9
    exact_fouls = np.isin(q.argmax(1), (1, 2))
    for n, (_, dfn) in rules.items():       # we defend with no foul to give, up 3 late or behind
        up3 = dfn[3:25, 0, M + 3, 0].ravel()
        down = dfn[3:41, 0, M - 6: M, 0].ravel()
        f = [np.isin(x, (1, 2)) for x in (up3, down)]
        cost = 100 * (best - q[np.arange(len(q)), up3])               # points of win probability
        out[n] = {"up3_foul": f[0].mean(), "up3_him": (up3 == 2).mean(), "down_foul": f[1].mean(),
                  "down_him": (down == 2).mean(), "up3_late_foul": f[0][late & exact_fouls].mean(),
                  "up3_cost": cost.mean(), "up3_cost_max": cost.max(), "up3_cost_t": t[cost.argmax()],
                  "up3_cost_no_timeouts": cost[to == 0].sum() / max(cost.sum(), 1e-12)}
    q = s.Q_def[10, :, 0, M + 3, 0, 0, 1, 1]
    out["gain_up3_10s"] = {d: float(100 * (q[i] - q[0])) for i, d in enumerate(DEF2)}
    return {k: {a: float(b) for a, b in v.items()} for k, v in out.items()}


def edge_cases(names: list[str], r: Ratings, five: list[int], workers: int) -> dict:
    p = r.players
    regular = p[(p.gp >= 40) & (p.minutes / p.gp >= 20)]
    base = r.five(five)
    mine = r.side(base)
    order = np.argsort(base[:, USE])
    slot = int(order[0])                        # the least-used starter makes way
    poor = regular.p_ft.idxmin()
    fouls = {"typical five": base}
    x = base.copy()
    x[slot] = r.five([poor])[0]
    fouls[f"with {p.name[poor]} ({100 * p.p_ft[poor]:.0f}% FT)"] = x
    y = x.copy()
    y[slot, FT] = 0.45
    fouls["with the same player at 45% FT"] = y

    star = int(order[-1])
    shoot = regular[regular.v_above3 >= 5].p_above3.idxmax()
    cold = regular[(regular.use >= 18)].p_above3.idxmin()
    threes = {"typical five": base}
    for d in (-0.05, 0.05):                      # nothing but the star's 3-point percentages
        x = base.copy()
        x[star][[PLAYER_COLS.index("p_above3"), PLAYER_COLS.index("p_corner3")]] += d
        threes[f"same five, star shoots 3s {'better' if d > 0 else 'worse'} by 5 points"] = x
    for who in (shoot, cold):
        x = base.copy()
        x[star] = r.five([who])[0]
        x[star, USE] = max(x[star, USE], base[:, USE].max() + 1)          # he is the star of this five
        threes[f"star is {p.name[who]} ({100 * p.p_above3[who]:.0f}% above the break)"] = x
    jobs = [(names, mine, r.side(x), "foul") for x in fouls.values()]
    jobs += [(names, r.side(x), mine, "three") for x in threes.values()]
    with pool(workers) as ex:
        out = list(ex.map(_choices, jobs))
    k = len(fouls)
    return {"five": [p.name[i] for i in five], "team": p.team[five[0]],
            "foul": dict(zip(fouls, out[:k], strict=True)), "three": dict(zip(threes, out[k:], strict=True))}


def odd_lineups(r: Ratings, rng, n_random: int = 24) -> tuple[list[str], np.ndarray]:
    """Fives that never play together: extremes, and random draws from the whole league."""
    p = r.players[(r.players.gp >= 20)]
    top = lambda c, up: list(p.sort_values(c, ascending=not up).index[:5])             # noqa: E731
    named = {
        "five worst free-throw shooters": top("p_ft", False),
        "five best free-throw shooters": top("p_ft", True),
        "five best 3-point shooters": top("p_above3", True),
        "five worst 3-point shooters": top("p_above3", False),
        "five highest usage": top("use", True), "five lowest usage": top("use", False),
        "five most rim attempts": top("v_rim", True), "five most corner 3s": top("v_corner3", True)}
    names, sides = list(named), [r.side(r.five(i)) for i in named.values()]
    for i in range(n_random):
        names.append(f"random five {i + 1}")
        sides.append(r.side(r.five(rng.choice(p.index, 5, replace=False))))
    return names, np.stack(sides)


def support_check(name: str, r: Ratings, support: dict, workers: int, n_states: int = 4000) -> dict:
    """Accuracy of the network on odd lineups against how far they are from the training lineups."""
    net, mean, std = dqn.load(name)
    z = dict(np.load(dqn.FINAL_KEY))
    names, odd = odd_lineups(r, np.random.default_rng(5))
    opp = z["b"][1 + np.arange(len(odd)) % (len(z["b"]) - 1)]
    a = np.concatenate([z["a"][1:], odd])
    b = np.concatenate([z["b"][1:], opp])
    with pool(workers) as ex:
        res = list(ex.map(dqn._solve_key, [(a[i], b[i], 100 + i, n_states) for i in range(len(a))]))
    dist = np.maximum(support_distance(a, support), support_distance(b, support))
    rows = []
    for i, (st, q) in enumerate(res):
        key = dqn.AnswerKey(mean, std, {"a": a[[i]], "b": b[[i]], "states": st[None], "q": q[None]})
        g = key.grade(dqn.predict(net, key.x, key.mask))["average"]      # the key's only matchup
        real = i < len(z["a"]) - 1
        rows.append({"name": f"unseen game {i + 1}" if real else names[i - len(z["a"]) + 1], "real": real,
                     "distance": float(dist[i]), "flag": bool(dist[i] > support["limit"]),
                     "regret_pp": g["regret_pp"], "error_pp": g["error_pp"], "within_tie": g["within_tie"]})
    return {"limit": support["limit"], "rows": rows}


def run(names: list[str], workers: int) -> dict:
    _, a, b = dqn.training_matchups()
    support = fit_support(np.concatenate([a, b]))
    r = Ratings()
    grades = {}
    for n in names:
        net, mean, std = dqn.load(n)
        key = dqn.AnswerKey(mean, std, dqn.FINAL_KEY)
        grades[n] = key.grade(dqn.predict(net, key.x, key.mask))
    log.info("graded")
    five = typical_five(r, _params().average_side, support)
    out = {"names": names, "grades": grades, "edge": edge_cases(names, r, five, workers)}
    log.info("edge cases done")
    out["support"] = support_check(names[0], r, support, workers)
    OUT.write_text(json.dumps(out, indent=1))
    return out


# ------------------------------------------------------------------------------- report
def _run(name: str) -> dict | None:
    f = dqn.RUNS / f"{name}.json"
    return json.loads(f.read_text()) if f.exists() else None


def plot_learning(names: list[str], path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from clutch.eval import style
    style.apply(plt)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    for i, n in enumerate(names):
        h = _run(n)["history"]
        x = [r["step"] / 1e6 for r in h]
        kw = {"color": style.SERIES[0], "alpha": 1 if i == 0 else 0.45, "lw": 2 if i == 0 else 1.3}
        label = "DQN (three seeds)" if i == 0 else None
        ax[0].plot(x, [r["unseen"]["regret_pp"] for r in h], label=label, **kw)
        ax[1].plot(x, [100 * r["unseen"]["clear"] for r in h], label=label, **kw)
    sb3 = _run("sb3")
    if sb3:
        x = [r["step"] / 1e6 for r in sb3["history"]]
        kw = {"color": style.SERIES[1], "label": "Stable-Baselines3 DQN"}
        ax[0].plot(x, [r["unseen"]["regret_pp"] for r in sb3["history"]], **kw)
        ax[1].plot(x, [100 * r["unseen"]["clear"] for r in sb3["history"]], **kw)
    ax[0].set(yscale="log", ylabel="win probability lost\nper decision (points)")
    ax[0].set_yticks([0.03, 0.1, 0.3], ["0.03", "0.1", "0.3"])
    ax[0].minorticks_off()
    ax[1].set(ylabel="clear decisions right (%)", ylim=(None, 101))
    for a in ax:
        a.set_xlabel("decisions played (millions)")
        a.grid(lw=0.5)
    ax[0].legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}%"


def tables(out: dict) -> dict[str, list[str]]:
    """Markdown tables for results/DQN.md."""
    t = {}
    rows = ["| Seed | Matchups | Same action | Within 0.25 pp of the best | Clear decisions right | "
            "Win probability lost per decision | Win-probability error, mean / 99th percentile |",
            "|---|---|---|---|---|---|---|"]
    for i, n in enumerate(out["names"]):
        for k, label in (("average", "league-average players"), ("unseen", "24 unseen real matchups")):
            g = out["grades"][n][k]
            rows.append(f"| {i} | {label} | {_pct(g['same_action'])} | {_pct(g['within_tie'])} | "
                        f"{_pct(g['clear'])} | {g['regret_pp']:.3f} pp | {g['error_pp']:.2f} / "
                        f"{g['error99_pp']:.2f} pp |")
    t["grades"] = rows
    n = out["names"][0]
    rows = ["| Opponent's lineup | Up 3, last 24 s: fouls him (DQN / exact) | Behind, last 40 s: fouls him "
            "(DQN / exact) | Up 3, 10 s: fouling him beats defending by (exact) |", "|---|---|---|---|"]
    for k, v in out["edge"]["foul"].items():
        rows.append(f"| {k} | {_pct(v[n]['up3_him'], 0)} / {_pct(v['exact']['up3_him'], 0)} | "
                    f"{_pct(v[n]['down_him'], 0)} / {_pct(v['exact']['down_him'], 0)} | "
                    f"{v['gain_up3_10s']['foul_worst']:+.1f} pp |")
    t["foul"] = rows
    rows = ["| Our lineup | Best 3 minus best 2, points of win probability: exact | "
            + " | ".join(f"seed {i}" for i in range(len(out["names"]))) + " | How often a 3 is best: exact | "
            + " | ".join(f"seed {i}" for i in range(len(out["names"]))) + " |",
            "|---|" + "---|" * (2 + 2 * len(out["names"]))]
    for k, v in out["edge"]["three"].items():
        who = ("exact", *out["names"])
        rows.append(f"| {k} | " + " | ".join(f"{v[w]['edge']:+.2f}" for w in who) + " | "
                    + " | ".join(_pct(v[w]["three"], 0) for w in who) + " |")
    t["three"] = rows
    r = out["support"]["rows"]
    rows = ["| Lineups | Matchups | Flagged | Win probability lost per decision | Win-probability error |",
            "|---|---|---|---|---|"]
    for label, k in (("Real, unseen games", lambda x: x["real"]),
                     ("Invented, not flagged", lambda x: not x["real"] and not x["flag"]),
                     ("Invented, flagged", lambda x: not x["real"] and x["flag"])):
        d = [x for x in r if k(x)]
        if d:
            rows.append(f"| {label} | {len(d)} | {sum(x['flag'] for x in d)} | "
                        f"{np.mean([x['regret_pp'] for x in d]):.3f} pp | "
                        f"{np.mean([x['error_pp'] for x in d]):.2f} pp |")
    t["support"] = rows
    sweep = _run("sweep")
    if sweep:
        rows = ["| Setting | Clear decisions right | Win probability lost per decision | Error |",
                "|---|---|---|---|"]
        for x in sorted(sweep["rows"], key=lambda x: x["unseen_regret_pp"]):
            rows.append(f"| {x['setting']} | {_pct(x['unseen_clear'])} | {x['unseen_regret_pp']:.3f} pp | "
                        f"{x['unseen_error_pp']:.2f} pp |")
        t["sweep"] = rows
    sb3 = _run("sb3")
    if sb3:
        g = sb3["history"][-1]
        t["sb3"] = [f"{g['step'] / 1e6:.1f}M decisions, {g['minutes']:.0f} min: clear decisions "
                    f"{_pct(g['unseen']['clear'])}, lost {g['unseen']['regret_pp']:.3f} pp, "
                    f"error {g['unseen']['error_pp']:.2f} pp"]
    return t


def verdicts(out: dict) -> dict[str, str]:
    """Each step of the ladder, for every seed at once: yes, no, or partly (3s: right direction, but less than
    half the size it should be; fouls up 3: fouls in the last 9 seconds where it should, but does not wait for
    their worst free-throw shooter as often as the exact answer)."""
    g = [out["grades"][n]["average"] for n in out["names"]]
    foul, three = out["edge"]["foul"], out["edge"]["three"]
    worse, better = (next(v for k, v in three.items() if f"3s {w} by" in k) for w in ("worse", "better"))
    odd = [x for x in out["support"]["rows"] if not x["real"]]
    err = {f: np.mean([x["error_pp"] for x in odd if x["flag"] == f]) for f in (True, False)}
    moves = {n: better[n]["edge"] - worse[n]["edge"] for n in ("exact", *out["names"])}
    size = min(moves[n] for n in out["names"]) / moves["exact"]
    yes = lambda ok: "yes" if ok else "no"                                                 # noqa: E731
    each = [v[n] for v in foul.values() for n in out["names"]]
    exact = [v["exact"] for v in foul.values() for _ in out["names"]]
    return {
        "tabular": yes(all(x["within_tie"] >= 0.95 and x["error_pp"] < 1 for x in g)),
        "foul": "yes" if all(x["up3_him"] >= 0.8 * e["up3_him"] and x["up3_late_foul"] >= 0.9
                             for x, e in zip(each, exact, strict=True)) else "partly"
        if all(x["up3_late_foul"] >= 0.9 for x in each) else "no",
        "three": "yes" if size > 0.5 else "partly" if size > 0 else "no",
        "support": yes(err[True] > err[False])}


def write(out: dict) -> None:
    v, t = verdicts(out), tables(out)
    mark = {"yes": "✅", "partly": "⚠️ partly:", "no": "❌"}
    three = out["edge"]["three"]
    worse, better = (next(x for k, x in three.items() if f"3s {w} by" in k) for w in ("worse", "better"))
    move = lambda n: better[n]["edge"] - worse[n]["edge"]                                  # noqa: E731
    avg = [out["grades"][n]["average"] for n in out["names"]]
    span = lambda x, f: f(min(x)) if f(min(x)) == f(max(x)) else f"{f(min(x))} to {f(max(x))}"  # noqa: E731
    one = lambda x: f"{100 * x:.1f}%"                                                      # noqa: E731
    agree = span([x["within_tie"] for x in avg], one)
    error = span([x["error_pp"] for x in avg], "{:.2f}".format)
    him = span([x[n]["up3_him"] for x in out["edge"]["foul"].values() for n in out["names"]],
               lambda x: f"{100 * x:.0f}%")
    him_exact = span([x["exact"]["up3_him"] for x in out["edge"]["foul"].values()],
                     lambda x: f"{100 * x:.0f}%")
    moved = span([move(n) for n in out["names"]], "{:+.2f}".format)
    him_vals = [x[n]["up3_him"] for x in out["edge"]["foul"].values() for n in out["names"]]
    late = span([x[n]["up3_late_foul"] for x in out["edge"]["foul"].values() for n in out["names"]],
                lambda x: f"{100 * x:.0f}%")
    typical = out["edge"]["foul"]["typical five"]
    cost = [typical[n]["up3_cost"] for n in out["names"]]
    worst = max(out["names"], key=lambda n: typical[n]["up3_cost_max"])
    no_to = np.mean([typical[n]["up3_cost_no_timeouts"] for n in out["names"]])
    tail = ", and most of the cost comes when the offense has no timeouts left" if no_to > 0.5 else ""
    lines = f"""# The DQN (week 6)

One network that takes the game situation and both lineups, and returns the win probability of every \
action. Double DQN, dueling heads, prioritized replay and action masking, written in PyTorch \
([dqn.py](../src/clutch/agents/dqn.py)). It learns from simulated games only. With the lineups fixed, \
the game is small enough to solve exactly, so the exact answers are used to grade it, never to train it.

**Why a network, if the exact answer exists?** Solving one pair of lineups takes a few seconds on a \
laptop. The network covers every pair at once and answers instantly, with no solver, which is what lets \
the dashboard react to each change of player.

## The validation ladder

| Step | Result |
|---|---|
| 1. With league-average players it agrees with the exact solution in ≥ 95% of states, error < 1 pp | \
{mark[v['tabular']]} {agree}, error {error} pp |
| 2a. Up 3 late, it fouls their worst free-throw shooter in particular | \
{mark[v['foul']]} waits for him in {him} of those states (exact answer: {him_exact}); with 9 seconds or \
less it fouls in {late} of the states where the exact answer does |
| 2b. Down 3, a better 3-point shooter makes it value the 3 more | \
{mark[v['three']]} by {moved} pp; the exact answer moves by {move('exact'):+.2f} pp |
| 3. Unusual lineups are flagged, and it is less accurate on them | {mark[v['support']]} |

"Agrees" means its choice is within 0.25 points of win probability of the best one. Many states have \
several choices that are equal for practical purposes, so the share with exactly the same action is \
lower (next table). A "clear" decision is one where the best action leads by at least 1 point.

## 1. Against the exact solution

The real matchups come from 24 games of 2025-26 that were not trained on and not used to choose any setting.

{chr(10).join(t['grades'])}

Seed 0 is the one in the dashboard, chosen before any results.

![learning curves](figures/dqn_learning.png)

## 2. Known edge cases

**Their weak free-throw shooter.** We are defending with no foul to give, all seconds and timeouts:

{chr(10).join(t['foul'])}

Up 3, the exact answer fouls at once with a few seconds left and, with a little more time, waits for \
their worst free-throw shooter: the defense gives the offense up to 8 seconds to get him the ball, then \
fouls whoever has it. The network {"never waits for him" if max(him_vals) == 0 else "rarely waits for him"}; \
when it fouls, it fouls whoever has the ball. Against the typical five its choices up 3 cost \
{cost[0]:.2f} points of win probability per state from 3 to 24 seconds for seed 0, and \
{" and ".join(f"{c:.2f}" for c in cost[1:])} for seeds {" and ".join(map(str, range(1, len(cost))))}. \
The costliest single state loses {typical[worst]["up3_cost_max"]:.1f} points, with \
{typical[worst]["up3_cost_t"]:.0f} seconds left\
{tail}. \
The training game agrees with the exact solver in these states \
([tests/test_sim2.py](../tests/test_sim2.py)), so the gap is the network's.

**Our shooter, down 3.** 5 to 60 seconds left. The first two changes touch only the star's 3-point \
percentages; the last two swap in a real player with all his other skills.

{chr(10).join(t['three'])}

**This is the network's other weak spot.** It knows how good a 3 is in general, but hardly reacts to who \
takes it. The likely reason is noise: it learns from wins and losses, and a star who shoots 5 points \
better is worth less than one point of win probability here, which takes a huge number of games to notice. \
When we are down 3, read the dashboard's 3-or-2 advice as the answer for that score and clock, not as a \
judgment of the shooter.

One fix was tried. The first version was given the margin and the clock as separate inputs and blurred \
neighboring situations together, so the first layer now also sees every clock input separately for each \
margin and side of the ball. Down 3 in the last minute, when 3 or 2 matters by more than half a point, \
the network went from right 75% of the time to 84% (mean of three seeds, on the matchups used to choose \
settings). It did not make the network notice the shooter, and it left the overall loss about the \
same (0.033 points per decision before, 0.032 after). Those runs used the earlier version of the simulator \
(before the fixes of December 2026: the chase, rebound time, the foul against the shot) and were not \
repeated.

## 3. Lineups unlike the training data

A lineup is flagged when it is further from the training lineups than 99% of them are. The dashboard \
then shows a warning.

{chr(10).join(t['support'])}

## Settings

One change at a time from a base (10 million decisions each, one seed), graded on 24 other unseen \
matchups. The final settings are `lr 3e-3` and `tau 0.15`, now with 40 million decisions. The sweep ran on \
the earlier version of the simulator, before the fixes of December 2026, and was not repeated. \
Differences of a few hundredths are within the spread between seeds. Plain replay did at least as well as \
prioritized replay here; prioritized stayed because it was the planned design, not because it won.

{chr(10).join(t['sweep'])}

**Sanity check.** Stable-Baselines3's own DQN on the same environment and grading: {t['sb3'][0]}. It \
learns the same game but gets less out of it: it has no action masking, dueling head or prioritized \
replay, and it is trained on fewer decisions because it runs about half as fast.

The sweep ran on a laptop. The same command runs as an Azure ML job \
([infra/README.md](../infra/README.md)); that part is written and checked offline but has not been run \
in the cloud.
"""
    (RESULTS / "DQN.md").write_text(lines, encoding="utf-8", newline="\n")
    print("wrote", RESULTS / "DQN.md", v)


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m clutch.eval.ladder")
    ap.add_argument("--names", nargs="+", default=["dqn"])
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = json.loads(OUT.read_text()) if args.report_only else run(args.names, args.workers)
    plot_learning(out["names"], RESULTS / "figures" / "dqn_learning.png")
    write(out)
    for x in sorted(out["support"]["rows"], key=lambda x: x["distance"]):
        print(f"{x['name']:34s} {x['distance']:6.1f} {'FLAG' if x['flag'] else '    '} "
              f"regret {x['regret_pp']:.3f} error {x['error_pp']:.2f}")


if __name__ == "__main__":
    main()
