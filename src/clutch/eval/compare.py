"""Week 3: the optimal policy against real coaches and simple rules, where coaches lose
wins, and the Warriors case study.

    python -m clutch.eval.compare                 # 100 bootstrap refits (~15 min)
    python -m clutch.eval.compare --reps 0        # point estimates only
    python -m clutch.eval.compare --report-only   # redraw from the saved bootstrap
    python -m clutch.eval.compare --refetch       # read the parsed games again first

Everything is evaluated inside the simulator fit on all ten seasons (recency-weighted), so
gains are what the model says better decisions are worth. Uncertainty comes from a Poisson
bootstrap over games: each refit multiplies every game's weight by a Poisson(1) count, which
resamples the fit data, the entry states and the real decisions together.

Writes results/EVALUATION.md, three figures, and the dashboard's data in app/data/.
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import time
import warnings
from datetime import date

import numpy as np
import pandas as pd

from clutch import config
from clutch.eval import decisions, style, team
from clutch.features import labels
from clutch.features.segments import usable_games
from clutch.sim import params as sim_params
from clutch.sim.model import OFF_ACTIONS, M, Params, Solver

log = logging.getLogger(__name__)
RESULTS = config.REPO_ROOT / "results"
FIGS = RESULTS / "figures"
APP_DATA = config.REPO_ROOT / "app" / "data"
CACHE = config.PROCESSED_DIR / "eval_inputs.pkl"
BOOT = config.PROCESSED_DIR / "eval_bootstrap.pkl"

POLICIES = [   # (name, offense rule, defense rule); the opponent always follows the coach policy
    ("Optimal", "optimal", "optimal"),
    ("Real coaches", "coach", "coach"),
    ("Always shoot 2", "shoot2", "coach"),
    ("Always shoot 3", "shoot3", "coach"),
    ("Never foul", "coach", "never"),
    ("Always foul when trailing", "coach", "foul_trailing"),
    ("Random", "random", "random"),
]
GSW, GSW_SEASONS = 1610612744, ["2023-24", "2024-25", "2025-26"]
REG = "Regular Season"
GAMES = 82
SHOW_M = 6
CLEAR_GAP = 0.01
THREES, TWOS, HOLDS = ("shoot3", "hold3"), ("shoot2", "hold2"), ("hold2", "hold3")


def _isin(a, values) -> np.ndarray:
    return pd.Series(np.asarray(a, dtype=object)).isin(values).to_numpy()


def _value_group(a):
    return np.where(_isin(a, THREES), "3", np.where(_isin(a, TWOS), "2", "other"))


def _hold_group(a):
    return np.where(_isin(a, HOLDS), "hold", np.where(_isin(a, ("shoot2", "shoot3")), "shoot", "other"))


# (label, side, state filter on offense margin m and seconds t, option counted, grouping)
SCENARIOS = [
    ("Up 3, defending, 10 s or less", "defense", lambda d: (d.m == -3) & (d.t <= 10), "foul", None),
    ("Down 3, ball, 20-30 s", "offense", lambda d: (d.m == -3) & d.t.between(20, 30), "3", _value_group),
    ("Down 2, ball, 12 s or less", "offense", lambda d: (d.m == -2) & (d.t <= 12), "3", _value_group),
    ("Down 1, ball, 24 s or less", "offense", lambda d: (d.m == -1) & (d.t <= 24), "3", _value_group),
    ("Tied, ball, 25-40 s", "offense", lambda d: (d.m == 0) & d.t.between(25, 40), "hold", _hold_group),
    ("Up 1-3, ball, 25-40 s", "offense", lambda d: d.m.between(1, 3) & d.t.between(25, 40), "hold",
     _hold_group),
    ("Down 1-3, defending, 25-60 s", "defense", lambda d: d.m.between(1, 3) & d.t.between(25, 60), "foul",
     None),
    ("Down 4-6, defending, 60 s or less", "defense", lambda d: d.m.between(4, 6) & (d.t <= 60), "foul", None),
]


# ------------------------------------------------------------------------------ inputs
def load_inputs(refetch: bool = False) -> dict:
    if CACHE.exists() and not refetch:
        with CACHE.open("rb") as f:
            return pickle.load(f)
    t0 = time.time()
    inp = {"fit": sim_params.fetch_data(config.SEASONS)}
    inp["decisions"], inp["entries"] = decisions.load()
    inp["names"] = decisions.team_names()
    inp["games"] = usable_games()[["game_id", "season", "season_type", "home_team_id", "away_team_id"]]
    inp["team_counts"] = team.fetch_counts(GSW_SEASONS)
    log.info("read the parsed games in %.0f s", time.time() - t0)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with CACHE.open("wb") as f:
        pickle.dump(inp, f)
    return inp


def frames(inp: dict) -> dict:
    """Regular-season subsets every evaluation reuses."""
    g, es, d = inp["games"], inp["entries"], inp["decisions"]
    g_reg, es_reg, d_reg = g[g.season_type == REG], es[es.season_type == REG], d[d.season_type == REG]
    in_gsw = lambda x: x.season.isin(GSW_SEASONS)   # noqa: E731
    gsw_g = g_reg[in_gsw(g_reg) & ((g_reg.home_team_id == GSW) | (g_reg.away_team_id == GSW))]
    gsw_es = es_reg[in_gsw(es_reg) & ((es_reg.offense_team_id == GSW) | (es_reg.defense_team_id == GSW))]
    gsw_d = d_reg[in_gsw(d_reg) & ((d_reg.offense_team_id == GSW) | (d_reg.defense_team_id == GSW))]
    return {"g": g_reg, "es": es_reg, "d": d_reg, "g_season": g_reg[in_gsw(g_reg)],
            "d_season": d_reg[in_gsw(d_reg)], "gsw_g": gsw_g, "gsw_es": gsw_es, "gsw_d": gsw_d}


def _w(ids: pd.Series, mult: pd.Series | None) -> np.ndarray:
    if mult is None:
        return np.ones(len(ids))
    return ids.map(mult).fillna(0.0).to_numpy()


def _persp(V: np.ndarray, es: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Win probability for the offense and for the defense at each entry state."""
    t, m = es.t.to_numpy(), es.m.to_numpy()
    fo, fd = es.ftg_off.to_numpy().astype(int), es.ftg_def.to_numpy().astype(int)
    return V[t, M + m, 0, fo, fd], V[t, M - m, 1, fd, fo]


def _q_rows(d: pd.DataFrame, s: Solver) -> tuple[np.ndarray, np.ndarray]:
    """Action values at each decision's state: offense [n, 5] and defense [n, (defend, foul)]."""
    t, m = d.t.to_numpy(), d.m.to_numpy()
    fo, fd = d.ftg_off.to_numpy().astype(int), d.ftg_def.to_numpy().astype(int)
    q_off = s.Q_off[t, :, M + m, 0, fo, fd]
    q_def = np.stack([s.Q_defend[t, M - m, 1, fd, fo], s.Q_foul[t, M - m, 1, fd, fo]], axis=1)
    return q_off, q_def


def _tailoring(q_team: np.ndarray, q_league: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Loss, in the team's own model, from taking the league-best action instead of its own
    best; and whether the two differ."""
    qt, ql = (np.where(np.isnan(q), -np.inf, q) for q in (q_team, q_league))
    il = ql.argmax(axis=1)
    return qt.max(axis=1) - qt[np.arange(len(qt)), il], qt.argmax(axis=1) != il


def q_slices(s: Solver) -> tuple[np.ndarray, np.ndarray]:
    """Action values the dashboard needs: offense at p=0 [t, a, m, fs, fo]; defense at p=1
    [t, (defend, foul), m, fs, fo]; t = 1..120."""
    q_off = s.Q_off[1:, :, :, 0].astype(np.float32)
    q_def = np.stack([s.Q_defend[1:, :, 1], s.Q_foul[1:, :, 1]], axis=1).astype(np.float32)
    return q_off, q_def


# ------------------------------------------------------------------------------ one evaluation
def evaluate(pdict: dict, shift: dict, F: dict, mult: pd.Series | None = None, detail: bool = False):
    """Every number in the report for one parameter set. Returns (scalars, arrays, extras)."""
    params = Params.from_dict(pdict)
    S = {name: Solver(params, o, dr).solve() for name, o, dr in POLICIES}
    gp = Params.from_dict(team.apply(pdict, shift))
    G = {"Optimal": Solver(params, "optimal", "optimal", self_params=gp).solve(),
         "Real coaches": Solver(params, "coach", "coach", self_params=gp).solve()}
    out, arr = {}, {}
    ns = pdict.get("p_noshot", [0.0] * 6)
    out["noshot.t1"], out["noshot.t4"], out["noshot.t7"] = ns[1], ns[4], ns[7]

    # -- policy comparison at the first close state inside 2:00, from both teams' side
    es = F["es"]
    we, wg = _w(es.game_id, mult), _w(F["g"].game_id, mult)
    rate = we.sum() / wg.sum()            # share of games that reach a close state at 2:00
    out["entry_rate"] = rate
    b_off, b_def = _persp(S["Real coaches"].V, es)
    for name in S:
        off, dfn = _persp(S[name].V, es)
        gain = (we @ (off - b_off) + we @ (dfn - b_def)) / (2 * we.sum())
        out[f"win.{name}"] = (we @ off + we @ dfn) / (2 * we.sum())
        out[f"gain.{name}"] = gain
        out[f"wins82.{name}"] = gain * rate * GAMES
    off, dfn = _persp(S["Optimal"].V, es)
    marg = np.concatenate([es.m.to_numpy(), -es.m.to_numpy()])
    g_all = np.concatenate([off - b_off, dfn - b_def])
    w_all = np.concatenate([we, we])
    arr["gain_by_margin"] = np.array([
        (w_all[marg == k] @ g_all[marg == k]) / max(w_all[marg == k].sum(), 1e-9)
        for k in range(-SHOW_M, SHOW_M + 1)])

    # -- real decisions against the optimal policy
    team82 = 2 * wg.sum() / GAMES          # team-seasons in the sample
    sc = decisions.score(F["d"], S["Optimal"])
    lr = decisions.long_regrets(sc)
    wl = _w(lr.game_id, mult)
    side = (lr.side == "defense").to_numpy().astype(int)
    out["regret82.total"] = wl @ lr.regret.to_numpy() / team82
    out["regret82.offense"] = wl[side == 0] @ lr.regret.to_numpy()[side == 0] / team82
    out["regret82.defense"] = wl[side == 1] @ lr.regret.to_numpy()[side == 1] / team82
    idx = side * 13 * 7 + (lr.margin.to_numpy() + SHOW_M) * 7 + lr.time_bin.cat.codes.to_numpy()
    arr["regret_cells"] = np.bincount(idx, weights=wl * lr.regret.to_numpy(),
                                      minlength=2 * 13 * 7).reshape(2, 13, 7) / team82
    wd = _w(sc.game_id, mult)
    for label, sd, filt, _, _ in SCENARIOS:
        mask = (filt(sc) & (sc.off_scored if sd == "offense" else sc.def_scored)).to_numpy()
        reg = sc[f"{sd[:3]}_regret"].to_numpy()
        out[f"scen82.{label}"] = wd[mask] @ np.nan_to_num(reg[mask]) / team82

    # -- Warriors
    ge, gg = F["gsw_es"], F["gsw_g"]
    wge, wgg = _w(ge.game_id, mult), _w(gg.game_id, mult)
    is_off = (ge.offense_team_id == GSW).to_numpy()
    v = {k: np.where(is_off, *_persp(G[k].V, ge)) for k in G}
    g_rate = wge.sum() / wgg.sum()
    out["gsw.entry_rate"] = g_rate
    out["gsw.win.Optimal"] = wge @ v["Optimal"] / wge.sum()
    out["gsw.win.Real coaches"] = wge @ v["Real coaches"] / wge.sum()
    out["gsw.wins82.Optimal"] = wge @ (v["Optimal"] - v["Real coaches"]) / wge.sum() * g_rate * GAMES
    gd = F["gsw_d"]
    g_off = (gd.offense_team_id == GSW).to_numpy()
    decided = ~g_off | ~labels.defense_choice(gd)[0]            # the Warriors made the call
    (qg_off, qg_def), (ql_off, ql_def) = _q_rows(gd, G["Optimal"]), _q_rows(gd, S["Optimal"])
    lo_off, ch_off = _tailoring(qg_off, ql_off)
    lo_def, ch_def = _tailoring(qg_def, ql_def)
    wgd = _w(gd.game_id, mult) * decided
    out["gsw.tailor82"] = wgd @ np.where(g_off, lo_off, lo_def) / (wgg.sum() / GAMES)
    out["gsw.tailor_changed"] = wgd @ np.where(g_off, ch_off, ch_def) / wgd.sum()
    gsc = decisions.score(F["gsw_d"], G["Optimal"])
    glr = decisions.long_regrets(gsc)
    glr = glr[glr.team_id == GSW]
    out["gsw.regret82"] = _w(glr.game_id, mult) @ glr.regret.to_numpy() / (wgg.sum() / GAMES)
    ds = decisions.long_regrets(decisions.score(F["d_season"], S["Optimal"]))
    out["league_season.regret82"] = (_w(ds.game_id, mult) @ ds.regret.to_numpy()
                                     / (2 * _w(F["g_season"].game_id, mult).sum() / GAMES))
    lsc = decisions.score(F["gsw_d"], S["Optimal"])
    shots = (F["gsw_d"].offense_team_id == GSW).to_numpy() & gsc.off_scored.to_numpy()
    wsh = _w(F["gsw_d"].game_id, mult)[shots]
    out["gsw.opt3.gsw"] = wsh @ (_value_group(gsc.off_best[shots]) == "3") / wsh.sum()
    out["gsw.opt3.league"] = wsh @ (_value_group(lsc.off_best[shots]) == "3") / wsh.sum()

    extras = {"q_league": q_slices(S["Optimal"]), "q_gsw": q_slices(G["Optimal"])}
    if detail:
        extras.update({"S": S, "G": G, "sc": sc, "lr": lr, "gsc": gsc, "lsc": lsc, "glr": glr})
    return out, arr, extras


# ------------------------------------------------------------------------------ bootstrap
def bootstrap(inp: dict, F: dict, rates: pd.DataFrame, reps: int, seed: int, half_life: float) -> dict:
    rng = np.random.default_rng(seed)
    weights = sim_params.season_weights(config.SEASONS, half_life)
    gids = inp["games"].game_id.to_numpy()
    scal, arrs, q = [], {}, {"league": ([], []), "gsw": ([], [])}
    t0 = time.time()
    for b in range(reps):
        mult = pd.Series(rng.poisson(1.0, len(gids)).astype(float), index=gids)
        pdict = sim_params.estimate(inp["fit"], weights, game_mult=mult)
        shift = {r.stat: r.shift + rng.normal(0, r.se) for r in rates.itertuples()}
        out, arr, ex = evaluate(pdict, shift, F, mult)
        scal.append(out)
        for k, a in arr.items():
            arrs.setdefault(k, []).append(a)
        for k in q:
            q[k][0].append(ex[f"q_{k}"][0])
            q[k][1].append(ex[f"q_{k}"][1])
        if (b + 1) % 10 == 0 or b == 0:
            log.info("bootstrap %d/%d (%.1f s per refit)", b + 1, reps, (time.time() - t0) / (b + 1))
    return {"scalars": pd.DataFrame(scal), "arrays": {k: np.stack(v) for k, v in arrs.items()},
            "bands": {k: bands(np.stack(qo), np.stack(qd)) for k, (qo, qd) in q.items()},
            "reps": reps, "seed": seed}


def bands(qo: np.ndarray, qd: np.ndarray) -> dict[str, np.ndarray]:
    """95% bands and the share of refits in which each action is best, from q_slices stacked by refit."""
    best = np.where(np.isnan(qo), -np.inf, qo).argmax(axis=2)        # [rep, t, m, fs, fo]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)              # all-NaN slices = illegal actions
        lo, hi = np.nanpercentile(qo, [2.5, 97.5], axis=0).astype(np.float32)
    dlo, dhi = np.percentile(qd, [2.5, 97.5], axis=0).astype(np.float32)
    return {"q_off_lo": lo, "q_off_hi": hi, "q_def_lo": dlo, "q_def_hi": dhi,
            "p_best_off": np.stack([(best == a).mean(0) for a in range(len(OFF_ACTIONS))],
                                   axis=1).astype(np.float32),
            "p_best_def": (qd[:, :, 1] > qd[:, :, 0]).mean(0).astype(np.float32)}


def ci(boot: dict | None, key: str) -> tuple[float, float]:
    if not boot or boot["reps"] == 0:
        return (np.nan, np.nan)
    x = boot["scalars"][key].to_numpy()
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def ci_arr(boot: dict | None, key: str):
    if not boot or boot["reps"] == 0:
        return None, None
    a = boot["arrays"][key]
    return np.percentile(a, 2.5, axis=0), np.percentile(a, 97.5, axis=0)


# ------------------------------------------------------------------------------ point-only tables
def top_cells(lr: pd.DataFrame, cells: np.ndarray, boot: dict | None, n: int = 10) -> list[dict]:
    lo, hi = ci_arr(boot, "regret_cells")
    order = np.argsort(cells.ravel())[::-1][:n]
    rows = []
    for k in order:
        sd, mi, bi = np.unravel_index(k, cells.shape)
        side, margin, tb = ("offense", "defense")[sd], mi - SHOW_M, decisions.TIME_LABELS[bi]
        x = lr[(lr.side == side) & (lr.margin == margin) & (lr.time_bin == tb)]
        mis = x[x.choice != x.best].groupby(["choice", "best"]).regret.sum().sort_values(ascending=False)
        top = mis.index[0] if len(mis) else ("-", "-")
        rows.append({"side": side, "margin": margin, "time": tb, "n": len(x),
                     "wrong": float((x.choice != x.best).mean()),
                     "mistake": f"{top[0]} instead of {top[1]}",
                     "mistake_share": float(mis.iloc[0] / x.regret.sum()) if len(mis) else 0.0,
                     "wins82": float(cells[sd, mi, bi]),
                     "lo": None if lo is None else float(lo[sd, mi, bi]),
                     "hi": None if hi is None else float(hi[sd, mi, bi])})
    return rows


def scenario_rows(sc: pd.DataFrame, point: dict, boot: dict | None) -> list[dict]:
    rows = []
    for label, sd, filt, option, grp in SCENARIOS:
        x = sc[filt(sc)]
        if sd == "offense":
            x = x[x.off_scored]
            actual, best = grp(x.off_actual), grp(x.off_best)
            regret = x.off_regret
        else:
            x = x[x.def_scored]
            actual, best, regret = x.def_actual.to_numpy(), x.def_best.to_numpy(), x.def_regret
        rows.append({"label": label, "n": len(x), "option": option,
                     "coach_share": float(np.mean(actual == option)) if len(x) else np.nan,
                     "opt_share": float(np.mean(best == option)) if len(x) else np.nan,
                     "regret_pp": 100 * float(regret.mean()) if len(x) else np.nan,
                     "wins82": point[f"scen82.{label}"], "ci": ci(boot, f"scen82.{label}")})
    return rows


def clear_mistakes(lr: pd.DataFrame) -> dict:
    c = lr[lr.gap >= CLEAR_GAP]
    out = {}
    for s in ("offense", "defense"):
        x = c[c.side == s]
        out[s] = {"n": len(x), "wrong": float((x.choice != x.best).mean())}
    return out


def gsw_behavior(F: dict, ex: dict) -> dict:
    """What the Warriors actually did in clutch states, next to the rest of the league."""
    d = F["d_season"].reset_index(drop=True)
    sc_lg = decisions.score(d, ex["S"]["Optimal"])
    is_g_off, is_g_def = (d.offense_team_id == GSW).to_numpy(), (d.defense_team_id == GSW).to_numpy()
    shots = sc_lg.off_scored.to_numpy() & _isin(sc_lg.off_actual, THREES + TWOS)
    three = _value_group(sc_lg.off_actual) == "3"
    held = _isin(sc_lg.off_actual, HOLDS)
    lead = (d.m >= 0).to_numpy() & (d.t >= 24).to_numpy()
    trail_def = (d.m > 0).to_numpy() & (d.t <= 60).to_numpy() & sc_lg.def_scored.to_numpy()
    fouled = (sc_lg.def_actual == "foul").to_numpy()

    def rate(x, mask):
        return float(x[mask].mean()) if mask.any() else np.nan, int(mask.sum())
    rows = {}
    for who, off_m, def_m in (("Warriors", is_g_off, is_g_def), ("Rest of league", ~is_g_off, ~is_g_def)):
        rows[who] = {"three_share": rate(three, shots & off_m),
                     "hold_share": rate(held, sc_lg.off_scored.to_numpy() & lead & off_m),
                     "foul_trailing": rate(fouled, trail_def & def_m)}
    return rows


# ------------------------------------------------------------------------------ figures
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style.apply(plt)
    return plt


def plot_policies(point: dict, boot: dict | None, path) -> None:
    plt = _plt()
    names = [n for n, *_ in POLICIES if n != "Real coaches"]
    vals = np.array([point[f"wins82.{n}"] for n in names])
    cis = np.array([ci(boot, f"wins82.{n}") for n in names])
    fig, ax = plt.subplots(figsize=(7.5, 3.4), layout="constrained")
    y = np.arange(len(names))[::-1]
    ax.barh(y, vals, height=0.55, color=style.SERIES[0])
    if not np.isnan(cis).all():
        ax.errorbar(vals, y, xerr=[vals - cis[:, 0], cis[:, 1] - vals], fmt="none",
                    ecolor=style.TEXT, elinewidth=1, capsize=3)
    span = np.nanmax(np.abs(np.r_[vals, cis.ravel()]))
    for yi, v, lo_, hi_ in zip(y, vals, cis[:, 0], cis[:, 1], strict=True):
        if v >= 0:   # label past the whisker
            x = max(v, 0 if np.isnan(hi_) else hi_) + 0.02 * span
        else:
            x = min(v, 0 if np.isnan(lo_) else lo_) - 0.02 * span
        ax.text(x, yi, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=8,
                color=style.TEXT)
    ax.axvline(0, color=style.TEXT_2, lw=0.8)
    ax.set_yticks(y, names)
    ax.set_xlim(-1.2 * span, 1.2 * span)
    ax.set_xlabel("wins per team per 82 games, compared with real coaches")
    ax.set_title("One team switches policy at 2:00; its opponent plays like real coaches",
                 loc="left", fontsize=9)
    ax.grid(axis="x", lw=0.5)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_regret(cells: np.ndarray, path) -> None:
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, layout="constrained")
    vmax = float(cells.max())
    cm = style.cmap(style.SEQ_ORANGE, "loss")
    labels = decisions.TIME_LABELS[::-1]
    for ax, k, title in zip(axes, (0, 1), ("(a) With the ball: shoot 2, shoot 3, hold or run out",
                                            "(b) On defense: foul or defend"), strict=True):
        c = cells[k][:, ::-1]                       # time runs out to the right
        im = ax.imshow(c, origin="lower", aspect="auto", cmap=cm, vmin=0, vmax=vmax,
                       extent=[-0.5, len(labels) - 0.5, -SHOW_M - 0.5, SHOW_M + 0.5])
        for (mi, bi), val in np.ndenumerate(c):
            if val >= 0.2 * vmax:
                ax.text(bi, mi - SHOW_M, f"{val:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if val > 0.55 * vmax else style.TEXT)
        ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
        ax.set_yticks(range(-SHOW_M, SHOW_M + 1, 2))
        ax.set_title(title, loc="left")
        ax.set_xlabel("seconds left when the possession starts")
    axes[0].set_ylabel("deciding team's margin")
    fig.colorbar(im, ax=axes, shrink=0.85, label="wins lost per team per 82 games")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_gsw_shift(s_league: Solver, s_gsw: Solver, path) -> None:
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Patch

    from clutch.eval.policy import _maps
    plt = _plt()
    blue, orange, aqua = (np.array(to_rgb(c)) for c in style.SERIES[:3])
    rgb = [blue, orange, blue, orange, aqua]
    t_edges, m_edges = np.arange(0.5, 121.5), np.arange(-SHOW_M - 0.5, SHOW_M + 1.5)
    bl, gl = _maps(s_league)[("off", 0)], _maps(s_gsw)[("off", 0)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True, layout="constrained")
    for ax, (best, gap), title in ((axes[0], bl, "(a) League rates"),
                                   (axes[1], gl, "(b) Warriors rates (2023-24 to 2025-26, shrunk)")):
        img = np.stack([rgb[a] for a in best.ravel()]).reshape(*best.shape, 3)
        faded = gap < 0.0025
        img[faded] = 0.35 * img[faded] + 0.65
        ax.imshow(img.transpose(1, 0, 2), origin="lower", aspect="auto", interpolation="nearest",
                  extent=[t_edges[0], t_edges[-1], m_edges[0], m_edges[-1]])
        hold = np.isin(best, (2, 3)).astype(float)
        coll = ax.pcolor(t_edges, m_edges, np.ma.masked_where(hold.T == 0, hold.T))
        coll.set_facecolor("none")
        coll.set_edgecolor("white")
        coll.set_linewidth(0)
        coll.set_hatch("////")
        ax.set_title(title, loc="left")
        ax.set_xlabel("seconds left")
        ax.axvline(23.5, color=style.TEXT_2, lw=0.8, ls=":")
    changed = np.argwhere(bl[0] != gl[0])
    axes[1].scatter(changed[:, 0] + 1, changed[:, 1] - SHOW_M, s=5, color=style.TEXT, marker="o",
                    linewidths=0)
    axes[0].set_ylabel("team's margin (has the ball)")
    axes[0].set_yticks(range(-SHOW_M, SHOW_M + 1, 2))
    for ax in axes:
        ax.set_xlim(120.5, 0.5)
    handles = [Patch(facecolor=style.SERIES[0], label="shoot 2"),
               Patch(facecolor=style.SERIES[1], label="shoot 3"),
               Patch(facecolor=style.SERIES[0], hatch="////", edgecolor="white", label="hold, then 2"),
               Patch(facecolor=style.SERIES[1], hatch="////", edgecolor="white", label="hold, then 3"),
               Patch(facecolor=style.SERIES[2], label="run out the clock"),
               Patch(facecolor=0.35 * blue + 0.65, label="faded: options within 0.25%"),
               plt.Line2D([], [], color=style.TEXT, marker="o", lw=0, markersize=3,
                          label="changed from league")]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=8)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------------------ dashboard data
def app_tables(opt: Solver, coach: Solver, pdict: dict, band: dict | None) -> dict[str, np.ndarray]:
    """One team's file for the dashboard. Rounded (0.001 points; bands 0.01) so that 31 files stay small."""
    q_off, q_def = q_slices(opt)
    a = {"q_off": q_off, "q_def": q_def, "v_opt": opt.V[1:], "v_coach": coach.V[1:],
         "coach_off": np.asarray(pdict["policy_off"])[1:], "coach_def": np.asarray(pdict["policy_def"])[1:]}
    return {**{k: np.round(x.astype(np.float32), 5) for k, x in a.items()},
            **{k: np.round(x, 4) for k, x in (band or {}).items()}}


def export_app(pdict: dict, ex: dict, boot: dict | None, inp: dict, point: dict) -> None:
    """The league table, the real decisions and the page's text. eval/teams.py adds every team's table."""
    APP_DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(APP_DATA / "q_league.npz", **app_tables(
        ex["S"]["Optimal"], ex["S"]["Real coaches"], pdict,
        boot["bands"]["league"] if boot and boot["reps"] else None))
    d = inp["decisions"]
    fouled, known = labels.defense_choice(d)           # as scored: a chase is a foul, whatever ended it
    d = d.assign(def_action=pd.Series(np.where(fouled, "foul", "defend"), d.index).where(known))
    cols = ["season", "season_type", "t", "m", "ftg_off", "ftg_def", "offense_team_id", "defense_team_id",
            "def_action", "off_action", "first_attempt_value"]
    d[cols].assign(t=d.t.astype("int16"), m=d.m.astype("int8"), ftg_off=d.ftg_off.astype("int8"),
                   ftg_def=d.ftg_def.astype("int8")).to_parquet(APP_DATA / "decisions.parquet", index=False)
    meta = {
        "generated": date.today().isoformat(), "fit_seasons": config.SEASONS,
        "bootstrap_reps": boot["reps"] if boot else 0, "off_actions": list(OFF_ACTIONS),
        "def_actions": ["defend", "foul"],
        "headline": {"wins82_optimal": point["wins82.Optimal"], "regret82_total": point["regret82.total"]},
    }
    (APP_DATA / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


# ------------------------------------------------------------------------------ report
def _pp(x: float) -> str:
    return f"{100 * x:+.2f} pp"


def _ci_txt(c, scale: float = 1.0, fmt: str = "{:+.2f}") -> str:
    if c is None or np.isnan(c[0]):
        return "n/a"
    return f"{fmt.format(scale * c[0])} to {fmt.format(scale * c[1])}"


def write_report(point, arr, ex, boot, rates, F, inp, behavior) -> None:
    reps = boot["reps"] if boot else 0
    n_games, n_es = len(F["g"]), len(F["es"])
    lines = [
        "# Evaluation: the optimal policy against real coaches",
        "",
        f"Simulator fit on {config.SEASONS[0]} to {config.SEASONS[-1]} (recency-weighted, all games "
        "that pass the quality screen). All comparisons use regular-season games: "
        f"{n_games:,} games, of which {n_es:,} ({point['entry_rate']:.1%}) reach a close state "
        "(margin within 6) at the first possession inside 2:00 of the 4th quarter. "
        f"Intervals are 95% Poisson-bootstrap intervals over games ({reps} refits); each refit "
        "re-estimates every simulator rate, re-solves every policy and reweights the states and "
        "decisions it is evaluated on.",
        "",
        "Read every gain as *what the model says* better decisions are worth. The simulator "
        "passed the holdout calibration gate (results/VALIDATION.md), but the optimal policy is "
        "optimal for the simulator, so these are upper bounds (see Caveats).",
        "",
        "## 1. Policy comparison",
        "",
        "One team follows the policy from the first close state inside 2:00; the other team plays "
        "like real coaches (the empirical coach policy). Every entry state is evaluated from both "
        "teams' side, so \"Real coaches\" is exactly 50%.",
        "",
        "| Policy | Win % at 2:00 | vs real coaches, per close game | 95% CI | Wins per team per 82 games "
        "| 95% CI |",
        "|---|---|---|---|---|---|",
    ]
    for name, *_ in POLICIES:
        if name == "Real coaches":
            lines.append(f"| {name} | {point[f'win.{name}']:.1%} | reference | | reference | |")
            continue
        c = ci(boot, f"gain.{name}")
        lines.append(f"| {name} | {point[f'win.{name}']:.1%} | {_pp(point[f'gain.{name}'])} | "
                     f"{_ci_txt(c, 100)} pp | {point[f'wins82.{name}']:+.2f} | "
                     f"{_ci_txt(ci(boot, f'wins82.{name}'))} |")
    lines += [
        "",
        "![policy comparison](figures/policy_comparison.png)",
        "",
        "Wins per team per 82 games = gain per close game × share of games close at 2:00 × 82. "
        "\"Always shoot 2/3\" shoot right away on every possession (no holding, no running out "
        "the clock) and foul like real coaches; \"Never foul\" and \"Always foul when trailing\" "
        "change only the defense; \"Random\" picks uniformly among legal actions.",
        "",
        "**Gain of the optimal policy by the team's margin at entry** (percentage points of win "
        "probability per close game):",
        "",
        "| Margin | " + " | ".join(f"{k:+d}" for k in range(-SHOW_M, SHOW_M + 1)) + " |",
        "|---" * (2 * SHOW_M + 2) + "|",
        "| Gain | " + " | ".join(f"{100 * g:.1f}" for g in arr["gain_by_margin"]) + " |",
    ]
    lo, hi = ci_arr(boot, "gain_by_margin")
    if lo is not None:
        cells = [f"{100 * a:.1f}-{100 * b:.1f}" for a, b in zip(lo, hi, strict=True)]
        lines.append("| 95% CI | " + " | ".join(cells) + " |")

    lr = ex["lr"]
    cm = clear_mistakes(lr)
    lines += [
        "",
        "## 2. Where coaches leave wins on the table",
        "",
        "Every labeled decision in a clutch possession (last 2:00 of the 4th quarter or overtime, "
        "margin within 6) is scored against the optimal action in the same state. Its *regret* "
        "is Q\\*(best) - Q\\*(chosen): the win probability that choice gave up if the team plays "
        "optimally afterward. Summed, regrets are expected wins lost. A defense that is behind with the "
        "shot clock off and goes for the ball counts as fouling, even if a steal or a layup came before the "
        "foul. A possession that ended before anyone could tell what the defense wanted is not scored.",
        "",
        "| | Wins lost per team per 82 games | 95% CI |",
        "|---|---|---|",
        f"| All decisions | {point['regret82.total']:.2f} | "
        f"{_ci_txt(ci(boot, 'regret82.total'), fmt='{:.2f}')} |",
        f"| With the ball | {point['regret82.offense']:.2f} | "
        f"{_ci_txt(ci(boot, 'regret82.offense'), fmt='{:.2f}')} |",
        f"| On defense | {point['regret82.defense']:.2f} | "
        f"{_ci_txt(ci(boot, 'regret82.defense'), fmt='{:.2f}')} |",
        "",
        f"On clear decisions (the best action beats the next by at least {CLEAR_GAP:.0%}), coaches "
        f"chose differently from the optimal policy {cm['offense']['wrong']:.0%} of the time with the "
        f"ball (n = {cm['offense']['n']:,}) and {cm['defense']['wrong']:.0%} on defense "
        f"(n = {cm['defense']['n']:,}).",
        "",
        "The two headline numbers measure the same thing in two ways: section 1 simulates the "
        "coach policy forward from 2:00, while this section sums regrets over the decisions coaches "
        "really made, including possessions in overtime and games that only became close after "
        "2:00. In an exact model the two agree (the performance-difference identity); here they "
        f"are {point['wins82.Optimal']:.2f} and {point['regret82.total']:.2f} wins.",
        "",
        "![where wins are lost](figures/regret_map.png)",
        "",
        "### The ten costliest situations",
        "",
        "| Side | Margin | Time left | Decisions | Differ from optimal "
        "| Main mistake (share of the cell's loss) "
        "| Wins lost per team per 82 | 95% CI |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in top_cells(lr, arr["regret_cells"], boot):
        c = (r["lo"], r["hi"]) if r["lo"] is not None else None
        lines.append(f"| {r['side']} | {r['margin']:+d} | {r['time']} | {r['n']:,} | {r['wrong']:.0%} | "
                     f"{r['mistake']} ({r['mistake_share']:.0%}) | {r['wins82']:.3f} | "
                     f"{_ci_txt(c, fmt='{:.3f}')} |")
    lines += [
        "",
        "### Classic end-of-game decisions",
        "",
        "| Situation | Decisions | Option | Coaches chose it | Optimal in | Avg regret per decision "
        "| Wins lost per team per 82 | 95% CI |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in scenario_rows(ex["sc"], point, boot):
        lines.append(f"| {r['label']} | {r['n']:,} | {r['option']} | {r['coach_share']:.0%} | "
                     f"{r['opt_share']:.0%} | {r['regret_pp']:.2f} pp | {r['wins82']:.3f} | "
                     f"{_ci_txt(r['ci'], fmt='{:.3f}')} |")
    lines += [
        "",
        "\"Optimal in\" is the share of those same decisions (same states) where the optimal action "
        "is that option. For the ball, \"3\" counts a quick 3 or holding for a 3, \"hold\" counts "
        "holding for the last shot (shot clock on) against shooting now.",
        "",
    ]

    # -- Warriors
    th = rates.attrs["three_share"]
    lines += [
        "## 3. Case study: Golden State Warriors",
        "",
        f"Seasons {GSW_SEASONS[0]} to {GSW_SEASONS[-1]}. Clutch samples for one team are small, so "
        "the Warriors' shooting, free throws and offensive rebounding are measured over all minutes, "
        "shrunk toward the league (pseudo-attempts: "
        + ", ".join(f"{k} {int(v)}" for k, v in team.K.items())
        + "), and applied to the league's clutch rates as a log-odds shift. Timing, turnovers and "
        "the opponent's behavior stay league-wide.",
        "",
        "| Rate (all minutes) | Warriors | League | Shrunk | Log-odds shift | Attempts |",
        "|---|---|---|---|---|---|",
    ]
    names = {"fg2": "2-pt FG%", "fg3": "3-pt FG%", "ft": "FT%", "oreb": "Off. rebound % (missed FGs)"}
    for r in rates.itertuples():
        lines.append(f"| {names[r.stat]} | {r.team:.1%} | {r.league:.1%} | {r.shrunk:.1%} | {r.shift:+.3f} | "
                     f"{r.attempts:,} |")
    lines += [
        "",
        f"Share of field-goal attempts that are 3s (all minutes): Warriors {th['team']:.1%}, league "
        f"{th['league']:.1%}.",
        "",
        "![Warriors policy shift](figures/gsw_policy_shift.png)",
        "",
        "| | Warriors | Rest of league |",
        "|---|---|---|",
    ]
    bw, bl = behavior["Warriors"], behavior["Rest of league"]
    for key, label in (("three_share", "Clutch shot decisions that were 3s"),
                       ("hold_share", "Held for the last shot when tied or ahead, 24 s or more left"),
                       ("foul_trailing", "Fouled when trailing on defense, last 60 s")):
        lines.append(f"| {label} | {bw[key][0]:.0%} (n = {bw[key][1]}) | "
                     f"{bl[key][0]:.0%} (n = {bl[key][1]:,}) |")
    lines += [
        "",
        "| Warriors clutch shot decisions | Value | 95% CI |",
        "|---|---|---|",
        f"| Actually took a 3 | {bw['three_share'][0]:.0%} | |",
        f"| Optimal says 3, league rates | {point['gsw.opt3.league']:.0%} | "
        f"{_ci_txt(ci(boot, 'gsw.opt3.league'), 100, '{:.0f}')}% |",
        f"| Optimal says 3, Warriors rates | {point['gsw.opt3.gsw']:.0%} | "
        f"{_ci_txt(ci(boot, 'gsw.opt3.gsw'), 100, '{:.0f}')}% |",
        "",
        "| Warriors | Value | 95% CI |",
        "|---|---|---|",
        f"| Win % at 2:00 playing like real coaches (Warriors rates) | {point['gsw.win.Real coaches']:.1%} | "
        f"{_ci_txt(ci(boot, 'gsw.win.Real coaches'), 100, '{:.1f}')}% |",
        f"| Win % at 2:00, Warriors-specific optimal policy | {point['gsw.win.Optimal']:.1%} | "
        f"{_ci_txt(ci(boot, 'gsw.win.Optimal'), 100, '{:.1f}')}% |",
        f"| Wins per 82 from the Warriors-specific policy | {point['gsw.wins82.Optimal']:+.2f} | "
        f"{_ci_txt(ci(boot, 'gsw.wins82.Optimal'))} |",
        f"| Decision states where the Warriors' best action differs from the league's | "
        f"{point['gsw.tailor_changed']:.1%} | {_ci_txt(ci(boot, 'gsw.tailor_changed'), 100, '{:.1f}')}% |",
        f"| Wins per 82 lost by following the league policy instead (one-step) | "
        f"{point['gsw.tailor82']:.3f} | {_ci_txt(ci(boot, 'gsw.tailor82'), fmt='{:.3f}')} |",
        f"| Wins lost per 82 by real Warriors decisions | {point['gsw.regret82']:.2f} | "
        f"{_ci_txt(ci(boot, 'gsw.regret82'), fmt='{:.2f}')} |",
        f"| League average over the same seasons | {point['league_season.regret82']:.2f} | "
        f"{_ci_txt(ci(boot, 'league_season.regret82'), fmt='{:.2f}')} |",
        "",
        f"The Warriors reached a close state at 2:00 in {point['gsw.entry_rate']:.0%} of their "
        f"regular-season games ({len(F['gsw_es'])} of {len(F['gsw_g'])}).",
        "",
        "## Caveats",
        "",
        "- **Inside the simulator.** The optimal policy is optimal for the fitted model, and each "
        "bootstrap refit re-optimizes for its own model, so the gains are upper bounds on what a "
        "real team would get. Model error (calibration was within 1.6 pp on the holdout season) "
        "is of the same order as many of the per-decision gaps.",
        "- **Selection bias on 3s.** Make rates come from the shots teams chose to take. Teams "
        "take a 3 when a decent one is available; a policy that demands more 3s would get worse "
        "looks than the measured rate. This biases the model toward 3s where it recommends them.",
        "- **Selection bias on timing.** The same applies to tempo: quick shots are often taken "
        "because a good look appeared, and held shots end in late, contested attempts. The simulator "
        "measures them separately (a held 2 goes in about 40% of the time against 55% for other "
        "clutch 2s), which is why it prefers shooting now to holding when tied. Part of that gap is "
        "the look, not the timing.",
        "- **No-shot event.** With a few seconds left, a team that needs to score often can't get a "
        f"shot off ({point['noshot.t1']:.0%} of possessions that start with under 2 s left, "
        f"{point['noshot.t4']:.0%} with 4-5 s, {point['noshot.t7']:.0%} with 6-8 s). The simulator "
        "applies that to every policy alike, so the optimal agent gets no credit for avoiding it; a "
        "trailing team's possession that ends without a shot is not scored as a decision.",
        "- **Fouling a team that is not ahead.** The foul has to come before that team's shot. The "
        "simulator races the seconds to the foul against the seconds to the shot the team usually "
        "takes, both measured, so a defense up 3 that wants to foul gets there first about 70 to 90% "
        "of the time. How often teams try is worked back from the fouls that did come first. A try that "
        "the shot beat looks like no foul in the play-by-play and is scored that way; by the model's "
        "own race that changes the regret above by less than 1%.",
        "- **Shrinkage.** Team rates are pulled toward the league, so team-specific policies are "
        "conservative: they shift less than the raw team rates would suggest.",
        "- **What the actions leave out.** Who shoots, the matchup, timeouts, play calls and court "
        "position are not modeled; a \"shoot 2\" in the model is an average clutch 2, and both "
        "shot types are always available. With a couple of seconds left that is not true: a "
        "70-foot heave is a 3 by necessity, so the \"shoot3 instead of shoot2\" losses in the "
        "last 5 seconds are partly an artifact. Decisions the labeler cannot identify (turnovers, "
        "fouls that end a possession before a choice) are not scored. Neither are shots by a leader who is "
        "being chased for a foul with the shot clock off: in the simulator they are part of the chase "
        "(results/COACHES.md does judge them).",
        "- **Labels.** Decisions come from the play-by-play labeler (hand-audited: 97-100% "
        "precision by class on 135 possessions, audit/label_audit.csv).",
        "",
    ]
    (RESULTS / "EVALUATION.md").write_text("\n".join(lines), encoding="utf-8")


# ------------------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m clutch.eval.compare")
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--half-life", type=float, default=3.0)
    ap.add_argument("--refetch", action="store_true")
    ap.add_argument("--report-only", action="store_true", help="reuse the saved bootstrap")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    inp = load_inputs(args.refetch)
    F = frames(inp)
    weights = sim_params.season_weights(config.SEASONS, args.half_life)
    pdict = sim_params.estimate(inp["fit"], weights)
    rates = team.team_rates(inp["team_counts"], GSW, GSW_SEASONS, args.half_life)
    shift = dict(zip(rates.stat, rates["shift"], strict=True))
    t0 = time.time()
    point, arr, ex = evaluate(pdict, shift, F, detail=True)
    log.info("point estimate in %.1f s", time.time() - t0)

    if args.report_only and BOOT.exists():
        with BOOT.open("rb") as f:
            boot = pickle.load(f)
    elif args.reps > 0:
        boot = bootstrap(inp, F, rates, args.reps, args.seed, args.half_life)
        with BOOT.open("wb") as f:
            pickle.dump(boot, f)
    else:
        boot = None

    FIGS.mkdir(parents=True, exist_ok=True)
    plot_policies(point, boot, FIGS / "policy_comparison.png")
    plot_regret(arr["regret_cells"], FIGS / "regret_map.png")
    plot_gsw_shift(ex["S"]["Optimal"], ex["G"]["Optimal"], FIGS / "gsw_policy_shift.png")
    write_report(point, arr, ex, boot, rates, F, inp, gsw_behavior(F, ex))
    export_app(pdict, ex, boot, inp, point)
    log.info("wrote %s and %s", RESULTS / "EVALUATION.md", APP_DATA)


if __name__ == "__main__":
    main()
