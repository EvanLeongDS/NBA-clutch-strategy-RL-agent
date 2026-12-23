"""Learned outcome models for simulator v2: who shoots, from where, and what happens.

    python -m clutch.features.outcomes                    # fit without 2025-26, score on 2025-26
    python -m clutch.features.outcomes --include-holdout  # final fit on all ten seasons

Every model is a small (conditional) logistic regression on ratings known before the game, fit on
last-2:00 segments with recency weights. Each is scored on the held-out season against the league
averages it replaces and against LightGBM on a richer feature set.

  make      make | zone, phase, shooter, defense, home, after a timeout, everyone knows a 3 is coming
  foul      shooting foul | 2 or 3, phase, shooter
  oreb      offensive rebound | zone, both teams' rebounding
  turnover  turnover | time, margin, both teams' turnover rates
  ft        free throw | shooter
  choice    which player shoots from which zone | the five on the floor
  fouled    who is sent to the line by an intentional foul | the five on the floor
"""

from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from clutch import config
from clutch.features import lineups, players, segments
from clutch.features.segments import ZONES
from clutch.sim.params import season_weights

log = logging.getLogger(__name__)
OUT = config.PROCESSED_DIR / "outcome_models.json"
OUT_FULL = config.PROCESSED_DIR / "outcome_models_full.json"
REPORT = config.REPO_ROOT / "results" / "OUTCOME_MODELS.md"
HOLDOUT = "2025-26"
# what kind of shot it is, by timing: normal pace (more / less than 24 s on the game clock), last 5
# seconds of the game, end of the shot clock (18+ s used), within 6 s of gaining the ball live, or a
# putback within 3 s of the rebound
PHASES = ("gt24", "5_24", "le5", "late", "quick", "putback")
QUICK, PUTBACK, LATE = 6, 3, 18     # seconds
FIT_MARGIN, EVAL_MARGIN = 10, 6


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def expit(x):
    return 1 / (1 + np.exp(-x))


def phase(kind, start, end) -> np.ndarray:
    kind, start, end = np.asarray(kind), np.asarray(start, float), np.asarray(end, float)
    secs = start - end
    return np.select([(kind == "orb") & (secs <= PUTBACK), end <= 5, (start >= 24) & (secs >= LATE),
                      np.isin(kind, ("live", "side")) & (secs <= QUICK), end > 24],
                     ["putback", "le5", "late", "quick", "gt24"], "5_24")


def load_frame(seasons: list[str], half_life: float = 3.0, before: str | None = None) -> dict:
    """Segments joined with ratings as of each game. Shrinkage constants use games before `before`."""
    asof = pd.read_parquet(players.PLAYERS)
    logs = pd.read_parquet(players.LOGS)
    shrink = players.fit_shrinkage(asof, logs, before or "2100-01-01")
    rates = players.rates(asof, shrink)
    team = players.team_ratings(pd.read_parquet(players.TEAMS))
    seg = segments.load()
    seg = seg[seg.season.isin(seasons) & (seg.m.abs() <= FIT_MARGIN)].copy()
    seg = seg.rename(columns={"person": "person_id"})
    seg["w"] = seg.season.map(season_weights([s for s in seasons if s != HOLDOUT] or seasons, half_life)
                              ).fillna(1.0)
    seg["phase"] = phase(seg.kind, seg.start, seg.end)
    seg["v1_cell"] = np.select([seg.phase.isin(["le5", "late"]), seg.end > 24], [seg.phase, "gt24"], "5_24")
    seg["need3"] = ((seg.m == -3) & (seg.end <= 24)).astype(float)
    seg["ato"] = (seg.kind == "ato").astype(float)
    seg["home"] = np.where(seg.offense_is_home, 0.5, -0.5)
    t = team.drop_duplicates(["team_id", "game_id"])
    seg = seg.merge(t[["team_id", "game_id", "t_oreb", "t_tov"]], left_on=["offense_team_id", "game_id"],
                    right_on=["team_id", "game_id"], how="left").drop(columns="team_id")
    seg = seg.merge(t[["team_id", "game_id", "t_dreb", "t_d_tov", *[f"t_d_{z}" for z in ZONES]]],
                    left_on=["defense_team_id", "game_id"], right_on=["team_id", "game_id"],
                    how="left").drop(columns="team_id")
    r = rates.drop_duplicates(["person_id", "game_id"]).drop(columns="team_id")
    seg = seg.merge(r, left_on=["person_id", "game_id"], right_on=["person_id", "game_id"], how="left")
    return {"seg": seg.fillna({c: 0.0 for c in seg if c.startswith("t_")}), "rates": rates, "shrink": shrink}


# ------------------------------------------------------------------ logistic models
def _dummies(df: pd.DataFrame, cells: list[tuple[str, str]], a: str, b: str) -> np.ndarray:
    key = list(zip(df[a], df[b], strict=True))
    idx = {c: i for i, c in enumerate(cells)}
    x = np.zeros((len(df), len(cells)))
    for i, k in enumerate(key):
        if k in idx:
            x[i, idx[k]] = 1.0
    return x


class Logistic:
    """Ridge logistic regression with named features. Main effects are entered scaled up (x3), so the
    ridge falls mostly on the cells, which shrink toward their parent when sparse."""

    def __init__(self, names: list[str], ridge: float = 1.0):
        self.names, self.ridge, self.coef, self.intercept = names, ridge, None, 0.0

    def fit(self, x, y, w):
        x, y, w = np.asarray(x, float), np.asarray(y, float), np.asarray(w, float)

        def f(b):
            z = b[0] + x @ b[1:]
            r = w * (expit(z) - y)
            loss = (w * (np.logaddexp(0, z) - y * z)).sum() + self.ridge * (b[1:] @ b[1:]) / 2
            return loss, np.r_[r.sum(), x.T @ r + self.ridge * b[1:]]

        b = minimize(f, np.zeros(x.shape[1] + 1), jac=True, method="L-BFGS-B", options={"maxiter": 2000}).x
        self.coef, self.intercept = b[1:], float(b[0])
        return self

    def predict(self, x):
        return expit(self.intercept + x @ self.coef)

    def to_dict(self):
        return {"intercept": self.intercept, **dict(zip(self.names, map(float, self.coef), strict=True))}


MAKE_CELLS = [(z, p) for z in ZONES for p in PHASES]
FOUL_CELLS = [(v, p) for v in ("2", "3") for p in PHASES]


def make_x(d: pd.DataFrame, shrink: dict) -> tuple[np.ndarray, list[str]]:
    zone = d.zone.to_numpy()
    three = np.isin(zone, ("corner3", "above3"))
    own = np.zeros(len(d))
    dfn = np.zeros(len(d))
    for z in ZONES:
        k = zone == z
        own[k] = logit(d[f"p_{z}"].to_numpy()[k]) - logit(shrink[z]["league"])
        dfn[k] = d[f"t_d_{z}"].to_numpy()[k]
    own = np.nan_to_num(own)
    cells = _dummies(d, MAKE_CELLS, "zone", "phase")
    main = np.stack([(zone == z).astype(float) for z in ZONES], 1)
    x = np.column_stack([main * 3, cells, own * ~three, own * three, dfn * ~three, dfn * three, d.home,
                         d.ato * ~three, d.ato * three, d.need3 * three])
    names = [f"zone_{z}" for z in ZONES] + [f"{z}|{p}" for z, p in MAKE_CELLS] + [
        "own2", "own3", "def2", "def3", "home", "ato2", "ato3", "need3"]
    return x, names


def foul_x(d: pd.DataFrame, shrink: dict) -> tuple[np.ndarray, list[str]]:
    three = (d.value == 3).to_numpy()
    own = np.nan_to_num(logit(d.p_sf.to_numpy()) - logit(shrink["sf"]["league"]))
    cells = _dummies(d.assign(vs=np.where(three, "3", "2")), FOUL_CELLS, "vs", "phase")
    x = np.column_stack([~three * 3.0, three * 3.0, cells, own * ~three, own * three, d.ato, d.need3 * three])
    names = ["v_2", "v_3", *[f"{v}|{p}" for v, p in FOUL_CELLS], "own2", "own3", "ato", "need3"]
    return x, names


def oreb_x(d: pd.DataFrame, shrink: dict | None = None) -> tuple[np.ndarray, list[str]]:
    main = np.stack([(d.zone == z).to_numpy(float) for z in ZONES], 1)
    x = np.column_stack([main * 3, d.t_oreb, d.t_dreb, d.phase == "putback"])
    return x.astype(float), [*[f"zone_{z}" for z in ZONES], "off", "def", "putback"]


def tov_x(d: pd.DataFrame, shrink: dict | None = None) -> tuple[np.ndarray, list[str]]:
    band = pd.cut(d.m, [-99, -4, -1, 0, 3, 99], labels=False).to_numpy()
    sc_off = (d.start < 24).to_numpy()
    cells = np.stack([((band == b) & (sc_off == s)).astype(float) for s in (False, True)
                      for b in range(5)], 1)
    x = np.column_stack([cells, d.t_tov, d.t_d_tov, d.ato, d.kind == "orb"])
    names = [f"m{b}|{'off' if s else 'on'}" for s in (False, True) for b in range(5)] + [
        "off", "def", "ato", "orb"]
    return x.astype(float), names


# ------------------------------------------------------------------ conditional logits over the lineup
def lineup_frame(seg: pd.DataFrame, rates: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    """The five offensive players at each segment: ratings array [n, 5, k] for segments with a full
    lineup. Returns it with the matching rows of seg."""
    lu = lineups.load()
    lu = lu[lu.n == 5].drop_duplicates(["game_id", "poss_num", "team_id"])
    d = seg.merge(lu, left_on=["game_id", "poss_num", "offense_team_id"],
                  right_on=["game_id", "poss_num", "team_id"], suffixes=("", "_lu"))
    cols = [f"v_{z}" for z in ZONES] + ["use", "p_ft"]
    key = rates.drop_duplicates(["person_id", "game_id"]).set_index(["person_id", "game_id"])[cols]
    five = []
    for i in range(1, 6):
        five.append(key.reindex(pd.MultiIndex.from_arrays([d[f"p{i}"], d.game_id])).to_numpy())
    arr = np.stack(five, 1)
    ok = ~np.isnan(arr).any(axis=(1, 2))
    return arr[ok], d[ok].reset_index(drop=True)


def star_of(use: np.ndarray) -> np.ndarray:
    return use.argmax(axis=1)


def choice_features(arr: np.ndarray, zones: tuple[int, int], late: np.ndarray) -> np.ndarray:
    """[n, 10 options (player, zone), features] for the choice of shooter and zone within 2s or 3s."""
    n = len(arr)
    use = arr[:, :, 4]
    star = np.zeros((n, 5))
    star[np.arange(n), star_of(use)] = 1.0
    f = []
    for zi, z in enumerate(zones):
        vol = np.log(arr[:, :, z] + 0.1)
        u = np.log(use + 1.0)
        f.append(np.stack([np.full((n, 5), float(zi)), vol, u, star, star * late[:, None],
                           zi * star, zi * late[:, None] * np.ones((1, 5))], -1))
    return np.concatenate(f, 1)


CHOICE_NAMES = ["zone2", "volume", "use", "star", "star_late", "zone2_star", "zone2_late"]
FOULED_NAMES = ["use", "ft", "star"]


def fouled_features(arr: np.ndarray) -> np.ndarray:
    use = arr[:, :, 4]
    star = np.zeros(use.shape)
    star[np.arange(len(arr)), star_of(use)] = 1.0
    return np.stack([np.log(use + 1.0), logit(arr[:, :, 5]) - 1.25, star], -1)


def softmax_probs(x: np.ndarray, beta: np.ndarray) -> np.ndarray:
    s = x @ beta
    s = np.exp(s - s.max(axis=1, keepdims=True))
    return s / s.sum(axis=1, keepdims=True)


def fit_choice(x: np.ndarray, y: np.ndarray, w: np.ndarray, ridge: float = 1.0) -> np.ndarray:
    def f(b):
        p = softmax_probs(x, b)
        ll = (w * np.log(p[np.arange(len(y)), y])).sum() - ridge * (b @ b) / 2
        g = np.einsum("n,nf->f", w, x[np.arange(len(y)), y] - np.einsum("no,nof->nf", p, x)) - ridge * b
        return -ll, -g
    return minimize(f, np.zeros(x.shape[2]), jac=True, method="L-BFGS-B").x


# ------------------------------------------------------------------ fit everything
def _rows(seg: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, np.ndarray]]:
    shot = seg[seg.outcome == "shot"]
    open_ = shot[~shot.fouled & shot.zone.notna()]
    # a miss at the buzzer is logged as a "team rebound" for the offense (83% in the last second against
    # about 33% earlier), so the final 3 seconds say nothing about rebounding
    miss = open_[~open_.made & open_.oreb.notna() & (open_.end >= 3)]
    tried = seg[seg.outcome.isin(["shot", "turnover"])]
    return {"make": (open_, open_.made.to_numpy(float)), "foul": (shot, shot.fouled.to_numpy(float)),
            "oreb": (miss, miss.oreb.to_numpy(float)),
            "turnover": (tried, (tried.outcome == "turnover").to_numpy(float))}


BUILDERS = {"make": make_x, "foul": foul_x, "oreb": oreb_x, "turnover": tov_x}
BASE_CELLS = {   # the league-average lookup each model replaces (simulator v1's cells)
    "make": lambda d: d.value.astype(str) + d.v1_cell,
    "foul": lambda d: d.value.astype(str) + d.v1_cell,
    "oreb": lambda d: d.value.astype(str),
    "turnover": lambda d: (d.start < 24).astype(str) + np.sign(d.m).astype(str),
}
GBM_EXTRA = ["secs", "start", "end", "m"]    # what LightGBM sees on top of the small model's inputs


def free_throws(seasons: list[str], rates: pd.DataFrame) -> pd.DataFrame:
    ev = pd.read_parquet(config.PROCESSED_DIR / "events.parquet",
                         columns=["game_id", "person_id", "period", "clock", "ft_kind", "ft_foul_subtype",
                                  "shot_made", "score_home", "score_away"],
                         filters=[("etype", "=", "ft"), ("period", ">=", 4), ("clock", "<=", 120)])
    ev = ev[(ev.ft_kind == "normal") & ((ev.score_home - ev.score_away).abs() <= EVAL_MARGIN + 2)]
    ev["person_id"] = ev.person_id.astype("int64")
    g = segments.usable_games()[["game_id", "season"]]
    r = rates.drop_duplicates(["person_id", "game_id"])[["person_id", "game_id", "p_ft"]]
    ev = ev.merge(g[g.season.isin(seasons)], on="game_id").merge(r, on=["person_id", "game_id"])
    ev["take"] = (ev.ft_foul_subtype != "Shooting").astype(float)
    return ev


def fit_all(frame: dict, seasons: list[str], half_life: float = 3.0) -> dict:
    seg, shrink = frame["seg"], frame["shrink"]
    tr = seg[seg.season.isin(seasons)]
    fitted: dict = {"glm": {}}
    for name, (d, y) in _rows(tr).items():
        x, names = BUILDERS[name](d, shrink)
        fitted["glm"][name] = Logistic(names, ridge=3.0 if name in ("make", "foul") else 1.0).fit(x, y, d.w)
    ft = free_throws(seasons, frame["rates"])
    w = ft.season.map(season_weights(seasons, half_life))
    fitted["glm"]["ft"] = Logistic(["own", "take"], ridge=0.1).fit(
        np.column_stack([logit(ft.p_ft) - logit(shrink["ft"]["league"]), ft["take"]]), ft.shot_made, w)

    arr, d = lineup_frame(tr[(tr.outcome == "shot") & (tr.phase != "putback")], frame["rates"])
    five = d[[f"p{i}" for i in range(1, 6)]].to_numpy()
    who = (five == d.person_id.to_numpy()[:, None])
    fitted["choice"] = {}
    late = d.phase.isin(["late", "le5"]).to_numpy(float)
    for v, zs in ((2, (0, 1)), (3, (2, 3))):
        k = (who.any(1) & d.zone.isin([ZONES[z] for z in zs])).to_numpy()
        y = who[k].argmax(1) + 5 * (d.zone[k] == ZONES[zs[1]]).to_numpy(int)
        fitted["choice"][v] = fit_choice(choice_features(arr[k], zs, late[k]), y, d.w.to_numpy()[k])
    arr, d = lineup_frame(tr[tr.intentional & (tr.person_id > 0)], frame["rates"])
    who = d[[f"p{i}" for i in range(1, 6)]].to_numpy() == d.person_id.to_numpy()[:, None]
    k = who.any(1)
    fitted["fouled"] = fit_choice(fouled_features(arr[k]), who[k].argmax(1), d.w.to_numpy()[k])
    return fitted


# ------------------------------------------------------------------ held-out scoring
def _ll(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _boot(diff: np.ndarray, games: np.ndarray, reps: int = 2000) -> tuple[float, float]:
    """95% interval of the mean difference, resampling whole games."""
    g, inv = np.unique(games, return_inverse=True)
    s, n = np.bincount(inv, diff), np.bincount(inv)
    idx = np.random.default_rng(0).integers(0, len(g), (reps, len(g)))
    return tuple(np.quantile(s[idx].sum(1) / n[idx].sum(1), [0.025, 0.975]))


def score(frame: dict, fitted: dict, train: list[str]) -> pd.DataFrame:
    import lightgbm as lgb
    seg, shrink = frame["seg"], frame["shrink"]
    tr, te = _rows(seg[seg.season.isin(train)]), _rows(seg[(seg.season == HOLDOUT)
                                                           & (seg.m.abs() <= EVAL_MARGIN)])
    rows = []

    def add(name, base, model, gbm, games, n):
        lo, hi = _boot(base - model, games)
        rows.append({"name": name, "held-out rows": n, "league average": base.mean(), "model": model.mean(),
                     "gain": (base - model).mean(), "lo": lo, "hi": hi,
                     "LightGBM": np.nan if gbm is None else gbm.mean()})

    for name in BUILDERS:
        (d, y), (e, ye) = tr[name], te[name]
        cell = BASE_CELLS[name](d)
        near = (d.m.abs() <= EVAL_MARGIN).to_numpy()
        rate = (pd.Series(y * d.w.to_numpy())[near].groupby(cell.to_numpy()[near]).sum()
                / pd.Series(d.w.to_numpy())[near].groupby(cell.to_numpy()[near]).sum())
        base = BASE_CELLS[name](e).map(rate).fillna(np.average(y, weights=d.w)).to_numpy(float)
        extra = [c for c in GBM_EXTRA if name != "turnover" or c in ("start", "m")]   # not the outcome
        g = lgb.LGBMClassifier(n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=200,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5,
                               n_jobs=4, verbose=-1, random_state=0)
        xt, x = BUILDERS[name](d, shrink)[0], BUILDERS[name](e, shrink)[0]
        g.fit(np.column_stack([xt, d[extra]]), y, sample_weight=d.w)
        add(name, _ll(base, ye), _ll(fitted["glm"][name].predict(x), ye),
            _ll(g.predict_proba(np.column_stack([x, e[extra]]))[:, 1], ye), e.game_id.to_numpy(), len(e))

    ft = free_throws([HOLDOUT], frame["rates"])
    ft_tr = free_throws(train, frame["rates"])
    base = np.full(len(ft), np.average(ft_tr.shot_made.astype(float),
                                       weights=ft_tr.season.map(season_weights(train, 3.0))))
    y = ft.shot_made.to_numpy(float)
    x = np.column_stack([logit(ft.p_ft) - logit(shrink["ft"]["league"]), ft["take"]])
    add("ft", _ll(base, y), _ll(fitted["glm"]["ft"].predict(x), y), None, ft.game_id.to_numpy(), len(ft))

    hold = seg[(seg.season == HOLDOUT) & (seg.m.abs() <= EVAL_MARGIN)]
    arr, d = lineup_frame(hold[(hold.outcome == "shot") & (hold.phase != "putback")], frame["rates"])
    who = d[[f"p{i}" for i in range(1, 6)]].to_numpy() == d.person_id.to_numpy()[:, None]
    late = d.phase.isin(["late", "le5"]).to_numpy(float)
    trs = seg[seg.season.isin(train) & (seg.outcome == "shot")]
    b_all, m_all, g_all = [], [], []
    for v, zs in ((2, (0, 1)), (3, (2, 3))):
        k = (who.any(1) & d.zone.isin([ZONES[z] for z in zs])).to_numpy()
        second = (d.zone[k] == ZONES[zs[1]]).to_numpy(int)
        y = who[k].argmax(1) + 5 * second
        p = softmax_probs(choice_features(arr[k], zs, late[k]), fitted["choice"][v])
        z_share = (trs[trs.value == v].zone == ZONES[zs[1]]).mean() / trs[trs.value == v].zone.notna().mean()
        b_all.append(-np.log(np.where(second == 1, z_share, 1 - z_share) / 5))   # any of the five alike
        m_all.append(-np.log(p[np.arange(len(y)), y]))
        g_all.append(d.game_id.to_numpy()[k])
    add("choice", np.concatenate(b_all), np.concatenate(m_all), None, np.concatenate(g_all),
        sum(map(len, b_all)))
    arr, d = lineup_frame(hold[hold.intentional & (hold.person_id > 0)], frame["rates"])
    who = d[[f"p{i}" for i in range(1, 6)]].to_numpy() == d.person_id.to_numpy()[:, None]
    k = who.any(1)
    p = softmax_probs(fouled_features(arr[k]), fitted["fouled"])
    y = who[k].argmax(1)
    add("fouled", np.full(k.sum(), np.log(5)), -np.log(p[np.arange(len(y)), y]), None,
        d.game_id.to_numpy()[k], int(k.sum()))
    out = pd.DataFrame(rows)
    out["beats"] = out.gain > 0
    return out.set_index("name")


LABELS = {"make": "Shot goes in", "foul": "Shooting foul", "oreb": "Offensive rebound",
          "turnover": "Turnover", "ft": "Free throw", "choice": "Who shoots, from where",
          "fouled": "Who gets fouled on purpose"}


def to_dict(fitted: dict, frame: dict, seasons: list[str]) -> dict:
    return {"glm": {k: m.to_dict() for k, m in fitted["glm"].items()},
            "choice": {str(v): dict(zip(CHOICE_NAMES, map(float, b), strict=True))
                       for v, b in fitted["choice"].items()},
            "fouled": dict(zip(FOULED_NAMES, map(float, fitted["fouled"]), strict=True)),
            "shrink": frame["shrink"], "meta": {"fit_seasons": seasons}}


def write_report(s: pd.DataFrame, m: dict) -> None:
    g = m["glm"]["make"]
    rows = ["| Model | Held-out rows | League average | Model | Gain (95% interval) | LightGBM |",
            "|---|---|---|---|---|---|"]
    for k, r in s.iterrows():
        gbm = "" if np.isnan(r["LightGBM"]) else f"{r['LightGBM']:.4f}"
        rows.append(f"| {LABELS[k]} | {r['held-out rows']:,} | {r['league average']:.4f} | "
                    f"{r['model']:.4f} | "
                    f"{r['gain']:+.4f} ({r.lo:+.4f} to {r.hi:+.4f}) | {gbm} |")
    n_ok, clear = int(s.beats.sum()), int((s.lo > 0).sum())
    lines = [
        "# Outcome models (week 4)", "",
        f"**{n_ok} of {len(s)} models beat the league average on held-out log loss; for {clear} of them the "
        "95% interval excludes zero.**", "",
        f"Fit on {m['meta']['fit_seasons'][0]} to {m['meta']['fit_seasons'][-1]}, scored on {HOLDOUT}: last "
        "2:00 of the 4th quarter and overtime, score within 6. Lower log loss is better. Every rating uses "
        "only games played before the one being predicted. \"League average\" is the lookup simulator v1 "
        "uses "
        "(for the last two rows, each of the five players equally likely). Intervals resample whole games.",
        "", *rows, "",
        "LightGBM gets the same inputs plus the exact clock, seconds elapsed and margin. It is the check on "
        "whether the small models miss something. The simulator uses the small models because every effect "
        "can be read, and carries over to lineups that never played together.", "",
        "Rebounds are fit without the final 3 seconds: a miss at the buzzer is logged as a default \"team "
        "rebound\" for the offense (83% in the last second, against about 33% earlier). Simulator v1 did not "
        "exclude these, so its offensive-rebound rates are a little high (38% after a 2, 35% after a 3).", "",
        "## What the shot model learned", "",
        "| Effect (log-odds) | |", "|---|---|",
        f"| Shooter's own rating, 2s / 3s (1 = taken at face value) | {g['own2']:.2f} / {g['own3']:.2f} |",
        f"| Opponent's defense, 2s / 3s | {g['def2']:.2f} / {g['def3']:.2f} |",
        f"| Home rather than away | {g['home']:+.3f} |",
        f"| After a timeout, 2s / 3s | {g['ato2']:+.3f} / {g['ato3']:+.3f} |",
        f"| Down exactly 3 late (the defense knows a 3 is coming) | {g['need3']:+.3f} |", "",
        "Lineups are rebuilt from substitutions (`python -m clutch.features.lineups check` compares them "
        "with "
        "the official rotations for 150 random games: all five players match in 98.0% of team-possessions).",
        ""]
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m clutch.features.outcomes")
    ap.add_argument("--include-holdout", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    train = [s for s in config.SEASONS if args.include_holdout or s != HOLDOUT]
    frame = load_frame(config.SEASONS, before=None if args.include_holdout else "2025-10-01")
    fitted = fit_all(frame, train)
    m = to_dict(fitted, frame, train)
    (OUT_FULL if args.include_holdout else OUT).write_text(json.dumps(m))
    log.info("fit on %d seasons", len(train))
    if not args.include_holdout:
        s = score(frame, fitted, train)
        write_report(s, m)
        print(s.drop(columns=["beats"]).round(4).to_string())
        print({k: round(v, 3) for k, v in m["glm"]["make"].items()})
        print({k: round(v, 3) for k, v in m["glm"]["foul"].items()})
        print(m["glm"]["ft"], m["glm"]["oreb"], m["choice"], m["fouled"], sep="\n")


if __name__ == "__main__":
    main()
