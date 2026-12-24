"""How every team and coach handles the last two minutes, for the dashboard.

    python -m clutch.eval.coaches build      # -> app/data/clutch_{decisions,games}.parquet, coaches.json
    python -m clutch.eval.coaches report     # -> results/COACHES.md

Every labeled decision (eval/decisions.py) is scored against the best action in the same state. Next to
what the choice gave up stands what the average coach gives up in that state, so nobody is marked down for
facing harder situations. Three things differ from eval/compare.py, to be fair to single coaches:
  - A defense that is tied or ahead late and uses its foul to give is credited with fouling. The labels only
    look for deliberate fouls by teams that are behind or up 3, so it would count as having defended.
  - A possession that starts with 3 seconds or less is not scored: there is no time to choose. Most shots are
    3s whatever the score (53 to 70% when tied or down 1 or 2, against about 40% from 4 seconds on), and a
    defense up 3 fouls 1, 8 and 16% of the time with 1, 2 and 3 seconds left, against 31% with 4.
  - A team that is ahead with the shot clock off and shoots is compared with keeping the ball from that second
    on, at the rate such shots go in (LATE_SHOTS): nearly always for a dunk, 2 times in 3 for a layup when up
    1 or 2. In the simulator these shots are something that happens during a chase, not a choice.
The season being played is included, scored by the model fit on the completed ones.
Needs no database. The ranking itself is computed in app/coaching.py, from these files.
"""

from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd

from clutch import config
from clutch.eval import decisions
from clutch.features import coaches, labels
from clutch.sim.model import CHASE_T, M, Params, Solver, chase_weights

log = logging.getLogger(__name__)
P, APP_DATA = config.PROCESSED_DIR, config.REPO_ROOT / "app" / "data"
REG = "Regular Season"
FORCED = 3                    # seconds: too little time to choose a shot
# shots by leaders with the shot clock off and 4+ seconds left, 2016-17 to 2025-26 (tests/test_coaches.py
# recounts them): lead -> {kind: (share of these shots, P(fouled on the shot), make rate if not fouled)}
LATE_SHOTS = {
    "1-2": {"dunk": (0.45, 0.0, 1.00), "layup": (0.52, 0.32, 0.67), "jumper": (0.03, 0.0, 0.40)},
    "3+": {"dunk": (0.54, 0.0, 0.97), "layup": (0.40, 0.32, 0.85), "jumper": (0.06, 0.0, 0.40)}}


def used_foul_to_give(d: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Tied or ahead (but not by 3) with a foul to give and the shot clock off; and used it before a shot."""
    could = (d.ftg_def == 1) & (d.m <= 0) & (d.m != -3) & (d.start_clock < 24)
    before = d.first_def_foul_before_fga.astype("boolean").fillna(False).astype(bool)
    return could, (could & before & d.first_def_foul_subtype.isin(labels.ON_PURPOSE)
                   & (d.first_def_foul_ftg.fillna(0) > 0))


def protecting(d: pd.DataFrame) -> np.ndarray:
    """The offense is ahead and the shot clock is off, so it never has to shoot."""
    return labels.chase_state(d.t, d.m)


def shot_kinds(d: pd.DataFrame, suffix: str = "") -> pd.Series:
    """dunk, layup or jumper, for the first shot of every possession where the leader did not have to shoot.
    A 2 that drew a foul has no shot in the play-by-play: a layup, like most of them."""
    kind = pd.Series(pd.NA, d.index, "string")
    x = d[protecting(d) & d.off_action.isin(["shoot2", "shoot3", "hold"])]
    e = pd.read_parquet(P / f"events{suffix}.parquet",
                        columns=["game_id", "poss_num", "clock", "subtype", "shot_distance"],
                        filters=[("etype", "=", "fg"), ("game_id", "in", list(x.game_id.unique()))])
    e = e.drop_duplicates(["game_id", "poss_num", "clock"]).rename(columns={"clock": "first_attempt_clock"})
    y = x.reset_index().merge(e, how="left", on=["game_id", "poss_num", "first_attempt_clock"])
    three = (y.first_attempt_value == 3).to_numpy()
    kind[y["index"]] = np.select([y.subtype.str.contains("Dunk", na=False), three | (y.shot_distance > 5)],
                                 ["dunk", "jumper"], "layup")
    return kind


def leader_shot(s: Solver, u, kind: str, m, fo, fd) -> np.ndarray:
    """Win probability of a leader that shoots with u seconds left. u, m, fo, fd: arrays."""
    big = m >= 3
    q, f = (np.where(big, *(LATE_SHOTS[g][kind][i] for g in ("3+", "1-2"))) for i in (1, 2))
    after = lambda k, fd: s.V[u, M + m + k, 1, fo, fd]                                      # noqa: E731
    left, ft, o = np.maximum(u - 2, 0), s.p.ft_pct, s.p.oreb[2]
    miss = o * s.V[left, M + m, 0, fo, fd] + (1 - o) * s.V[left, M + m, 1, fo, fd]
    line = (1 - ft) ** 2 * after(0, 0) + 2 * ft * (1 - ft) * after(1, 0) + ft ** 2 * after(2, 0)
    return q * line + (1 - q) * (f * after(2, fd) + (1 - f) * miss)


def early_shot_cost(s: Solver, u, kind: str, m, fo, fd) -> np.ndarray:
    """Win probability lost by shooting with u seconds left instead of keeping the ball, which usually means
    being fouled."""
    return np.maximum(s.V[u, M + m, 0, fo, fd] - leader_shot(s, u, kind, m, fo, fd), 0.0)


def usual_shot_cost(s: Solver, t: int, m: int, fo: int, fd: int) -> float:
    """What the average leader gives up here by shooting early: how often the simulator's chases end in a
    shot, second by second, times the cost, among possessions where it was not fouled first."""
    w, out = chase_weights(s.p.chase[np.searchsorted(CHASE_T, t), int(m >= 4)], t)
    n = w.shape[1] - 1
    u, chased = np.maximum(t - np.arange(1, n + 1), 0), s.p.policy_def[t, M + m, fd]
    kinds = LATE_SHOTS["3+" if m >= 3 else "1-2"]
    z = np.full(n, m), np.full(n, fo), np.full(n, fd)
    cost = sum(share * early_shot_cost(s, u, k, *z) for k, (share, _, _) in kinds.items())
    shot = chased * w[2, 1:]
    return float(shot @ cost / (shot.sum() + chased * out + 1 - chased))


def score_protecting(x: pd.DataFrame, average: np.ndarray, s: Solver) -> np.ndarray:
    """Score the offense's choices when it is ahead with the shot clock off. Changes x, returns average."""
    shot = x.off_action.isin(["shoot2", "shoot3", "hold"])
    i = np.flatnonzero(protecting(x) & (shot | (x.off_action == "run_out_clock")))
    y, average = x.iloc[i], average.copy()
    t, m, fo, fd = (y[c].to_numpy().astype(int) for c in ("t", "m", "ftg_off", "ftg_def"))
    states = np.stack([t, m, fo, fd], 1)
    each, back = np.unique(states, axis=0, return_inverse=True)
    average[i] = np.array([usual_shot_cost(s, *map(int, k)) for k in each])[back.ravel()] if len(i) else 0.0
    u = np.clip(np.floor(y.first_attempt_clock.fillna(0)), 0, t).to_numpy().astype(int)
    kind = y.shot_kind if "shot_kind" in y else pd.Series("layup", y.index)
    cost = np.zeros(len(y))
    for k in ("dunk", "layup", "jumper"):
        j = (shot.iloc[i] & (kind == k)).to_numpy(dtype=bool)
        cost[j] = early_shot_cost(s, u[j], k, m[j], fo[j], fd[j])
    actual = np.where(shot.iloc[i], np.where(y.first_attempt_value == 3, "shoot3", "shoot2"), "run_out")
    for col, value in (("off_scored", True), ("off_actual", actual), ("off_gap", cost), ("off_regret", cost),
                       ("off_best", np.where(cost > 0, "run_out", actual))):
        x.iloc[i, x.columns.get_loc(col)] = value
    return average


def average_regret(d: pd.DataFrame, s: Solver) -> tuple[np.ndarray, np.ndarray]:
    """What the average coach gives up in each state: (offense, defense)."""
    t, m = d.t.to_numpy(), d.m.to_numpy()
    fo, fd = d.ftg_off.to_numpy().astype(int), d.ftg_def.to_numpy().astype(int)
    q = s.Q_off[t, :, M + m, 0, fo, fd]
    legal = ~np.isnan(q)
    pi = np.where(legal, s.p.policy_off[t, M + m], 0.0)
    pi /= pi.sum(1, keepdims=True)
    off = np.nanmax(q, 1) - (pi * np.where(legal, q, 0.0)).sum(1)
    qd, qf = s.Q_defend[t, M - m, 1, fd, fo], s.Q_foul[t, M - m, 1, fd, fo]
    could, did = used_foul_to_give(d)
    foul = np.where(could, did.sum() / max(could.sum(), 1), s.p.policy_def[t, M + m, fd])
    return off, np.maximum(qd, qf) - (foul * qf + (1 - foul) * qd)


def score(d: pd.DataFrame, s: Solver) -> pd.DataFrame:
    """One row per scored decision, seen from the team that made it (`m` is its own margin)."""
    x = decisions.score(d.assign(def_action=d.def_action.mask(used_foul_to_give(d)[1], "foul_to_give")), s)
    off, dfn = average_regret(x, s)
    off, time = score_protecting(x, off, s), x.t > FORCED
    x["ftg"] = x.ftg_def                                    # the defense has a foul to give
    same, keep = ["game_id", "season", "season_type", "t", "ftg"], x.off_scored & time
    seen = time & x.def_scored
    a, b = x[keep], x[seen]
    return pd.concat([
        a[same].assign(ball=True, team_id=a.offense_team_id, m=a.m, choice=a.off_actual, best=a.off_best,
                       gap=a.off_gap, regret=a.off_regret, average=off[keep]),
        b[same].assign(ball=False, team_id=b.defense_team_id, m=-b.m, choice=b.def_actual, best=b.def_best,
                       gap=b.def_gap, regret=b.def_regret, average=dfn[seen])], ignore_index=True)


def close_games(d: pd.DataFrame, e: pd.DataFrame, coach: Solver) -> pd.DataFrame:
    """Two rows per game that was within 6 at 2:00: the result, the win probability two average coaches would
    have from there, and points and possessions in the clutch (last 2:00 and overtime, within 6)."""
    t, m, fo, fd = (e[c].to_numpy().astype(int) for c in ("t", "m", "ftg_off", "ftg_def"))
    v = coach.V[t, M + m, 0, fo, fd]
    base = e[["game_id", "season", "season_type"]]
    x = pd.concat([
        base.assign(team_id=e.offense_team_id, opp_id=e.defense_team_id, won=e.offense_win, expected=v),
        base.assign(team_id=e.defense_team_id, opp_id=e.offense_team_id, won=1 - e.offense_win,
                    expected=1 - v)], ignore_index=True)
    k = d.groupby(["game_id", "offense_team_id"]).agg(pts=("points_off", "sum"), poss=("m", "size"))
    for side, who in (("for", "team_id"), ("against", "opp_id")):
        y = k.reindex(pd.MultiIndex.from_frame(x[["game_id", who]])).fillna(0).astype(int)
        x[f"pts_{side}"], x[f"poss_{side}"] = y.pts.to_numpy(), y.poss.to_numpy()
    return x


def solvers() -> tuple[Solver, Solver]:
    """(scores the decisions, two average coaches)."""
    p = Params.from_dict(json.loads((P / "sim_params_full.json").read_text()))
    return Solver(p).solve(), Solver(p, "coach", "coach").solve()


def collect(model=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(scored decisions, close games) of every season, with the coach in charge. `model` scores the decisions
    instead of the Phase 1 solution."""
    best, coach = solvers()
    best = model or best
    parts = []
    for suffix in ("", "_current"):
        if (P / f"possessions{suffix}.parquet").exists():
            p, e = labels.load(suffix)
            parts.append((p.assign(shot_kind=shot_kinds(p, suffix)), e))
    d = pd.concat([score(p, best) for p, _ in parts], ignore_index=True)
    g = pd.concat([close_games(p, e, coach) for p, e in parts], ignore_index=True)
    who = coaches.by_game()[["game_id", "team_id", "game_date", "coach"]]
    out = []
    for x in (d, g):
        n = len(x)
        x = x.merge(who, on=["game_id", "team_id"])
        assert len(x) == n, "a game without a coach"
        out.append(x)
    return out[0], out[1]


def stage(game_id: str) -> str:
    """'Finals, Game 4' from a playoff game id (004, season, 00, round, series, game); '' before them."""
    if game_id.startswith("005"):
        return "Play-in"
    if not game_id.startswith("004"):
        return ""
    name = {"1": "Round 1", "2": "Round 2", "3": "Conf. finals", "4": "Finals"}[game_id[7]]
    return f"{name}, Game {game_id[9]}"


def build() -> None:
    d, g = collect()
    games = pd.concat([pd.read_parquet(f, columns=["game_id", "game_date", "season", "season_type",
                                                   "home_team_id", "away_team_id"])
                       for f in coaches.GAMES if f.exists()])
    usable = pd.concat([labels.usable_games(x) for x in ("", "_current")
                        if (P / f"possessions{x}.parquet").exists()])
    opp = games.set_index("game_id")
    home = d.game_id.map(opp.home_team_id)
    d["opp_id"] = np.where(d.team_id == home, d.game_id.map(opp.away_team_id), home)
    reg = d[d.season_type == REG].drop_duplicates(["game_id", "team_id"])
    per82 = 82 * len(reg) / (2 * (usable.season_type == REG).sum())
    d["stage"] = d.game_id.map({k: stage(k) for k in d.game_id.unique()})
    number = {k: i for i, k in enumerate(sorted(set(d.game_id) | set(g.game_id)))}
    for x, name in ((d, "decisions"), (g, "games")):
        x = x.assign(game=x.game_id.map(number).astype("int32"), playoffs=x.season_type != REG,
                     game_date=x.game_date.dt.date.astype(str))
        x = x.drop(columns=["game_id", "season_type"])
        for c in x.columns:
            if x[c].dtype == "float64":
                x[c] = x[c].astype("float32").round(5)
            elif x[c].dtype == "int64" and c not in ("team_id", "opp_id"):
                x[c] = x[c].astype("int16")
            elif x[c].dtype == object or str(x[c].dtype) in ("str", "string"):
                x[c] = x[c].astype("category")
        x.to_parquet(APP_DATA / f"clutch_{name}.parquet", index=False, compression="zstd")
        log.info("%s: %d rows", name, len(x))
    now = coaches.tenures().groupby("team_id").coach.last()
    info = {"seasons": sorted(d.season.unique()), "through": str(games.game_date.max().date()),
            "close_games_per_82": round(per82, 2),
            "current": {str(k): v for k, v in now.items()}}
    (APP_DATA / "coaches.json").write_text(json.dumps(info, indent=1), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m clutch.eval.coaches")
    ap.add_argument("command", choices=["build", "report"])
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.command == "build":
        build()
    else:
        from clutch.eval.report_coaches import write
        write()


if __name__ == "__main__":
    main()
