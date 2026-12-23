"""How every team and coach handles the last two minutes, for the dashboard.

    python -m clutch.eval.coaches build      # -> app/data/clutch_{decisions,games}.parquet, coaches.json
    python -m clutch.eval.coaches report     # -> results/COACHES.md

Every labeled decision (eval/decisions.py) is scored against the best action in the same state. Next to
what the choice gave up stands what the average coach gives up in that state, so nobody is marked down for
facing harder situations. Four things differ from eval/compare.py, to be fair to single coaches:
  - A defense that is tied or ahead late and uses its foul to give is credited with fouling. The labels only
    look for deliberate fouls by teams that are behind or up 3, so it would count as having defended.
  - A possession that starts with 3 seconds or less is not scored: there is no time to choose. Most shots are
    3s whatever the score (53 to 70% when tied or down 1 or 2, against about 40% from 4 seconds on), and a
    defense up 3 fouls 1, 8 and 16% of the time with 1, 2 and 3 seconds left, against 31% with 4.
  - A team that is ahead with the shot clock off and shoots is compared with keeping the ball from that second
    on. The model's own alternative, running out the clock, is only there if the defense does not foul, and
    it fouls about 80% of the time. The model also prices the shot at the usual pace, not when it was taken.
  - A team that is behind with the shot clock off has to foul: otherwise the clock runs out. The model rates
    defending higher, because the teams that "defended" mostly got a steal or an early shot before they could
    foul. So here the leader is taken to hold the ball unless fouled, and not fouling is only scored once the
    possession has lasted WAITED seconds (75% of the fouls come within 4).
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
from clutch.sim.model import M, Params, Solver

log = logging.getLogger(__name__)
P, APP_DATA = config.PROCESSED_DIR, config.REPO_ROOT / "app" / "data"
REG = "Regular Season"
FORCED = 3                    # seconds: too little time to choose a shot
WAITED = 8                    # seconds without a foul: the trailing team chose not to


def used_foul_to_give(d: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Tied or ahead (but not by 3) with a foul to give and the shot clock off; and used it before a shot."""
    could = (d.ftg_def == 1) & (d.m <= 0) & (d.m != -3) & (d.start_clock < 24)
    before = d.first_def_foul_before_fga.astype("boolean").fillna(False).astype(bool)
    return could, (could & before & d.first_def_foul_subtype.isin(labels.ON_PURPOSE)
                   & (d.first_def_foul_ftg.fillna(0) > 0))


def chasing(d: pd.DataFrame) -> pd.Series:
    """The defense is behind and the shot clock is off."""
    return (d.m > 0) & (d.t < 24)


def undecided(d: pd.DataFrame) -> pd.Series:
    """The possession was over before a trailing defense could foul, so it cannot be told what it chose."""
    lasted = d.start_clock - d.end_clock
    return chasing(d) & (d.def_action == "defend") & (lasted < np.minimum(WAITED, d.start_clock - 0.5))


def protecting(d: pd.DataFrame) -> np.ndarray:
    """The offense is ahead and the shot clock is off, so it never has to shoot."""
    return ((d.m > 0) & (d.t < 24)).to_numpy()


def early_shot_cost(s: Solver, u, late, three, m, fo, fd) -> np.ndarray:
    """Win probability lost by shooting with u seconds left instead of keeping the ball, which usually means
    being fouled. `late`: the shot ends a hold."""
    return np.maximum(s.V[u, M + m, 0, fo, fd] - s.R[u, late, three, M + m, 0, fo, fd], 0.0)


def usual_shot_cost(d: pd.DataFrame, s: Solver) -> np.ndarray:
    """early_shot_cost of shoot2, shoot3, hold2 and hold3 at the usual pace: one row per decision."""
    p, m = s.p, d.m.to_numpy()[:, None]
    t, fo, fd = (d[c].to_numpy().astype(int)[:, None] for c in ("t", "ftg_off", "ftg_def"))
    out = []
    for three, v in enumerate((2, 3)):
        w = p.dur_norm[v][1]
        out.append(early_shot_cost(s, np.maximum(t - np.arange(len(w)), 0), 0, three, m, fo, fd) @ w)
    u = np.arange(len(p.hold_off_u))
    w = np.where(u < t, p.hold_off_u, 0.0)
    w = w / np.maximum(w.sum(1, keepdims=True), 1e-12)
    out += [(early_shot_cost(s, np.minimum(u, t), 1, three, m, fo, fd) * w).sum(1) for three in (0, 1)]
    return np.stack(out, 1)


def score_protecting(x: pd.DataFrame, average: np.ndarray, s: Solver) -> np.ndarray:
    """Rescore the offense's choices when it is ahead with the shot clock off. Changes x, returns average."""
    i = np.flatnonzero(protecting(x) & x.off_scored.to_numpy())
    y = x.iloc[i]
    usual, choice = usual_shot_cost(y, s), y.off_actual.astype(str)
    pi = s.p.policy_off[y.t.to_numpy(), M + y.m.to_numpy()]
    average = average.copy()
    average[i] = (usual * pi[:, :4]).sum(1) / pi.sum(1)
    shot = (choice != "run_out").to_numpy()
    u = np.clip(np.floor(y.first_attempt_clock.fillna(0)), 0, y.t).to_numpy().astype(int)
    cost = early_shot_cost(s, u, choice.str.startswith("hold").to_numpy().astype(int),
                           choice.str.endswith("3").to_numpy().astype(int), y.m.to_numpy(),
                           y.ftg_off.to_numpy().astype(int), y.ftg_def.to_numpy().astype(int))
    for col, value in (("off_best", "run_out"), ("off_gap", usual[:, :2].min(1)),
                       ("off_regret", np.where(shot, cost, 0.0))):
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
    late = chasing(d) & ~undecided(d) & (d.t > FORCED)
    foul = np.where(chasing(d), (d.def_action[late] != "defend").mean() if late.any() else 1.0, foul)
    return off, np.maximum(qd, qf) - (foul * qf + (1 - foul) * qd)


def score(d: pd.DataFrame, s: Solver) -> pd.DataFrame:
    """One row per scored decision, seen from the team that made it (`m` is its own margin)."""
    x = decisions.score(d.assign(def_action=d.def_action.mask(used_foul_to_give(d)[1], "foul_to_give")), s)
    off, dfn = average_regret(x, s)
    off, time = score_protecting(x, off, s), x.t > FORCED
    x["ftg"] = x.ftg_def                                    # the defense has a foul to give
    same, keep = ["game_id", "season", "season_type", "t", "ftg"], x.off_scored & time
    seen = time & ~undecided(x)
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


def hold_when_ahead(policy: np.ndarray) -> np.ndarray:
    """The offense's habits, but a leader who is not fouled with the shot clock off runs out the clock."""
    policy = policy.copy()
    policy[:24, M + 1:] = np.eye(policy.shape[2])[-1]
    return policy


def solvers() -> tuple[Solver, Solver]:
    """(scores the decisions, two average coaches)."""
    load = lambda: Params.from_dict(json.loads((P / "sim_params_full.json").read_text()))   # noqa: E731
    p = load()
    p.policy_off = hold_when_ahead(p.policy_off)
    return Solver(p).solve(), Solver(load(), "coach", "coach").solve()


def collect(model=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(scored decisions, close games) of every season, with the coach in charge. `model` scores the decisions
    instead of the Phase 1 solution."""
    best, coach = solvers()
    best = model or best
    parts = [labels.load(x) for x in ("", "_current") if (P / f"possessions{x}.parquet").exists()]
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
