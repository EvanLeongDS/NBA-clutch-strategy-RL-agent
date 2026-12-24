"""Week 7: how much do player-level details add? The DQN, the Phase 1 policy and real coaches in simulator v2.

    python -m clutch.eval.compare2 run [--games 300] [--workers 14] [--dqn dqn]     # ~8 min
    python -m clutch.eval.compare2 network [--dqn dqn]     # only the network's part, after retraining
    python -m clutch.eval.compare2 sensitivity                                      # ~2 min
    python -m clutch.eval.compare2 report

Every sampled game that was close at 2:00 is replayed from both teams' side with its real lineups. One
team switches policy; its opponent keeps playing like real coaches. Each policy is evaluated exactly (by
backward induction with the policy's actions fixed), so there is no simulation noise.
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle

import numpy as np
import pandas as pd

from clutch import config
from clutch.eval.compare import CACHE as V1_INPUTS
from clutch.eval.compare import GAMES, REG
from clutch.eval.validate2 import entry_states
from clutch.perf import pool
from clutch.sim.model import Params, Solver
from clutch.sim.model2 import DEF2, OFF2, SHAPE, M, Params2, Scheme, Solver2, T

log = logging.getLogger(__name__)
P = config.PROCESSED_DIR
OUT, SENS = P / "eval2.pkl", P / "eval2_sensitivity.pkl"
FIXED = P / "eval2_policies.npz"
BASIC = ("shoot2", "shoot3", "hold2", "hold3", "run_out", "defend", "foul")
# Each step adds one thing. All but the last two choose the same way whatever the lineups.
POLICIES = {
    "coaches": "Real coaches",
    "phase1": "Phase 1 policy (tabular, v1 simulator)",
    "basic": "Same five choices, re-solved in v2",
    "timeouts": "+ calls its own timeouts",
    "blind": "+ picks the spot, the star, and whom to foul",
    "dqn": "DQN (sees both lineups)",
    "exact": "Exact optimum for each pair of lineups",
}
# Q values kept for every lineup: no fouls to give, one timeout each, no timeout just called
T_KEEP = np.array([3, 5, 8, 10, 12, 15, 18, 20, 24, 30, 36, 45, 60])
M_KEEP = np.arange(-6, 7)
_W: dict = {}


# ------------------------------------------------------------------------------- fixed policies
def phase1_rules(v1: Solver) -> tuple[np.ndarray, np.ndarray]:
    """The Phase 1 optimal policy as v2 actions: same choice whatever the lineups and timeouts."""
    names = ("shoot2", "shoot3", "hold2", "hold3", "run_out")
    off = np.where(np.isnan(v1.Q_off), -np.inf, v1.Q_off)[:, :, :, 0].argmax(1)          # [t, m, fs, fo]
    off = np.array([OFF2.index(a) for a in names])[off]
    dfn = (v1.Q_foul[:, :, 1] > v1.Q_defend[:, :, 1]).astype(int)
    full = lambda a: np.broadcast_to(a[:, None, ..., None, None], (T + 1, 2, *SHAPE)).copy()   # noqa: E731
    return full(off), full(dfn)


def greedy(s: Solver2) -> tuple[np.ndarray, np.ndarray]:
    return tuple(np.where(np.isnan(q), -np.inf, q).argmax(1).astype(np.int8) for q in (s.Q_off, s.Q_def))


def prepare() -> Params2:
    """Solve for the policies that do not look at the lineups, once."""
    prm = Params2.from_dict(json.loads((P / "sim2_params_full.json").read_text()))
    v1 = Solver(Params.from_dict(json.loads((P / "sim_params_full.json").read_text()))).solve()
    p1 = phase1_rules(v1)
    avg = prm.average_side
    rules = {"phase1": p1,
             "basic": greedy(Solver2(prm, avg, avg, coach_timeouts=True, allowed=BASIC).solve()),
             "timeouts": greedy(Solver2(prm, avg, avg, allowed=(*BASIC, "timeout")).solve()),
             "blind": greedy(Solver2(prm, avg, avg).solve())}
    np.savez_compressed(FIXED, **{f"{k}_{s}": r[i].astype(np.int8) for k, r in rules.items()
                                  for i, s in enumerate(("off", "def"))})
    return prm


# ------------------------------------------------------------------------------- workers
def _init(dqn: str | None, only_net: bool = False) -> None:
    _W["only_net"] = only_net
    _W["p"] = Params2.from_dict(json.loads((P / "sim2_params_full.json").read_text()))
    if FIXED.exists():
        _W["fixed"] = dict(np.load(FIXED))
    if dqn:
        import torch

        from clutch.agents import dqn as agent
        torch.set_num_threads(1)
        _W["net"] = agent.load(dqn)


def _regret(q: np.ndarray, pick: np.ndarray) -> np.ndarray:
    q = np.where(np.isnan(q), -np.inf, q)
    return q.max(1) - q[np.arange(len(q)), pick]


def _job(job) -> dict:
    """One team in one game: value of each policy at the entry state, Q at the kept states, and what each
    policy gives up on the states where this team really had a decision."""
    a, b, (t, m, p, fs, fo, ts, to), dec = job
    prm, fx = _W["p"], _W["fixed"]
    ix = (t, p, 0, m + M, fs, fo, ts, to)
    everything = not _W["only_net"]
    rules, out = {}, {}
    if everything:
        rules = {k: (fx[f"{k}_off"], fx[f"{k}_def"]) for k in ("phase1", "basic", "timeouts", "blind")}
        out["coaches"] = Solver2(prm, a, b, "coach", "coach").solve(t).V[ix]
    if "net" in _W:
        from clutch.agents.dqn import policy_rules
        rules["dqn"] = policy_rules(*_W["net"], a, b, t)
    for name, (off, dfn) in rules.items():
        out[name] = Solver2(prm, a, b, off, dfn, coach_timeouts=name in ("phase1", "basic")).solve(t).V[ix]
    s = Solver2(prm, a, b).solve(T)
    out["exact"] = s.V[ix]
    exact = greedy(s)
    keep = np.ix_(T_KEEP, np.arange(len(OFF2)), M_KEEP + M)
    out["q_off"] = s.Q_off[:, :, 0, :, 0, 0, 1, 1][keep]
    keep = np.ix_(T_KEEP, np.arange(len(DEF2)), M_KEEP + M)
    out["q_def"] = s.Q_def[:, :, 0, :, 0, 0, 1, 1][keep]
    if everything:
        rules["exact"] = exact
    rows = []
    for off in (True, False):
        d = dec[dec[:, 2] == (0 if off else 1)]
        i = (d[:, 0], 0, d[:, 1] + M, d[:, 3], d[:, 4], 1, 1)
        q = (s.Q_off if off else s.Q_def)[(d[:, 0], slice(None), *i[1:])]
        for name, r in rules.items():
            rule = r[0 if off else 1]
            tt = np.minimum(d[:, 0], rule.shape[0] - 1)
            pick = rule[(tt, *i[1:])].astype(int)
            best = exact[0 if off else 1][(d[:, 0], *i[1:])].astype(int)
            rows.append(pd.DataFrame({
                "policy": name, "offense": off, "t": d[:, 0], "m": d[:, 1], "pick": pick, "best": best,
                "regret": _regret(q, pick) if len(d) else np.zeros(0)}))
    out["decisions"] = pd.concat(rows, ignore_index=True)
    return out


def sample_games(n: int, seed: int = 7) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, float]:
    """Regular-season games that were within 6 at 2:00, with both sides; and how often that happens."""
    prm = json.loads((P / "sim2_params_full.json").read_text())
    e, off, dfn = entry_states(dict(np.load(P / "sides_full.npz")), np.array(prm["average_side"]))
    inp = pickle.loads(V1_INPUTS.read_bytes())
    games, entries = inp["games"], inp["entries"]
    rate = (entries.season_type == REG).sum() / (games.season_type == REG).sum()
    ok = np.flatnonzero((e.season_type == REG) & e.has_lineups)
    pick = np.sort(np.random.default_rng(seed).choice(ok, min(n, len(ok)), replace=False))
    return e.iloc[pick].reset_index(drop=True), off[pick], dfn[pick], float(rate)


def jobs(e: pd.DataFrame, off: np.ndarray, dfn: np.ndarray) -> list:
    d = pickle.loads(V1_INPUTS.read_bytes())["decisions"]
    d = d[d.game_id.isin(e.game_id) & (d.m.abs() <= 6)]
    by = dict(tuple(d.groupby("game_id")))
    out = []
    for i, r in enumerate(e.itertuples()):
        x = by.get(r.game_id, d.iloc[:0])
        fo, fd = x.ftg_off.astype(int), x.ftg_def.astype(int)
        for mine in (True, False):                              # the entry state's offense, then its defense
            team = r.offense_team_id if mine else r.defense_team_id
            has = (x.offense_team_id == team).to_numpy()
            dec = np.stack([x.t, np.where(has, x.m, -x.m), np.where(has, 0, 1), np.where(has, fo, fd),
                            np.where(has, fd, fo)], 1).astype(int)
            st = (r.t, r.margin_start, 0, r.fs, r.fo, r.ts, r.to) if mine else (
                r.t, -r.margin_start, 1, r.fo, r.fs, r.to, r.ts)
            out.append(((off[i], dfn[i]) if mine else (dfn[i], off[i])) + (tuple(int(v) for v in st), dec))
    return out


def run(n_games: int, workers: int, dqn: str | None, only_net: bool = False) -> None:
    prior = pickle.loads(OUT.read_bytes()) if only_net else None
    if not only_net:
        prepare()
    e, off, dfn, rate = sample_games(len(prior["games"]) if only_net else n_games)
    js = jobs(e, off, dfn)
    with pool(workers, _init, (dqn, only_net)) as ex:
        res = []
        for i, r in enumerate(ex.map(_job, js, chunksize=4)):
            res.append(r)
            if (i + 1) % 100 == 0:
                log.info("%d/%d", i + 1, len(js))
    dec = pd.concat([r["decisions"].assign(job=i) for i, r in enumerate(res)], ignore_index=True)
    if only_net:                                          # same games and states; swap in the network's rows
        v = prior["values"]
        assert np.allclose(v.exact, [float(r["exact"]) for r in res]), "the simulator changed: use `run`"
        v["dqn"] = [float(r["dqn"]) for r in res]
        old = prior["decisions"]
        prior["decisions"] = pd.concat([old[old.policy != "dqn"], dec], ignore_index=True)
        OUT.write_bytes(pickle.dumps(prior))
        print(gains(v, rate).round(3).to_string())
        return
    names = [p for p in POLICIES if p in res[0]]
    v = pd.DataFrame({p: [float(r[p]) for r in res] for p in names})
    v["game"] = np.repeat(np.arange(len(e)), 2)
    v["m"], v["t"] = [j[2][1] for j in js], [j[2][0] for j in js]
    OUT.write_bytes(pickle.dumps({
        "values": v, "rate": rate, "decisions": dec, "a": np.stack([j[0] for j in js]),
        "b": np.stack([j[1] for j in js]), "q_off": np.stack([r["q_off"] for r in res]),
        "q_def": np.stack([r["q_def"] for r in res]), "games": e}))
    log.info("saved %s", OUT)
    print(gains(v, rate).round(3).to_string())


def gains(v: pd.DataFrame, rate: float, reps: int = 4000, seed: int = 0) -> pd.DataFrame:
    """Win probability and wins per 82 games over coaches, with 95% bootstrap intervals over games."""
    names = [p for p in POLICIES if p in v]
    x = v.groupby("game")[names].mean().to_numpy()
    d = x - x[:, [0]]
    i = np.random.default_rng(seed).integers(0, len(x), (reps, len(x)))
    lo, hi = np.quantile(d[i].mean(1), [0.025, 0.975], axis=0)
    k = rate * GAMES
    return pd.DataFrame({"win": x.mean(0), "gain_pp": 100 * d.mean(0), "wins82": k * d.mean(0),
                         "lo": k * lo, "hi": k * hi}, index=names)


# ------------------------------------------------------------------------------- sensitivity
ZONES_X = (0.0, 0.1, 0.2, 0.3, 0.4)


def _zone_job(job):
    a, b = job
    keep = np.ix_(T_KEEP, np.arange(len(OFF2)), M_KEEP + M)
    q = [Solver2(_W["p"], a, b, scheme=Scheme.zone(x)).solve(60).Q_off for x in ZONES_X]
    return np.stack([x[:, :, 0, :, 0, 0, 1, 1][keep] for x in q])


def _slow_job(job):
    """The gain if hunting for a shot found it no sooner than a normal offense does."""
    from dataclasses import replace
    a, b, (t, m, p, fs, fo, ts, to), _ = job
    prm = _W["p"]
    ix = (t, p, 0, m + M, fs, fo, ts, to)
    normal = prm.look[1]                    # [k, (2, 3, turnover), d]: a close team working for a good look
    slow = replace(prm, hunt=np.minimum(prm.hunt, np.repeat(normal[:, None], 2, 1)))
    coach = Solver2(prm, a, b, "coach", "coach").solve(t).V[ix]
    return [float(coach), float(Solver2(prm, a, b).solve(t).V[ix]), float(Solver2(slow, a, b).solve(t).V[ix])]


def sensitivity(n_games: int = 60, workers: int = 14) -> None:
    e, off, dfn, rate = sample_games(n_games, seed=11)
    js = jobs(e, off, dfn)
    with pool(workers, _init, (None,)) as ex:
        zone = np.stack(list(ex.map(_zone_job, [(j[0], j[1]) for j in js], chunksize=2)))
        slow = np.array(list(ex.map(_slow_job, js, chunksize=2)))
    SENS.write_bytes(pickle.dumps({"zone": zone, "slow": slow, "rate": rate, "x": ZONES_X}))
    d = 100 * (slow[:, 1:] - slow[:, :1]).mean(0)
    print(f"gain over coaches, pp: measured hunting {d[0]:.2f}, no faster than normal offense {d[1]:.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m clutch.eval.compare2")
    ap.add_argument("command", choices=["run", "network", "sensitivity", "report"])
    ap.add_argument("--games", type=int, default=300)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--dqn", default="dqn", help="trained network to evaluate; 'none' to skip")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.command in ("run", "network"):
        run(args.games, args.workers, None if args.dqn == "none" else args.dqn, args.command == "network")
    elif args.command == "sensitivity":
        sensitivity(workers=args.workers)
    else:
        from clutch.eval.report2 import write
        write()


if __name__ == "__main__":
    main()
