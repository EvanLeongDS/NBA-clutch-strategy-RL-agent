"""The dashboard's clutch tables for every team.

    python -m clutch.eval.teams [--reps 100] [--workers 8]      # ~5 min -> app/data/q_<team>.npz, teams.json

The Warriors case study in eval/compare.py, repeated for all 30 teams: each team's shooting, free throws
and offensive rebounding (eval/team.py) go into the simulator when it has the ball, and the optimal policy
is solved again. Bands use the same bootstrap refits as the league table (same seed, same resampled
games), plus each team's own sampling error. Needs data/processed/eval_inputs.pkl, which
`python -m clutch.eval.compare` writes.
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle

import numpy as np
import pandas as pd

from clutch import config
from clutch.eval import team
from clutch.eval.compare import APP_DATA, CACHE, GSW, GSW_SEASONS, app_tables, bands, q_slices
from clutch.ingest.client import call_with_retry, read_json_gz, write_json_gz
from clutch.perf import full_speed, pool
from clutch.sim import params as sim_params
from clutch.sim.model import Params, Solver

log = logging.getLogger(__name__)
SEASONS = GSW_SEASONS                    # the last three completed seasons
HALF_LIFE = 3.0                          # seasons, as in compare.py
STATS = ("fg2", "fg3", "ft", "oreb")
STANDINGS = config.RAW_DIR / "standings" / f"{config.CURRENT_SEASON}.json.gz"
_W: dict = {}


def divisions() -> pd.DataFrame:
    """Every team's name, conference and division this season, from the league standings."""
    if not STANDINGS.exists():
        from nba_api.stats.endpoints import leaguestandingsv3
        write_json_gz(STANDINGS, call_with_retry(lambda: leaguestandingsv3.LeagueStandingsV3(
            season=config.CURRENT_SEASON, timeout=config.REQUEST_TIMEOUT)))
    r = read_json_gz(STANDINGS)["resultSets"][0]
    d = pd.DataFrame(r["rowSet"], columns=r["headers"])
    out = pd.DataFrame({"name": d.TeamCity + " " + d.TeamName, "short": d.TeamName,
                        "conference": d.Conference, "division": d.Division})
    return out.set_index(d.TeamID.astype("int64"))


def _init_refit(weights: dict) -> None:
    _W["fit"], _W["weights"] = pickle.loads(CACHE.read_bytes())["fit"], weights


def _refit(mult: pd.Series) -> dict:
    return sim_params.estimate(_W["fit"], _W["weights"], game_mult=mult)


def _init_team(point: dict, refits: list[dict]) -> None:
    _W["point"], _W["refits"] = point, refits
    _W["params"] = [Params.from_dict(p) for p in refits]


def _solve(params: Params, pdict: dict, shift: dict, rule: str = "optimal") -> Solver:
    own = Params.from_dict(team.apply(pdict, shift))
    return Solver(params, rule, rule, self_params=own).solve()


def _team(job) -> str:
    """Solve one team's model on the point estimate and on every refit; write its file."""
    key, shift, se, z = job
    qs = [q_slices(_solve(p, d, {s: shift[s] + se[s] * z[b, i] for i, s in enumerate(STATS)}))
          for b, (p, d) in enumerate(zip(_W["params"], _W["refits"], strict=True))]
    point = Params.from_dict(_W["point"])
    a = app_tables(_solve(point, _W["point"], shift), _solve(point, _W["point"], shift, "coach"), _W["point"],
                   bands(np.stack([q[0] for q in qs]), np.stack([q[1] for q in qs])) if qs else None)
    np.savez_compressed(APP_DATA / f"q_{key}.npz", **a)
    return key


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m clutch.eval.teams")
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    full_speed()
    inp = pickle.loads(CACHE.read_bytes())
    weights = sim_params.season_weights(config.SEASONS, HALF_LIFE)
    info = divisions()

    # the draws compare.bootstrap makes: resampled games, then the Warriors' four shifts
    rng, gids = np.random.default_rng(args.seed), inp["games"].game_id.to_numpy()
    mults, warriors = [], np.empty((args.reps, len(STATS)))
    for b in range(args.reps):
        mults.append(pd.Series(rng.poisson(1.0, len(gids)).astype(float), index=gids))
        warriors[b] = rng.standard_normal(len(STATS))
    point = sim_params.estimate(inp["fit"], weights)
    refits = []
    with pool(args.workers, _init_refit, (weights,)) as ex:
        for r in ex.map(_refit, mults):
            refits.append(r)
            if len(refits) % 20 == 0:
                log.info("refit %d/%d", len(refits), args.reps)

    jobs, teams = [], {}
    for tid, abbr in sorted(inp["names"].items(), key=lambda x: x[1]):
        key, r = abbr.lower(), team.team_rates(inp["team_counts"], int(tid), SEASONS, HALF_LIFE
                                                     ).set_index("stat")
        z = warriors if int(tid) == GSW else np.random.default_rng([args.seed, int(tid)]).standard_normal(
            (args.reps, len(STATS)))
        jobs.append((key, r["shift"].to_dict(), r["se"].to_dict(), z))
        teams[key] = {"id": int(tid), **info.loc[int(tid)].to_dict(),
                      "rates": {s: [round(float(r.team[s]), 4), round(float(r.league[s]), 4)] for s in STATS}}
    with pool(args.workers, _init_team, (point, refits)) as ex:
        for i, key in enumerate(ex.map(_team, jobs)):
            log.info("%s (%d/%d)", key, i + 1, len(jobs))
    (APP_DATA / "teams.json").write_text(json.dumps(
        {"seasons": SEASONS, "reps": args.reps, "teams": teams}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
