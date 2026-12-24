"""Everything the dashboard's lineup page needs, written to app/data/.

    python -m clutch.eval.bundle [--name dqn]

The app folder is deployed on its own (no clutch package, no PyTorch), so this exports the network as
plain arrays, the current player and team ratings, the few model coefficients that turn five players into
the network's inputs, and a copy of sim/matchup.py. tests/test_engine.py checks the two stay identical.
"""

from __future__ import annotations

import argparse
import json
import shutil

import numpy as np
import pandas as pd
from nba_api.stats.static import teams as nba_teams

from clutch import config, update
from clutch.features import players
from clutch.features.current import Ratings, season_players
from clutch.sim import matchup
from clutch.sim.matchup import PLAYER_COLS, TEAM_COLS, fit_support

APP = config.REPO_ROOT / "app"


def side_models(m: dict) -> dict:
    """The part of the outcome models side_from uses."""
    glm = {"make": ("own2", "own3", "def2", "def3"), "foul": ("own2", "own3"), "oreb": ("off", "def"),
           "turnover": ("off", "def"), "ft": ("intercept", "own", "take")}
    return {"glm": {k: {c: m["glm"][k][c] for c in cs} for k, cs in glm.items()},
            "shrink": {k: m["shrink"][k] for k in (*matchup.ZONES, "ft", "sf")},
            "choice": m["choice"], "fouled": m["fouled"]}


def network_arrays(net, mean, std, average, support: dict) -> dict:
    w = {}
    layers = [x for x in net.body if hasattr(x, "weight")]
    for i, layer in enumerate([*layers, net.value, net.adv]):
        w[f"w{i}"], w[f"b{i}"] = (x.detach().numpy().astype(np.float32) for x in (layer.weight, layer.bias))
    return {**w, "dueling": net.dueling, "cross": net.cross, "mean": mean, "std": std, "average": average,
            **{f"support_{k}": v for k, v in support.items()}}


def write_ratings(r: Ratings, dates: dict) -> None:
    """Players, teams and the coefficients that turn them into network inputs."""
    data = APP / "data"
    p = r.players.assign(status=r.players.status if "status" in r.players else "")
    cols = ["name", "team_id", "team", "gp", "minutes", "status", *PLAYER_COLS]
    p.reset_index()[["person_id", *cols]].to_parquet(data / "players.parquet", index=False)
    names = {x["id"]: x["full_name"] for x in nba_teams.get_teams()}
    t = r.teams.reset_index()
    t["name"] = t.team_id.map(names)
    t[["team_id", "name", *TEAM_COLS]].to_parquet(data / "teams.parquet", index=False)
    season = config.CURRENT_SEASON if dates.get("rosters") else config.SEASONS[-1]
    write_counts(r, season)
    (data / "side_models.json").write_text(json.dumps(
        {"models": side_models(r.models), "season": config.SEASONS[-1], "current_season": season,
         "through": str(r.through), **dates}, indent=1), encoding="utf-8")
    print(f"{len(p)} players on {p.team_id.nunique()} teams, ratings through {r.through}")


def write_counts(r: Ratings, season: str) -> None:
    """The decayed counts behind the ratings, with names and this season's games and minutes, so that the
    dashboard can add newer games to them on its own (app/refresh.py)."""
    data = APP / "data"
    seen = [season_players(s) for s in (*config.SEASONS, config.CURRENT_SEASON)
            if (config.RAW_DIR / "players" / f"{s}_regular_season.json.gz").exists()]
    who = pd.concat(seen)
    who = who[~who.index.duplicated(keep="last")]
    now = season_players(season)
    c = r.counts.set_index("person_id")[["game_date", *players.SKILL, *players.ROLE]]
    c = c.join(who[["name", "team_id"]], how="inner")
    c["name"] = r.players.name.reindex(c.index).fillna(c.name)
    c["gp_season"] = now.gp.reindex(c.index).fillna(0.0).astype(float)
    c["min_season"] = now.minutes.reindex(c.index).fillna(0.0).astype(float)
    c.reset_index().to_parquet(data / "counts.parquet", index=False)
    t = r.team_counts[["team_id", "game_date", *players.TEAM]]
    t.to_parquet(data / "team_counts.parquet", index=False)


def main() -> None:
    from clutch.agents import dqn  # PyTorch, which updating the ratings does not need
    ap = argparse.ArgumentParser(prog="python -m clutch.eval.bundle")
    ap.add_argument("--name", default="dqn")
    args = ap.parse_args()
    data = APP / "data"
    _, a, b = dqn.training_matchups()
    np.savez_compressed(data / "dqn.npz", **network_arrays(
        *dqn.load(args.name), average=a[0], support=fit_support(np.concatenate([a, b]))))
    shutil.copyfile(matchup.__file__, APP / "matchup.py")
    write_ratings(*update.current())
    print(f"network {(data / 'dqn.npz').stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
