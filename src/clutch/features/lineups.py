"""Who was on the floor: lineups rebuilt from substitution events.

    python -m clutch.features.lineups           # every game -> data/processed/lineups.parquet
    python -m clutch.features.lineups check     # compare with the official GameRotation sample

The play-by-play logs every substitution but not who starts each period, and it names the player
coming in only in the text ("SUB: Hield FOR Moore"; the person id is the player going out). So:
  - names are resolved to ids from the substitutions where that player goes out (same game first,
    then the same team and season),
  - a period's starters are the players who act, or go out, before they come in. A starter who does
    neither all period is filled in from the lineup that ended the previous period.

One row per possession in the last 2:00 of the 4th quarter or overtime. The lineup is the one on the
floor at the first live action of the possession, after any substitutions at the dead ball before it.
"""

from __future__ import annotations

import argparse
import logging
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from clutch import config
from clutch.ingest import fetch
from clutch.ingest.client import read_json_gz

log = logging.getLogger(__name__)
PATH = config.PROCESSED_DIR / "lineups.parquet"
# events that prove a player is on the floor (technicals can be called on the bench)
_ON_FLOOR = {"fg", "rebound", "turnover", "steal", "block", "jumpball", "foul", "ft"}
_LIVE = {"fg", "ft", "turnover", "foul", "rebound"}
_COLS = ["game_id", "event_num", "period", "clock", "team_id", "etype", "subtype", "person_id",
         "description", "ft_kind", "poss_num"]


def name_maps(subs: pd.DataFrame) -> tuple[dict, dict]:
    """{(game, team, name): id} and {(season, team, name): id}, from the player going out."""
    out = subs.assign(name=subs.description.str.extract(r" FOR (.+)$")[0].str.strip())
    by_game = out.drop_duplicates(["game_id", "team_id", "name"]).set_index(
        ["game_id", "team_id", "name"]).person_id.to_dict()
    n = out.groupby(["season", "team_id", "name", "person_id"]).size().sort_values(ascending=False)
    by_season = n.reset_index().drop_duplicates(["season", "team_id", "name"]).set_index(
        ["season", "team_id", "name"]).person_id.to_dict()
    return by_game, by_season


def game_lineups(ev: list[tuple], resolve, periods_from: int = 3):
    """Track both lineups through one game.

    ev: (event_num, period, clock, team, etype, person, sub_in_name, counts_on_floor, poss_num) in order.
    Yields (period, event_num, clock, poss_num, etype, {team: frozenset of player ids}) at live events."""
    teams = {e[3] for e in ev if e[3]}
    by_period = defaultdict(list)
    for e in ev:
        by_period[e[1]].append(e)
    last: dict[int, set] = {t: set() for t in teams}
    for period in sorted(by_period):
        if period < periods_from:
            continue
        rows = by_period[period]
        start: dict[int, list] = {t: [] for t in teams}
        came_in: dict[int, set] = {t: set() for t in teams}
        for _, _, _, team, etype, person, name_in, on_floor, _ in rows:
            if not team:
                continue
            if etype == "sub":
                if person not in came_in[team] and person not in start[team]:
                    start[team].append(person)
                pid = resolve(team, name_in)
                if pid is not None:
                    came_in[team].add(pid)
            elif on_floor and person and person not in came_in[team] and person not in start[team]:
                start[team].append(person)
        cur = {}
        for t in teams:
            s = start[t][:5]
            if len(s) < 5:   # silent starters: carry over from the end of the previous period
                s += [p for p in last[t] if p not in s and p not in came_in[t]][: 5 - len(s)]
            cur[t] = set(s)
        for num, _, clock, team, etype, person, name_in, _, poss in rows:
            if etype == "sub" and team:
                cur[team].discard(person)
                pid = resolve(team, name_in)
                if pid is not None:
                    cur[team].add(pid)
            elif etype in _LIVE:
                yield period, num, clock, poss, etype, {t: frozenset(v) for t, v in cur.items()}
        last = cur


def load_events() -> pd.DataFrame:
    ev = pd.read_parquet(config.PROCESSED_DIR / "events.parquet", columns=_COLS,
                         filters=[("period", ">=", 3)])
    games = pd.read_parquet(config.PROCESSED_DIR / "games.parquet", columns=["game_id", "season"])
    return ev.merge(games, on="game_id")


def _iter_games(ev: pd.DataFrame, by_game: dict, by_season: dict):
    ev = ev.copy()
    ev["name_in"] = ev.description.where(ev.etype == "sub").str.extract(r"^SUB: (.+) FOR ")[0].str.strip()
    technical = ev.subtype.fillna("").str.contains("Technical") | (ev.ft_kind == "technical")
    ev["on_floor"] = ev.etype.isin(_ON_FLOOR) & ~technical & (ev.person_id < 1e9)   # ids > 1e9 are teams
    for col in ("team_id", "person_id"):
        ev[col] = ev[col].fillna(0).astype("int64")
    ev["poss_num"] = ev.poss_num.fillna(-1).astype(int)
    ev["name_in"] = ev.name_in.astype(object).where(ev.name_in.notna(), None)
    cols = ["event_num", "period", "clock", "team_id", "etype", "person_id", "name_in", "on_floor",
            "poss_num"]
    arrays = [ev[c].tolist() for c in cols]
    gid, season = ev.game_id.to_numpy(), ev.season.to_numpy()
    bounds = np.flatnonzero(np.r_[True, gid[1:] != gid[:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:], strict=True):
        g, s = gid[a], season[a]

        def resolve(team, name, g=g, s=s):
            pid = by_game.get((g, team, name))
            return pid if pid is not None else by_season.get((s, team, name))

        yield g, game_lineups(list(zip(*(c[a:b] for c in arrays), strict=True)), resolve)


def build() -> pd.DataFrame:
    ev = load_events().sort_values(["game_id", "event_num"], kind="stable")
    subs = pd.read_parquet(config.PROCESSED_DIR / "events.parquet",
                           columns=["game_id", "team_id", "person_id", "description"],
                           filters=[("etype", "=", "sub")])
    games = pd.read_parquet(config.PROCESSED_DIR / "games.parquet", columns=["game_id", "season"])
    subs = subs.merge(games, on="game_id")
    subs[["team_id", "person_id"]] = subs[["team_id", "person_id"]].fillna(0).astype("int64")
    by_game, by_season = name_maps(subs)

    rows = []
    for g, it in _iter_games(ev, by_game, by_season):
        seen = set()
        for period, _, clock, poss, _etype, cur in it:
            if period < 4 or clock > config.CLUTCH_SECONDS or poss < 0 or poss in seen:
                continue
            seen.add(poss)
            for team, players in cur.items():
                rows.append((g, poss, team, len(players), *(sorted(players) + [0] * 5)[:5]))
    lu = pd.DataFrame(rows, columns=["game_id", "poss_num", "team_id", "n", "p1", "p2", "p3", "p4", "p5"])
    log.info("lineups: %d possessions, %.2f%% with exactly five players a side",
             len(lu) // 2, 100 * (lu.n == 5).mean())
    return lu


def check(lu: pd.DataFrame) -> pd.DataFrame:
    """Compare with the official rotations downloaded to data/raw/rotation (tenths of a second played)."""
    poss = pd.read_parquet(config.PROCESSED_DIR / "possessions.parquet",
                           columns=["game_id", "poss_num", "period", "start_clock", "end_clock"],
                           filters=[("period", ">=", 4)])
    lu = lu.merge(poss, on=["game_id", "poss_num"])
    files = {p.name.removesuffix(".json.gz"): p for p in (config.RAW_DIR / "rotation").rglob("*.gz")}
    out = []
    for g, d in lu[lu.game_id.isin(files)].groupby("game_id"):
        stints = [r for rs in read_json_gz(files[g])["resultSets"] for r in rs["rowSet"]]
        for r in d.itertuples():
            before = 7200 * min(r.period - 1, 4) + 3000 * max(r.period - 5, 0)
            length = 7200 if r.period <= 4 else 3000
            mid = before + length - 10 * (r.start_clock + r.end_clock) / 2
            real = {s[4] for s in stints if s[1] == r.team_id and s[7] <= mid < s[8]}
            if len(real) == 5:
                out.append((g, len(real & {r.p1, r.p2, r.p3, r.p4, r.p5})))
    return pd.DataFrame(out, columns=["game_id", "matched"])


def load() -> pd.DataFrame:
    return pd.read_parquet(PATH)


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m clutch.features.lineups")
    ap.add_argument("command", nargs="?", default="build", choices=["build", "check", "fetch-sample"])
    ap.add_argument("--games", type=int, default=150, help="fetch-sample: official rotations to download")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.command == "build":
        build().to_parquet(PATH, index=False)
    elif args.command == "fetch-sample":
        import random

        from clutch.parse.pipeline import load_clutch_game_ids
        keep = load_clutch_game_ids()
        games = [g for g in fetch.all_game_ids() if g[1] in keep]
        fetch.fetch_per_game("rotation", sorted(random.Random(7).sample(games, args.games)))
    else:
        c = check(load())
        print(f"{c.game_id.nunique()} games, {len(c):,} team-possessions: all five players match in "
              f"{(c.matched == 5).mean():.1%}; {c.matched.sum() / (5 * len(c)):.2%} of players match")
        print(Counter(c.matched))


if __name__ == "__main__":
    main()
