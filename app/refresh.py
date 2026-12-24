"""Keeps ratings, rosters and injuries current while the dashboard runs, from ESPN's public feed.

app/data holds the ratings as of the last full update (python -m clutch.update, which needs stats.nba.com)
and the decayed counts behind them. refresh() reads the games ESPN has finished since then, adds them to the
counts the way clutch.update does, and takes rosters and injuries from ESPN's team pages. The result goes to
a folder of its own (CACHE). The pages read it instead of app/data once it is complete, and go back to
app/data when a newer full update ships with the app. Nothing here needs stats.nba.com, which refuses most
cloud servers.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import engine
import live
import numpy as np
import pandas as pd
from matchup import PLAYER_COLS, TEAM_COLS, ZONES

log = logging.getLogger(__name__)
CACHE = Path(os.environ.get("CLUTCH_CACHE") or Path(tempfile.gettempdir()) / "nba-clutch")
EVERY = 3 * 3600                    # seconds between refreshes
SEASON_TYPES = (2, 3)               # regular season and playoffs (config.SEASON_TYPES): no preseason, play-in
NOT_COUNTED = {"CC"}                # the NBA Cup final, which stats.nba.com leaves out of the regular season
GAMES = "games-v2"                  # a new name whenever what is kept of a game changes

# the same counts and settings as clutch.features.players (a test checks that they agree)
SKILL_HALF_LIFE, ROLE_HALF_LIFE, TEAM_HALF_LIFE = 500.0, 60.0, 90.0    # days
SKILL = [f"{k}_{z}" for z in ZONES for k in ("a", "m")] + ["a_ft", "m_ft", "sf", "fga"]
ROLE = [f"r_{z}" for z in ZONES] + ["r_ft", "r_use", "r_gp"]
ROLE_FROM = [f"a_{z}" for z in ZONES] + ["a_ft", "use", "gp"]
TEAM = ["oreb", "oreb_n", "dreb", "dreb_n", "tov", "poss", "d_tov", "d_poss",
        *[f"d_{k}_{z}" for z in ZONES for k in ("a", "m")]]
SHOT = [f"{k}_{z}" for z in ZONES for k in ("a", "m")]
STATS = (*ZONES, "ft", "sf")
VOLUME_BINS = {"rim": [0.5, 1.5, 3, 5], "mid": [0.5, 1.5, 3, 5], "corner3": [0.2, 0.6, 1.2],
               "above3": [0.3, 1, 2.5, 4.5, 6.5], "ft": [0.3, 1, 2.5, 4.5, 6.5], "sf": [2, 5, 9, 14]}
TEAM_STATS = {"oreb": ("oreb", "oreb_n"), "dreb": ("dreb", "dreb_n"), "tov": ("tov", "poss"),
              "d_tov": ("d_tov", "d_poss"), **{f"d_{z}": (f"d_m_{z}", f"d_a_{z}") for z in ZONES}}
TEAM_K = {"oreb": 200, "dreb": 200, "tov": 400, "d_tov": 400, "d_rim": 800, "d_mid": 1500,
          "d_corner3": 2500, "d_above3": 4000}
TRIP = re.compile(r"(\d) of (\d)")


# ------------------------------------------------------------------------------- one game
def zone(value: int, coordinate: dict | None, text: str) -> str:
    """clutch.features.segments.shot_zone for ESPN's coordinates, which are stats.nba.com's rounded to whole
    feet with the hoop at (25, 0). Without them, the distance in the text decides rim or mid."""
    x, y = (coordinate or {}).get("x", -10**9), (coordinate or {}).get("y", -10**9)
    if -5 <= x <= 55 and -10 <= y <= 94:                  # plays without a spot carry a huge negative value
        if value == 3:
            return "corner3" if abs(x - 25) >= 22 and y <= 9 else "above3"
        return "rim" if math.hypot(x - 25, y) <= 5.0 else "mid"
    if value == 3:
        return "above3"
    feet = re.search(r"(\d+)-foot", text)
    near = int(feet.group(1)) <= 5 if feet else bool(re.search(r"layup|dunk|tip", text, re.I))
    return "rim" if near else "mid"


def turnover(kind: str) -> bool:
    return "turnover" in kind.lower() or kind == "Traveling"


def game_logs(summary: dict, team_ids: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The counts of one finished game, as clutch.features.players.game_logs makes them from stats.nba.com:
    one row per player who shot, went to the line or turned it over (ESPN athlete id, team id, SKILL, tov,
    use, gp) and one per team (team id, TEAM). team_ids: ESPN team id -> NBA team id."""
    rows, fouls, last_shot = [], {}, None
    for p in summary.get("plays", []):
        kind, team = p["type"]["text"], team_ids.get((p.get("team") or {}).get("id"))
        who = (p.get("participants") or [{}])[0].get("athlete", {}).get("id")
        at = (p["period"]["number"], p["clock"]["displayValue"])
        if team is None:
            continue
        if kind.startswith("Free Throw"):
            if "Technical" in kind:
                continue
            trip = TRIP.search(kind)
            n, of = (int(trip.group(1)), int(trip.group(2))) if trip else (1, 1)
            shooting = fouls.get(at, "").startswith("Shooting")
            rows.append({"who": who, "team": team, "a_ft": 1.0, "m_ft": float(bool(p.get("scoringPlay"))),
                         "sf": float(n == 1 and of >= 2 and shooting)})
            last_shot = "ft"
        elif "Heave" in kind:                           # not in stats.nba.com's play-by-play
            last_shot = None
        elif p.get("shootingPlay") and p.get("pointsAttempted") in (2, 3):
            z = zone(p["pointsAttempted"], p.get("coordinate"), p.get("text", ""))
            rows.append({"who": who, "team": team, "fga": 1.0, f"a_{z}": 1.0,
                         f"m_{z}": float(bool(p.get("scoringPlay")))})
            last_shot = "fg"
        elif turnover(kind):                            # before fouls: "Offensive Foul Turnover"
            rows.append({"who": who, "team": team, "tov": 1.0})
        elif "Foul" in kind:
            fouls[at] = kind
        elif "Rebound" in kind:
            # the first rebound of a missed field goal; as in clutch.parse.possessions, not one logged at
            # 0.0 after a buzzer shot
            if last_shot == "fg" and p["clock"]["displayValue"] not in ("0.0", "0:00"):
                rows.append({"who": None, "team": team, "off" if "Offensive" in kind else "dfn": 1.0})
            last_shot = None
    cols = ["who", "team", *SKILL, "tov", "off", "dfn"]
    raw = pd.DataFrame(rows).reindex(columns=cols).fillna({c: 0.0 for c in cols[2:]})
    shots = raw.drop(columns=["off", "dfn"])
    pl = shots[shots.who.notna()].groupby(["who", "team"], as_index=False).sum()
    pl["use"], pl["gp"] = pl.fga + pl.sf + pl.tov, 1.0
    tm = raw.drop(columns="who").groupby("team").sum()
    tm["poss"] = tm.fga + tm.sf + tm.tov
    opp = tm.iloc[::-1].set_axis(tm.index)                     # the other team's row, for two teams
    out = pd.DataFrame({"oreb": tm.off, "oreb_n": tm.off + opp.dfn, "dreb": tm.dfn,
                        "dreb_n": tm.dfn + opp.off, "tov": tm.tov, "poss": tm.poss, "d_tov": opp.tov,
                        "d_poss": opp.poss,
                        **{f"d_{c}": opp[c] for c in SHOT}})
    return pl.rename(columns={"who": "espn_id", "team": "team_id"}), out.rename_axis("team_id").reset_index()


def minutes(summary: dict, team_ids: dict) -> pd.DataFrame:
    """ESPN athlete id, name, NBA team id and minutes of everyone who played, a few seconds (0) included."""
    out = []
    for side in summary.get("boxscore", {}).get("players", []):
        team = team_ids.get(side["team"]["id"])
        for block in side.get("statistics", []):
            col = block.get("names", []).index("MIN") if "MIN" in block.get("names", []) else None
            for a in block.get("athletes", []):
                mins = a["stats"][col] if col is not None and len(a.get("stats", [])) > col else ""
                if team is not None and not a.get("didNotPlay") and str(mins).isdigit():
                    out.append({"espn_id": a["athlete"]["id"], "name": a["athlete"]["displayName"],
                                "team_id": team, "minutes": float(mins)})
    return pd.DataFrame(out, columns=["espn_id", "name", "team_id", "minutes"])


# ------------------------------------------------------------------------------- counts -> ratings
def carry_forward(old: pd.DataFrame, new: pd.DataFrame, key: str, cols: list[str], source: list[str],
                  half_life: float, today: pd.Timestamp) -> pd.DataFrame:
    """clutch.update.carry_forward: the counts on file faded to `today`, plus every new game."""
    fade = lambda d: 0.5 ** ((today - d).dt.days.to_numpy() / half_life)                    # noqa: E731
    a = old.set_index(key)[cols].mul(fade(old.game_date), axis=0)
    if new.empty:
        return a
    b = new[source].mul(fade(new.game_date), axis=0).set_axis(cols, axis=1).groupby(new[key]).sum()
    return a.add(b, fill_value=0.0)


def rates(asof: pd.DataFrame, shrink: dict) -> pd.DataFrame:
    """clutch.features.players.rates: shrunk rate per stat and recent volume per game, by person id."""
    out = pd.DataFrame(index=asof.index)
    gp = asof.r_gp.to_numpy() + 0.5
    for stat in STATS:
        if stat == "sf":
            a, m, volume = (asof.fga + asof.sf).to_numpy(), asof.sf.to_numpy(), asof.r_use.to_numpy() / gp
        else:
            a, m = asof[f"a_{stat}"].to_numpy(), asof[f"m_{stat}"].to_numpy()
            volume = ((asof.r_above3 + asof.r_corner3) if stat == "ft" else asof[f"r_{stat}"]).to_numpy() / gp
        prior = np.asarray(shrink[stat]["prior"])[np.digitize(volume, VOLUME_BINS[stat])]
        out[f"p_{stat}"] = (m + shrink[stat]["k"] * prior) / (a + shrink[stat]["k"])
    for z in ZONES:
        out[f"v_{z}"] = asof[f"r_{z}"].to_numpy() / gp
    out["use"] = asof.r_use.to_numpy() / gp
    return out


def team_ratings(asof: pd.DataFrame) -> pd.DataFrame:
    """clutch.features.players.team_ratings for one date: shrunk log-odds against the league, by team id."""
    out = pd.DataFrame(index=asof.index)
    for stat, (num, den) in TEAM_STATS.items():
        lg = float(np.clip(asof[num].sum() / asof[den].sum(), .01, .99))
        p = (asof[num] + TEAM_K[stat] * lg) / (asof[den] + TEAM_K[stat])
        out[f"t_{stat}"] = (np.log(p / (1 - p)) - np.log(lg / (1 - lg))).fillna(0.0)
    return out


# ------------------------------------------------------------------------------- ESPN
def season_name(year: int) -> str:
    """ESPN's season year (2027) as the NBA writes it (2026-27)."""
    return f"{year - 1}-{str(year)[2:]}"


def team_map(teams: pd.Series, competitors: list[dict]) -> dict:
    """ESPN team id -> NBA team id, by name. teams: NBA team id -> full name."""
    by_name = {live.plain(n): i for i, n in teams.items()}
    out = {}
    for c in competitors:
        name = live.plain(c["team"]["displayName"])
        if live.ALIASES.get(name, name) in by_name:
            out[c["team"]["id"]] = int(by_name[live.ALIASES.get(name, name)])
    return out


def finished(day: date, get) -> tuple[list[dict], bool]:
    """The finished games of one day (Eastern) that count, and whether every game of that day is over."""
    events = get("scoreboard", dates=f"{day:%Y%m%d}").get("events", [])
    over = [e["status"]["type"]["state"] == "post" for e in events]
    games = [{"id": e["id"], "day": day.isoformat(), "season": season_name(e["season"]["year"]),
              "competitors": e["competitions"][0]["competitors"]}
             for e, done in zip(events, over, strict=True)
             if done and e["season"]["type"] in SEASON_TYPES
             and (e["competitions"][0].get("type") or {}).get("abbreviation") not in NOT_COUNTED]
    return games, all(over)


def game(g: dict, teams: pd.Series, folder: Path, get) -> dict | None:
    """The counts of one finished game, from the cache or from ESPN; None if ESPN's log is not complete
    yet (it neither ends the game nor reaches the final score) or a team is not an NBA team. A log can end
    the game a basket off the final score: a scoring change that never reached the log."""
    f = folder / f"{g['id']}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    ids = team_map(teams, g["competitors"])
    if len(ids) != 2:
        return None
    s = get("summary", event=g["id"])
    final = {c["team"]["id"]: int(c.get("score") or -1)
             for c in s["header"]["competitions"][0]["competitors"]}
    last = (s.get("plays") or [{}])[-1]
    home = next(c["team"]["id"] for c in g["competitors"] if c["homeAway"] == "home")
    away = next(c["team"]["id"] for c in g["competitors"] if c["homeAway"] == "away")
    ended = (last.get("type") or {}).get("text") == "End Game"
    if not ended and (last.get("homeScore"), last.get("awayScore")) != (final.get(home), final.get(away)):
        return None
    pl, tm = game_logs(s, ids)
    out = {"day": g["day"], "season": g["season"], "players": pl.to_dict("records"),
           "teams": tm.to_dict("records"), "minutes": minutes(s, ids).to_dict("records")}
    _write(f, json.dumps(out))
    return out


def rosters(teams: pd.Series, get) -> pd.DataFrame:
    """ESPN athlete id, name, NBA team id and injury status of everyone on a roster."""
    listed = [t["team"] for t in get("teams")["sports"][0]["leagues"][0]["teams"]]
    ids = team_map(teams, [{"team": t} for t in listed])
    with ThreadPoolExecutor(4) as ex:
        pages = list(ex.map(lambda t: (ids.get(t["id"]), get(f"teams/{t['id']}/roster")), listed))
    rows = [{"espn_id": a["id"], "name": a["displayName"], "team_id": team,
             "status": (a.get("injuries") or [{}])[0].get("status", "")}
            for team, page in pages if team is not None for a in page.get("athletes", [])]
    return pd.DataFrame(rows, columns=["espn_id", "name", "team_id", "status"])


def person_ids(espn: pd.DataFrame, known: pd.DataFrame) -> dict:
    """ESPN athlete id -> person id, by name as the live page matches them, a player of the same team first;
    someone the counts do not know (a debut) gets an id of his own, minus the ESPN id."""
    by_name = {}
    for pid, name, team in zip(known.index, known.name, known.team_id, strict=True):
        by_name.setdefault(live.plain(name), []).append((pid, team))
    out = {}
    for e, name, team in zip(espn.espn_id, espn.name, espn.team_id, strict=True):
        found = by_name.get(live.plain(name), [])
        mine = [p for p, t in found if t == team]
        out[e] = (mine or [p for p, _ in found] or [-int(e)])[0]
    return out


# ------------------------------------------------------------------------------- refresh
def _write(path: Path, text: str | None = None, frame: pd.DataFrame | None = None) -> None:
    """Replace a file at once, so a page never reads half of one."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    if frame is not None:
        frame.to_parquet(tmp, index=False)
    else:
        tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def refresh(data: Path = engine.DATA, cache: Path = CACHE, get=live.get, today: date | None = None) -> dict:
    """Bring the ratings in `data` up to date with ESPN, into cache/current. Returns the new info."""
    base = json.loads((data / "side_models.json").read_text(encoding="utf-8"))
    counts = pd.read_parquet(data / "counts.parquet").set_index("person_id")
    tcounts = pd.read_parquet(data / "team_counts.parquet")
    teams = pd.read_parquet(data / "teams.parquet").set_index("team_id")
    abbr = pd.read_parquet(data / "players.parquet").groupby("team_id").team.first()
    folder, current = cache / GAMES, cache / "current"
    folder.mkdir(parents=True, exist_ok=True)
    current.mkdir(parents=True, exist_ok=True)

    # every finished game since the counts were made; a day is asked again until all of its games are over
    start, today = counts.game_date.iloc[0].date(), today or live.nba_today()
    done_file = folder / "days.json"
    done = set(json.loads(done_file.read_text())) if done_file.exists() else set()
    found = []
    for d in (start + timedelta(n) for n in range((today - start).days + 1)):
        if d.isoformat() in done:
            found += json.loads((folder / f"day_{d}.json").read_text())
            continue
        games, over = finished(d, get)
        found += games
        if over and d < today:
            _write(folder / f"day_{d}.json", json.dumps(games))
            done.add(d.isoformat())
    _write(done_file, json.dumps(sorted(done)))
    with ThreadPoolExecutor(6) as ex:
        logs = [x for x in ex.map(lambda g: game(g, teams.name, folder, get), found) if x is not None]

    # players: ESPN ids -> person ids, then the counts carried forward to the day after the last game
    who = rosters(teams.name, get)
    box = pd.DataFrame([r | {"day": x["day"], "season": x["season"]} for x in logs for r in x["minutes"]],
                       columns=["espn_id", "name", "team_id", "minutes", "day", "season"])
    pid = person_ids(pd.concat([who[["espn_id", "name", "team_id"]], box[["espn_id", "name", "team_id"]]])
                     .drop_duplicates("espn_id", keep="last"), counts)
    pl = pd.DataFrame([r | {"game_date": x["day"]} for x in logs for r in x["players"]])
    tm = pd.DataFrame([r | {"game_date": x["day"]} for x in logs for r in x["teams"]])
    last = max([x["day"] for x in logs], default=base["through"])
    through = max(date.fromisoformat(base["through"]), date.fromisoformat(last))
    stamp = pd.Timestamp(through + timedelta(1))
    old = counts.reset_index()
    if not pl.empty:
        pl["person_id"] = pl.espn_id.map(pid)
        pl["game_date"] = pd.to_datetime(pl.game_date)
        tm["game_date"] = pd.to_datetime(tm.game_date)
    else:
        pl = pd.DataFrame(columns=["person_id", "game_date", *SKILL, *ROLE_FROM])
        tm = pd.DataFrame(columns=["team_id", "game_date", *TEAM])
    skill = carry_forward(old, pl, "person_id", SKILL, SKILL, SKILL_HALF_LIFE, stamp)
    role = carry_forward(old, pl, "person_id", ROLE, ROLE_FROM, ROLE_HALF_LIFE, stamp)
    asof = skill.join(role)
    tasof = carry_forward(tcounts, tm, "team_id", TEAM, TEAM, TEAM_HALF_LIFE, stamp)

    # who is on which team now, with games and minutes of the season being played
    season = max([x["season"] for x in logs], default=base.get("current_season"))
    same = box[box.season == season]
    gp = same.groupby(same.espn_id.map(pid)).minutes.agg(["size", "sum"])
    if season == base.get("current_season"):
        gp = gp.add(counts[["gp_season", "min_season"]].set_axis(["size", "sum"], axis=1), fill_value=0)
    who["person_id"] = who.espn_id.map(pid)
    who = who.drop_duplicates("person_id").set_index("person_id")
    # everyone on a roster who has played; ESPN's spelling of the names, which the live page matches
    players = rates(asof, base["models"]["shrink"]).join(who[["name", "team_id", "status"]], how="inner")
    players = players.assign(team=players.team_id.map(abbr), gp=gp["size"].reindex(players.index).fillna(0),
                             minutes=gp["sum"].reindex(players.index).fillna(0))
    players = players.rename_axis("person_id").reset_index()[
        ["person_id", "name", "team_id", "team", "gp", "minutes", "status", *PLAYER_COLS]]
    t = team_ratings(tasof).join(teams.name, how="inner").rename_axis("team_id").reset_index()
    info = {**base, "through": through.isoformat(), "rosters": today.isoformat(), "injuries": True,
            "baseline": base["through"], "source": "ESPN"}
    _write(current / "players.parquet", frame=players)
    _write(current / "teams.parquet", frame=t[["team_id", "name", *TEAM_COLS]])
    _write(current / "side_models.json", json.dumps(info, indent=1))                 # last: marks it complete
    log.info("ratings through %s from %d ESPN games; %d players on rosters", through, len(logs), len(players))
    return info


def data_dir(data: Path = engine.DATA, cache: Path = CACHE) -> Path:
    """Where the pages read the ratings: the refreshed copy once it is complete and built on the data that
    ships with the app, else the data itself."""
    try:
        mine = json.loads((cache / "current" / "side_models.json").read_text(encoding="utf-8"))
        base = json.loads((data / "side_models.json").read_text(encoding="utf-8"))
        if mine.get("baseline") == base.get("through"):
            return cache / "current"
    except (OSError, ValueError):
        pass
    return data


def start(every: float = EVERY) -> threading.Thread | None:
    """Refresh now and every `every` seconds after, in a thread of its own; nothing when CLUTCH_REFRESH=0
    or the data has no counts (an older bundle). A failed refresh leaves the last good one in place."""
    if os.environ.get("CLUTCH_REFRESH") == "0" or not (engine.DATA / "counts.parquet").exists():
        return None

    def loop():
        while True:
            try:
                refresh()
            except Exception:                    # the feed is unofficial: never let it stop the dashboard
                log.exception("refreshing from ESPN failed; keeping the ratings there are")
            time.sleep(every)

    t = threading.Thread(target=loop, name="clutch-refresh", daemon=True)
    t.start()
    return t
