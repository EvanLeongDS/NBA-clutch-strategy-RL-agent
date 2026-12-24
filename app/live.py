"""Live games: ESPN's public feed as the game states the network needs, and its advice for both teams.

The feed (scoreboard and play log) is unofficial and runs some seconds behind the arena. Everything is
rebuilt from the whole play log on every update, so nothing is lost when the page is opened late, and a
finished game can be replayed through the same code.

A game is in the clutch when 2:00 or less is left in the 4th quarter or overtime and the score is within 6,
the same definition as everywhere else in this project.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import engine
import numpy as np
import pandas as pd
import requests

FEED = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/"
SECONDS, MARGIN = 120, 6
TIMEOUT = 8                                         # seconds to wait for the feed
ALIASES = {"la clippers": "los angeles clippers"}   # ESPN's name -> ours
try:                                                # the NBA's schedule is in Eastern time
    EASTERN = ZoneInfo("America/New_York")
except ZoneInfoNotFoundError:                       # no time zone data: standard time all year
    EASTERN = timezone(timedelta(hours=-5))

# Fouls that count toward the team-foul limit (the same ones as clutch.parse.events)
TEAM_FOULS = ("personal foul", "shooting foul", "loose ball foul", "take foul", "away from play",
              "clear path", "flagrant", "inbound")
KEEP_BALL = ("away from play", "clear path", "flagrant", "inbound")          # free throws and the ball


# ------------------------------------------------------------------------------- feed
def get(path: str, **params) -> dict:
    r = requests.get(FEED + path, params=params, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


def plain(name: str) -> str:
    """A name reduced to what two sources agree on: no accents, punctuation or Jr./III."""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.sub(r" (jr|sr|ii|iii|iv|v)$", "", re.sub(r"[^a-z ]", "", s)).strip()


def seconds(clock: str) -> float:
    """'1:02' or '39.2' -> seconds left in the period."""
    minutes, _, rest = str(clock).rpartition(":")
    return 60 * int(minutes or 0) + float(rest or 0)


def clock_text(t: float) -> str:
    return f"{int(t) // 60}:{int(t) % 60:02d}" if t >= 60 else f"{t:.1f}"


def period_text(period: int) -> str:
    return f"Q{period}" if period <= 4 else ("OT" if period == 5 else f"{period - 4}OT")


def in_clutch(period: int, clock: float, margin: int) -> bool:
    return period >= 4 and 0 < clock <= SECONDS and abs(margin) <= MARGIN


@dataclass(frozen=True)
class Game:
    """One line of the scoreboard. Teams are ESPN ids; `names` holds their full names."""
    id: str
    home: str
    away: str
    names: dict
    score: dict
    state: str                    # pre, in or post
    detail: str                   # "7:30 PM EST", "2:31 - 4th", "Final"
    period: int
    clock: float
    start: datetime

    @property
    def margin(self) -> int:
        return self.score[self.home] - self.score[self.away]

    @property
    def clutch(self) -> bool:
        return self.state == "in" and in_clutch(self.period, self.clock, self.margin)

    @property
    def overtime(self) -> bool:
        return self.state == "in" and self.period >= 5

    @property
    def close(self) -> bool:
        """Late and close enough to become a clutch game soon."""
        return self.state == "in" and self.period >= 4 and self.clock <= 300 and abs(self.margin) <= 10


def nba_today() -> date:
    return datetime.now(EASTERN).date()


def slate(data: dict) -> date | None:
    """The day a scoreboard is about. Asked without a date, ESPN answers with today's games, or on a day
    without any, with the next day that has some."""
    if day := (data.get("day") or {}).get("date"):
        return date.fromisoformat(day[:10])
    starts = [datetime.fromisoformat(e["date"].replace("Z", "+00:00")) for e in data.get("events", [])]
    return min(starts).astimezone(EASTERN).date() if starts else None


def scoreboard(data: dict) -> list[Game]:
    out = []
    for e in data.get("events", []):
        s, teams = e["status"], e["competitions"][0]["competitors"]
        side = {t["homeAway"]: t["team"]["id"] for t in teams}
        out.append(Game(
            e["id"], side["home"], side["away"], {t["team"]["id"]: t["team"]["displayName"] for t in teams},
            {t["team"]["id"]: int(t.get("score") or 0) for t in teams}, s["type"]["state"],
            s["type"]["shortDetail"], int(s.get("period") or 0), seconds(s.get("displayClock") or 0),
            datetime.fromisoformat(e["date"].replace("Z", "+00:00"))))
    return out


# ------------------------------------------------------------------------------- play log -> states
@dataclass(frozen=True)
class Moment:
    """The game right after one play."""
    period: int
    clock: float
    text: str
    at: str                       # when it was logged (UTC)
    score: dict
    ball: str | None              # who has the ball
    waiting: str                  # "" when somebody can decide; else "rebound", "free throws", "jump ball"
    after_timeout: bool           # the team with the ball just called one
    to_give: dict                 # fouls to give, 0 or 1
    timeouts: dict
    floor: dict = field(hash=False)            # five names per team, or None when unknown
    n: int = 0                                  # its place among the moments of the game
    actor: str | None = None                    # the team that made the play, when the log says

    def margin(self, team: str) -> int:
        return self.score[team] - next(v for k, v in self.score.items() if k != team)

    @property
    def clutch(self) -> bool:
        return in_clutch(self.period, self.clock, max(self.score.values()) - min(self.score.values()))


def fouls_to_give(total: int, last2: int, period: int, clock: float) -> int:
    """clutch.parse.possessions.fouls_to_give; the dashboard does not install that package."""
    left = max(0, (4 if period <= 4 else 3) - total)
    return min(left, max(0, 1 - last2)) if clock <= 120 else left


def timeouts_left(game: int, period_: int, last3: int, period: int, clock: float) -> int:
    """clutch.parse.possessions.timeouts_left."""
    if period >= 5:
        return max(0, 2 - period_)
    left = 7 - game
    if period == 4:
        left = min(left, 4 - period_)
        if clock <= 180:
            left = min(left, 2 - last3)
    return max(0, left)


def moments(summary: dict) -> list[Moment]:
    """Every state of the 4th quarter's last 2:00 and of every overtime, in order. Only the last 2:00 of a
    period can be a decision (decisions); the rest of an overtime keeps the score and the last play."""
    side = {t["homeAway"]: t["id"] for t in summary["header"]["competitions"][0]["competitors"]}
    teams = (side["home"], side["away"])
    other = {teams[0]: teams[1], teams[1]: teams[0]}
    names, floor, team_of, team_id = {}, {t: set() for t in teams}, {}, {}
    for b in summary.get("boxscore", {}).get("players", []):
        for a in (a for s in b.get("statistics", []) for a in s.get("athletes", [])):
            pid = a["athlete"]["id"]
            names[pid], team_id[pid] = a["athlete"]["displayName"], b["team"]["id"]
            team_of[plain(names[pid])] = b["team"]["id"]
            if a.get("starter"):
                floor[b["team"]["id"]].add(pid)

    fouls, used = {}, {t: [] for t in teams}        # [fouls, in the last 2:00] by period; (period, clock)
    ball, waiting, timeout_by, keeps, live_miss, out = None, "", None, False, False, []
    for p in summary.get("plays") or []:
        kind, text = p["type"]["text"].lower().strip(), (p.get("text") or "").strip()
        period, clock = p["period"]["number"], seconds(p["clock"]["displayValue"])
        who = [x["athlete"]["id"] for x in p.get("participants", [])]
        team = team_id.get(who[0]) if who else None              # the feed sometimes names the wrong team
        team = team or p.get("team", {}).get("id")
        team = team if team in other else None
        mine = {t: fouls.setdefault((period, t), [0, 0]) for t in teams}

        if kind == "substitution":
            if team and len(who) == 2:
                floor[team].discard(who[1])
                floor[team].add(who[0])
        elif "timeout" in kind:
            if team:
                used[team].append((period, clock))
                timeout_by = team
        elif kind.startswith("end "):
            ball, waiting = None, "jump ball"
        elif kind.startswith("jump") and "ball" in kind and not p.get("shootingPlay"):
            m = re.search(r"\((.+?) gains possession\)", text)
            ball = team_of.get(plain(m[1])) if m else None
            waiting = "" if ball else "jump ball"
        elif team and kind.startswith("free throw"):
            m = re.search(r"(\d) of (\d)", kind)
            if "technical" not in kind and m:
                last, made = m[1] == m[2], bool(p.get("scoringPlay"))
                ball, waiting = team, "" if last else "free throws"
                if last and not (keeps or "flagrant" in kind or "clear path" in kind):
                    ball, waiting = (other[team], "") if made else (None, "rebound")
                live_miss, timeout_by = waiting == "rebound", None
        elif team and "rebound" in kind:
            if waiting == "rebound" or live_miss:   # not the one logged between two free throws
                ball, waiting, live_miss, timeout_by = team, "", False, None
        elif team and "turnover" in kind:
            ball, waiting, timeout_by = other[team], "", None
        elif team and ("offensive foul" in kind or "offensive charge" in kind):
            ball, waiting, timeout_by = other[team], "", None
        elif team and any(k in kind for k in TEAM_FOULS) and "technical" not in kind:
            keeps = any(k in kind for k in KEEP_BALL)
            trip = "shooting" in kind or keeps or fouls_to_give(*mine[team], period, clock) == 0
            mine[team][0] += 1
            mine[team][1] += clock <= 120
            ball, waiting, live_miss, timeout_by = other[team], "free throws" if trip else "", False, None
        elif team and p.get("shootingPlay"):
            made = bool(p.get("scoringPlay"))
            ball, waiting = (other[team], "") if made else (None, "rebound")
            live_miss, timeout_by, keeps = not made, None, False

        if period < 4 or period == 4 and clock > SECONDS:
            continue
        score = {teams[0]: p["homeScore"], teams[1]: p["awayScore"]}
        out.append(Moment(
            period, clock, text, p.get("wallclock") or "", score, ball, waiting,
            ball is not None and timeout_by == ball,
            {t: int(fouls_to_give(*mine[t], period, clock) > 0) for t in teams},
            {t: timeouts_left(len(used[t]), sum(n == period for n, _ in used[t]),
                              sum(n == period and c <= 180 for n, c in used[t]), period, clock)
             for t in teams},
            {t: tuple(sorted(names.get(i, "") for i in floor[t])) if len(floor[t]) == 5 else None
             for t in teams}, len(out), team))
    return out


def roster(summary: dict) -> dict[str, dict]:
    """Everybody in the box score by name: team, ESPN id, jersey number and position (the last two when
    given)."""
    out = {}
    for b in summary.get("boxscore", {}).get("players", []):
        for a in (a["athlete"] for s in b.get("statistics", []) for a in s.get("athletes", [])):
            out[a["displayName"]] = {"team": b["team"]["id"], "id": a["id"], "jersey": a.get("jersey", ""),
                                     "position": (a.get("position") or {}).get("abbreviation", "")}
    return out


def scoring(states: list[Moment], after: int, upto: int) -> list[tuple[Moment, str, int]]:
    """The plays that scored after moment number `after` and up to `upto` (Moment.n): (the game right after
    the play, the team that scored, points)."""
    out = []
    for before, m in zip(states, states[1:], strict=False):
        if after < m.n <= upto and m.score != before.score:
            team = max(m.score, key=lambda k: m.score[k] - before.score[k])
            out.append((m, team, m.score[team] - before.score[team]))
    return out


def catch_up(m: Moment, game: Game) -> Moment:
    """The same moment with the running clock of the scoreboard, which moves between plays."""
    running = m.ball is not None and not m.waiting and game.state == "in" and game.period == m.period
    return replace(m, clock=game.clock) if running and 0 < game.clock < m.clock else m


# ------------------------------------------------------------------------------- advice
class Advisor:
    """The network's advice for both teams of one game. Lineups it cannot rate count as average ones."""

    def __init__(self, net: engine.Network, ratings: tuple, names: dict, home: str | None):
        """names: ESPN team id -> full name. home: the ESPN id of the home team, None on a neutral court."""
        self.net, (self.players, self.teams, self.info) = net, ratings
        by_name = {plain(n): i for i, n in self.teams.name.items()}
        self.team = {t: by_name.get(ALIASES.get(plain(n), plain(n))) for t, n in names.items()}
        self.home, self.cache, self.q, self.tables = home, {}, {}, {}
        self.by_name = {}
        for pid, name in self.players.name.items():
            self.by_name.setdefault(plain(name), []).append(pid)

    def five(self, team: str, floor: tuple | None) -> pd.DataFrame | None:
        """Rows of the ratings table for the five on the floor, None unless all five are rated."""
        ids = []
        for name in floor or ():
            found = self.by_name.get(plain(name), [])
            mine = [i for i in found if self.players.team_id[i] == self.team[team]]
            ids += (mine or found)[:1]
        return self.players.loc[ids] if len(ids) == 5 else None

    def side(self, team: str, floor: tuple | None):
        """(network inputs, five) of one team."""
        if (team, floor) not in self.cache:
            five, court = self.five(team, floor), 0.0
            if self.home is not None:
                court = 0.5 if team == self.home else -0.5
            z = self.net.average if five is None else engine.side(
                five, self.teams.loc[self.team[team]] if self.team[team] in self.teams.index else None, court,
                self.info["models"])
            self.cache[team, floor] = z, five
        return self.cache[team, floor]

    def _key(self, m: Moment, team: str, t: int | None) -> tuple:
        """What the advice depends on: both fives and the situation, as `team` sees it."""
        opp = next(k for k in m.score if k != team)
        s = engine.Situation(
            int(np.clip(np.floor(m.clock) if t is None else t, 1, SECONDS)), m.margin(team), m.ball == team,
            m.after_timeout and m.ball == team and t is None, m.to_give[team], m.to_give[opp],
            min(m.timeouts[team], 2), min(m.timeouts[opp], 2))
        return team, opp, m.floor[team], m.floor[opp], s

    def values(self, m: Moment, team: str, t: int | None = None) -> np.ndarray:
        """Win probability of every action (engine.OFFENSE + engine.DEFENSE; NaN = not allowed)."""
        key = self._key(m, team, t)
        if key not in self.q:
            if len(self.q) > 100_000:                    # one game needs a few thousand
                self.q.clear()
                self.tables.clear()
            team, opp, mine, theirs, s = key
            self.q[key] = self.net.values(s, self.side(team, mine)[0], self.side(opp, theirs)[0])
        return self.q[key]

    def names(self, m: Moment, team: str) -> tuple[str, str]:
        """(our star, their worst free-throw shooter) for the labels."""
        opp = next(k for k in m.score if k != team)
        five, their_five = self.side(team, m.floor[team])[1], self.side(opp, m.floor[opp])[1]
        star = "the star" if five is None else five.name.iloc[engine.star_of(five)]
        worst = ("their weakest shooter" if their_five is None
                 else their_five.name.iloc[engine.worst_free_throws(their_five)])
        return star, worst

    def table(self, m: Moment, team: str, t: int | None = None) -> pd.DataFrame:
        """Every action `team` has at this moment, best first. t: the same moment with t seconds left."""
        key = self._key(m, team, t)
        if key not in self.tables:
            self.tables[key] = engine.action_table(self.values(m, team, t), *self.names(m, team),
                                                   m.margin(team) < 0)
        return self.tables[key]

    def plan(self, m: Moment, team: str) -> pd.DataFrame:
        """The advice if nothing changes while the clock runs down: from, to (seconds left), label, win.
        It only switches when another action is better by more than the network's own error."""
        rows, now, star, worst = [], None, *self.names(m, team)
        label = [engine.label(a, star, worst, m.margin(team) < 0) for a in engine.OFFENSE + engine.DEFENSE]
        ts = range(int(np.clip(np.floor(m.clock), 1, SECONDS)), 0, -1)
        new = [k for k in (self._key(m, team, t) for t in ts) if k not in self.q]
        if new:                                         # every second still to come, in one pass
            _, opp, mine, theirs, _ = new[0]
            us, them = self.side(team, mine)[0], self.side(opp, theirs)[0]
            q = self.net.values_many([k[-1] for k in new], us, them)
            self.q.update(zip(new, q, strict=True))
        for t in ts:
            q = self.values(m, team, t)
            best = int(np.nanargmax(q))
            if now is None or np.isnan(q[now]) or q[best] - q[now] > engine.NEAR_TIE:
                now = best
                rows.append({"from": t, "to": t, "label": label[now], "win": float(q[now])})
            rows[-1]["to"] = t
        return pd.DataFrame(rows)

    def win(self, m: Moment, team: str) -> float:
        return float(self.table(m, team).win.iloc[0])


def decisions(ms: list[Moment]) -> list[Moment]:
    """The moments somebody can decide something: in the clutch, with the ball in a team's hands. Several log
    lines about the same state (substitutions, reviews) count once."""
    out = []
    for m in ms:
        if not m.clutch or m.waiting or m.ball is None:
            continue
        same = out and (out[-1].period, out[-1].clock, out[-1].ball, out[-1].score) == (
            m.period, m.clock, m.ball, m.score)
        if same:
            if m.text.count(" enters the game"):
                m = replace(m, text=out[-1].text, actor=out[-1].actor)
            out.pop()
        out.append(m)
    return out
