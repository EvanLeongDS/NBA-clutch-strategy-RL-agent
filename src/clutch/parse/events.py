"""Turn a raw PlayByPlayV3 action list into a clean, typed event table.

Quirks of the V3 feed handled here:
- The clock is an ISO-8601 duration string, e.g. "PT01M23.40S".
- scoreHome / scoreAway are only filled on scoring events (blank otherwise).
- Team-level events (team rebounds, shot-clock turnovers, timeouts) have
  teamId == 0 and carry the team id in personId instead.
- Steals and blocks have an empty actionType.
- Foul descriptions carry the team-foul count, "(P3.T4)", or "(P3.PN)" when
  the fouling team is already in the penalty.
"""

from __future__ import annotations

import re

import pandas as pd

_CLOCK_RE = re.compile(r"PT(\d+)M([\d.]+)S")
_FT_RE = re.compile(r"(\d) of (\d)")
_FOUL_MARKER_RE = re.compile(r"\(P\d+\.(T\d+|PN)\)")
_PTS_RE = re.compile(r"\(\d+ PTS\)")

# Foul subtypes that count toward the team-foul limit. Offensive fouls,
# technicals and defensive 3-seconds do not.
TEAM_FOUL_SUBTYPES = frozenset({
    "Personal", "Shooting", "Loose Ball", "Personal Take", "Transition Take",
    "Away From Play", "Clear Path", "Flagrant Type 1", "Flagrant Type 2", "Inbound",
})
OFFENSIVE_FOUL_SUBTYPES = frozenset({"Offensive", "Offensive Charge"})

NON_TEAM_FOUL_SUBTYPES = frozenset({"Defense 3 Second", "Flopping", "Bench", "Double Personal"})

# Older seasons (2016-17 era) log blocking fouls separately; they are ordinary
# shooting / personal fouls for possession and team-foul purposes.
FOUL_SUBTYPE_ALIASES = {"Shooting Block": "Shooting", "Personal Block": "Personal"}

EVENT_COLUMNS = [
    "game_id", "event_num", "action_number", "period", "clock", "team_id", "is_home",
    "etype", "subtype", "person_id", "player_name", "description",
    "shot_value", "shot_made", "shot_distance", "x", "y",
    "ft_num", "ft_of", "ft_kind",
    "team_foul", "foul_marker", "points", "score_home", "score_away",
]


def parse_clock(s: str) -> float:
    """'PT01M23.40S' -> 83.4 seconds left in the period."""
    m = _CLOCK_RE.match(s or "")
    if not m:
        return float("nan")
    return int(m.group(1)) * 60 + float(m.group(2))


def _etype(action_type: str, description: str, subtype: str) -> str:
    match action_type:
        case "Made Shot" | "Missed Shot":
            return "fg"
        case "Free Throw":
            return "ft"
        case "Rebound":
            return "rebound"
        case "Turnover":
            return "other" if "No Turnover" in description else "turnover"
        case "Foul":
            return "foul"
        case "Violation":
            return "violation"
        case "Timeout":
            return "timeout"
        case "Substitution":
            return "sub"
        case "Jump Ball":
            return "jumpball"
        case "Instant Replay":
            return "replay"
        case "period":
            return "period_start" if subtype == "start" else "period_end"
        case "":
            if " BLOCK " in f" {description} ":
                return "block"
            if " STEAL " in f" {description} ":
                return "steal"
    return "other"


def _ft_kind(subtype: str) -> str:
    if "Technical" in subtype:
        return "technical"
    if "Flagrant" in subtype:
        return "flagrant"
    if "Clear Path" in subtype:
        return "clear_path"
    return "normal"


def normalize_events(actions: list[dict], game_id: str, home_id: int, away_id: int) -> pd.DataFrame:
    teams = {home_id, away_id}
    rows = []
    for i, a in enumerate(actions):
        desc = a.get("description") or ""
        sub = a.get("subType") or ""
        if a.get("actionType") == "Foul":
            sub = FOUL_SUBTYPE_ALIASES.get(sub, sub)
        etype = _etype(a.get("actionType") or "", desc, sub)

        team = a.get("teamId") or 0
        if team == 0 and a.get("personId") in teams:
            team = a["personId"]  # team-level event
        team = team if team in teams else None

        shot_value = shot_made = ft_num = ft_of = ft_kind = None
        points = 0
        if etype == "fg":
            shot_value = int(a.get("shotValue") or 0) or (3 if "3PT" in desc else 2)
            shot_made = a.get("actionType") == "Made Shot"
            points = shot_value if shot_made else 0
        elif etype == "ft":
            # A made FT always carries the shooter's running total, "(11 PTS)".
            # Testing for "MISS" instead fails twice over: a case-insensitive check
            # reads every make by Yves Missi ("Missi Free Throw 1 of 2 (1 PTS)") as a
            # miss, and some 2016-17 misses are logged bare ("Free Throw 2 of 2").
            shot_made = _PTS_RE.search(desc) is not None
            ft_kind = _ft_kind(sub)
            m = _FT_RE.search(sub)
            if m:
                ft_num, ft_of = int(m.group(1)), int(m.group(2))
            else:  # technical FTs have no "n of N"
                ft_num, ft_of = 1, 1
            points = 1 if shot_made else 0

        foul_marker = None
        team_foul = False
        if etype == "foul":
            m = _FOUL_MARKER_RE.search(desc)
            foul_marker = m.group(1) if m else None
            if "Technical" in sub or sub in NON_TEAM_FOUL_SUBTYPES:
                team_foul = False  # technicals carry a technical count, not a team-foul count
            elif foul_marker is not None:
                # Let the scorer decide what counts: which fouls are team fouls changed
                # over time (charges carried a team-foul number through 2017-18, not now).
                team_foul = True
            else:
                team_foul = sub in TEAM_FOUL_SUBTYPES

        rows.append({
            "game_id": game_id,
            "event_num": i,
            "action_number": a.get("actionNumber"),
            "period": a.get("period"),
            "clock": parse_clock(a.get("clock")),
            "team_id": team,
            "is_home": None if team is None else team == home_id,
            "etype": etype,
            "subtype": sub,
            "person_id": a.get("personId") or None,
            "player_name": a.get("playerNameI") or None,
            "description": desc,
            "shot_value": shot_value,
            "shot_made": shot_made,
            "shot_distance": a.get("shotDistance") if etype == "fg" else None,
            "x": a.get("xLegacy") if etype == "fg" else None,
            "y": a.get("yLegacy") if etype == "fg" else None,
            "ft_num": ft_num,
            "ft_of": ft_of,
            "ft_kind": ft_kind,
            "team_foul": team_foul,
            "foul_marker": foul_marker,
            "points": points,
            "score_home": a.get("scoreHome") or None,
            "score_away": a.get("scoreAway") or None,
        })

    ev = pd.DataFrame(rows, columns=EVENT_COLUMNS)
    # Keep the feed's own running score for auditing, but derive the score we use
    # from summed event points: the feed's score fields are occasionally wrong
    # (~0.5% of games end with a feed score that disagrees with the box score),
    # while summed event points matched the box score in every game checked.
    for col in ("score_home", "score_away"):
        ev[col + "_feed"] = pd.to_numeric(ev[col]).ffill().fillna(0).astype(int)
    ev["score_home"] = ev["points"].where(ev["is_home"] == True, 0).cumsum().astype(int)  # noqa: E712
    ev["score_away"] = ev["points"].where(ev["is_home"] == False, 0).cumsum().astype(int)  # noqa: E712
    return ev
