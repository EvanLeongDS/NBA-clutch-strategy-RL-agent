"""Reconstruct possessions and game state from a normalized event table.

A possession ends on:
  - a made field goal (unless an and-one free throw follows at the same clock),
  - the last free throw of a trip, if made (unless the foul gives the shooting
    team the ball back: flagrant, clear path, away-from-play, take foul),
  - a defensive rebound (live misses only; the dead-ball team rebounds the feed
    records after a missed first free throw are ignored),
  - a turnover,
  - a team foul committed by the team with the ball (e.g. a loose-ball foul by
    the offense on a rebound),
  - the end of a period.

If a team takes an offensive action (shot, FT, turnover, offensive foul) while
the parser thinks the other team has the ball, the parser starts a new
possession and counts an "inferred" boundary. Jump balls and the odd mis-ordered
event cause these. The per-game count is reported as a data-quality metric.

Game state captured at the start of each possession:
  - score and margin (offense's perspective),
  - fouls to give for both teams,
  - timeouts left for both teams.
"""

from __future__ import annotations

from collections import defaultdict

import pandas as pd

# A foul of one of these types gives the fouled team its FTs AND the ball back.
# (Inbound fouls are treated like away-from-play fouls: 1 FT + the ball.)
RETAIN_FOUL_SUBTYPES = frozenset({"Flagrant Type 1", "Flagrant Type 2", "Clear Path", "Away From Play",
                                  "Inbound"})


def foul_limit(period: int) -> int:
    """Team fouls allowed before the penalty: 4 per quarter, 3 per overtime."""
    return 4 if period <= 4 else 3


def fouls_to_give(team_fouls: int, fouls_last2: int, period: int, clock: float) -> int:
    """Fouls a team can commit before the opponent shoots free throws.

    Rule: penalty on the 5th team foul of a quarter (4th in OT), but in the
    last 2:00 of a period the 2nd team foul inside those 2:00 is a penalty foul
    no matter what. So inside 2:00 the answer is always 0 or 1.
    """
    ftg = max(0, foul_limit(period) - team_fouls)
    if clock <= 120:
        ftg = min(ftg, max(0, 1 - fouls_last2))
    return ftg


def timeouts_left(used_game: int, used_period: int, used_last3: int, period: int, clock: float) -> int:
    """NBA rules since 2017-18: 7 per game, at most 4 in the 4th quarter, at most
    2 after the 3:00 mark of the 4th quarter; 2 per overtime period."""
    if period >= 5:
        return max(0, 2 - used_period)
    left = 7 - used_game
    if period == 4:
        left = min(left, 4 - used_period)
        if clock <= 180:
            left = min(left, 2 - used_last3)
    return max(0, left)


def build_possessions(ev: pd.DataFrame, home_id: int, away_id: int):
    """Return (event annotations DataFrame, possessions DataFrame, dq dict)."""
    other = {home_id: away_id, away_id: home_id}
    recs = ev.to_dict("records")
    n = len(recs)
    game_id = recs[0]["game_id"] if recs else None

    ann = {
        "poss_num": [None] * n,
        "offense_team_id": [None] * n,
        "rebound_kind": [None] * n,         # off / def / dead
        "rebound_shot_value": [None] * n,   # 1 (FT), 2 or 3: what was missed
        "ftg_before": [None] * n,           # fouler's fouls-to-give before a team foul
        "ft_foul_subtype": [None] * n,      # the foul that caused this FT trip
    }
    possessions: list[dict] = []

    fouls = defaultdict(lambda: [0, 0])  # (period, team) -> [team fouls, fouls in last 2:00]
    to_game = defaultdict(int)
    to_period = defaultdict(int)          # (period, team)
    to_last3 = defaultdict(int)           # (period, team), 4th quarter only

    state = {"cur": None, "offense": None}
    score = {home_id: 0, away_id: 0}
    last_shot: dict | None = None
    trip_foul: dict | None = None
    period = None
    prev_clock = 720.0
    dq = {"inferred_boundaries": 0, "clock_backwards": 0, "ftg_marker_checked": 0,
          "ftg_marker_mismatch": 0}

    def ftg(team: int, clock: float) -> int:
        f, f2 = fouls[(period, team)]
        return fouls_to_give(f, f2, period, clock)

    def tol(team: int, clock: float) -> int:
        return timeouts_left(to_game[team], to_period[(period, team)],
                             to_last3[(period, team)], period, clock)

    def open_poss(team: int, clock: float, inferred: bool = False) -> None:
        d = other[team]
        state["offense"] = team
        state["cur"] = {
            "game_id": game_id, "poss_num": len(possessions), "period": period,
            "offense_team_id": team, "defense_team_id": d, "offense_is_home": team == home_id,
            "start_clock": clock, "end_clock": None,
            "start_score_off": score[team], "start_score_def": score[d],
            "margin_start": score[team] - score[d],
            "points_off": 0, "points_def": 0, "end_reason": None, "inferred_start": inferred,
            "fga": 0, "fg3a": 0, "fgm": 0, "fg3m": 0, "fta": 0, "ftm": 0, "oreb": 0, "tov": 0,
            "first_fga_value": None, "first_fga_clock": None,
            # first shot attempt incl. fouled misses (which appear only as 2/3-FT trips)
            "first_attempt_value": None, "first_attempt_clock": None,
            "last_fga_value": None, "last_fga_clock": None, "last_fga_made": None,
            "ftg_off_start": ftg(team, clock), "ftg_def_start": ftg(d, clock),
            "to_off_start": tol(team, clock), "to_def_start": tol(d, clock),
            "def_fouls": 0, "first_def_foul_subtype": None, "first_def_foul_clock": None,
            "first_def_foul_before_fga": None, "first_def_foul_ftg": None,
            "off_timeouts": 0, "def_timeouts": 0,
        }

    def close_poss(clock: float, reason: str, next_team: int | None) -> None:
        cur = state["cur"]
        if cur is not None:
            cur["end_clock"] = clock
            cur["end_reason"] = reason
            possessions.append(cur)
        state["cur"] = None
        state["offense"] = None
        if next_team is not None:
            open_poss(next_team, clock)

    def made_fg_follows(i: int) -> bool:
        """Older feeds sometimes log an and-one FT *before* its basket. True if the
        next shot/turnover/rebound is a made FG by the same team within a second."""
        r = recs[i]
        for j in range(i + 1, n):
            s = recs[j]
            if s["etype"] in ("fg", "ft", "turnover", "rebound", "period_end"):
                return (s["etype"] == "fg" and s["shot_made"] and s["team_id"] == r["team_id"]
                        and s["period"] == r["period"] and abs(s["clock"] - r["clock"]) <= 1.0)
        return False

    def is_and_one(i: int) -> bool:
        r = recs[i]
        for j in range(i + 1, n):
            s = recs[j]
            if s["period"] != r["period"] or s["clock"] != r["clock"]:
                return False
            if (s["etype"] == "ft" and s["team_id"] == r["team_id"]
                    and s["ft_of"] == 1 and s["ft_kind"] == "normal"):
                return True
        return False

    for i, r in enumerate(recs):
        et, team, clock = r["etype"], r["team_id"], r["clock"]
        # pandas turns a missing team id into NaN (or a float id) once any event lacks one
        team = None if team is None or team != team else int(team)

        # --- 1. period boundaries -------------------------------------------
        if et == "period_start" or r["period"] != period:
            if state["cur"] is not None:  # feed is missing a period_end
                close_poss(prev_clock, "period_end", None)
            period = r["period"]
            prev_clock = clock if et == "period_start" else (720.0 if period <= 4 else 300.0)
            last_shot = trip_foul = None
        if clock > prev_clock + 1e-9 and et not in ("period_start",):
            dq["clock_backwards"] += 1

        # --- 2. who has the ball, according to this event? ---------------------
        indicated = None
        if team is not None:
            if et in ("fg", "turnover") or (et == "ft" and r["ft_kind"] != "technical"):
                indicated = team
            elif et == "foul" and r["subtype"] in ("Offensive", "Offensive Charge"):
                indicated = team
            elif et == "foul" and r["team_foul"] and state["offense"] is None:
                indicated = other[team]
        if indicated is not None:
            if state["offense"] is None:
                open_poss(indicated, prev_clock)
            elif indicated != state["offense"]:
                dq["inferred_boundaries"] += 1
                close_poss(prev_clock, "inferred", None)
                open_poss(indicated, prev_clock, inferred=True)

        # Update the running score only now: a possession opened above by this very
        # event must start from the score *before* the event's points.
        score[home_id], score[away_id] = r["score_home"], r["score_away"]

        cur, off = state["cur"], state["offense"]
        if cur is not None:
            ann["poss_num"][i] = cur["poss_num"]
            ann["offense_team_id"][i] = off

        # --- 3. accumulate possession stats ----------------------------------
        if cur is not None and team is not None:
            if team == off:
                cur["points_off"] += r["points"]
            else:
                cur["points_def"] += r["points"]
            if et == "fg" and team == off:
                cur["fga"] += 1
                cur["fgm"] += int(r["shot_made"])
                if r["shot_value"] == 3:
                    cur["fg3a"] += 1
                    cur["fg3m"] += int(r["shot_made"])
                if cur["first_fga_value"] is None:
                    cur["first_fga_value"], cur["first_fga_clock"] = r["shot_value"], clock
                if cur["first_attempt_value"] is None:
                    cur["first_attempt_value"], cur["first_attempt_clock"] = r["shot_value"], clock
                cur["last_fga_value"], cur["last_fga_clock"] = r["shot_value"], clock
                cur["last_fga_made"] = r["shot_made"]
            elif et == "ft" and team == off and r["ft_kind"] != "technical":
                cur["fta"] += 1
                cur["ftm"] += int(r["shot_made"])
                if (cur["first_attempt_value"] is None and r["ft_num"] == 1
                        and r["ft_of"] in (2, 3) and r["ft_kind"] == "normal"
                        and trip_foul is not None and trip_foul["subtype"] == "Shooting"):
                    cur["first_attempt_value"], cur["first_attempt_clock"] = r["ft_of"], clock
            elif et == "turnover" and team == off:
                cur["tov"] += 1
            elif et == "foul" and r["team_foul"] and team != off:
                cur["def_fouls"] += 1
                if cur["first_def_foul_subtype"] is None:
                    cur["first_def_foul_subtype"] = r["subtype"]
                    cur["first_def_foul_clock"] = clock
                    cur["first_def_foul_before_fga"] = cur["fga"] == 0
                    cur["first_def_foul_ftg"] = ftg(team, clock)
            elif et == "timeout" and r["subtype"] == "Regular":
                cur["off_timeouts" if team == off else "def_timeouts"] += 1

        # --- 4. state updates + possession-ending logic ----------------------
        if et == "period_end":
            close_poss(clock, "period_end", None)

        elif et == "fg" and team is not None:
            if r["shot_made"]:
                last_shot = None
                if team == state["offense"] and not is_and_one(i):
                    close_poss(clock, "fg_made", other[team])
            else:
                last_shot = {"team": team, "value": r["shot_value"], "live": True}

        elif et == "ft" and team is not None and r["ft_kind"] != "technical":
            ann["ft_foul_subtype"][i] = trip_foul["subtype"] if trip_foul else None
            final = r["ft_num"] == r["ft_of"]
            retain = r["ft_kind"] in ("flagrant", "clear_path") or (
                trip_foul is not None and (
                    trip_foul["subtype"] in RETAIN_FOUL_SUBTYPES
                    # take foul outside the last 2:00 = 1 FT + ball back
                    # (logged as "Transition Take" since the 2022-23 rule change)
                    or (trip_foul["subtype"] in ("Transition Take", "Personal Take") and r["ft_of"] == 1
                        and not (period >= 4 and clock <= 120))))
            last_shot = {"team": team, "value": 1, "live": final and not r["shot_made"] and not retain}
            and_one_first = (r["ft_of"] == 1 and trip_foul is not None
                             and trip_foul["subtype"] == "Shooting" and made_fg_follows(i))
            if final and r["shot_made"] and not retain and not and_one_first:
                close_poss(clock, "ft", other[team])

        elif et == "rebound" and team is not None:
            # clock == 0: a rebound logged after a missed buzzer shot is not a real possession
            if last_shot is None or not last_shot["live"] or clock <= 0:
                ann["rebound_kind"][i] = "dead"
                last_shot = None
            else:
                ann["rebound_shot_value"][i] = last_shot["value"]
                if team == state["offense"]:
                    ann["rebound_kind"][i] = "off"
                    if cur is not None:
                        cur["oreb"] += 1
                else:
                    ann["rebound_kind"][i] = "def"
                    close_poss(clock, "dreb", team)
                last_shot = None

        elif et == "turnover" and team is not None and team == state["offense"]:
            last_shot = None
            close_poss(clock, "turnover", other[team])

        elif et == "foul" and team is not None and r["team_foul"]:
            f = fouls[(period, team)]
            before = fouls_to_give(f[0], f[1], period, clock)
            ann["ftg_before"][i] = before
            if r["foul_marker"] is not None:
                dq["ftg_marker_checked"] += 1
                # "PN" in the description <=> the fouling team was already in the penalty
                if (r["foul_marker"] == "PN") != (before == 0):
                    dq["ftg_marker_mismatch"] += 1
            f[0] += 1
            if clock <= 120:
                f[1] += 1
            trip_foul = {"team": team, "subtype": r["subtype"]}
            # A defensive-type foul by the team with the ball (e.g. loose ball on a
            # rebound) hands the ball over. Offensive fouls are skipped here: their
            # turnover event, logged right after, ends the possession.
            if team == state["offense"] and r["subtype"] not in ("Offensive", "Offensive Charge"):
                close_poss(clock, "off_team_foul", other[team])

        elif et == "timeout" and team is not None and r["subtype"] == "Regular":
            to_game[team] += 1
            to_period[(period, team)] += 1
            if period == 4 and clock <= 180:
                to_last3[(period, team)] += 1

        prev_clock = clock

    if state["cur"] is not None:
        close_poss(prev_clock, "game_end", None)

    poss = pd.DataFrame(possessions)
    if not poss.empty:
        poss["duration"] = poss["start_clock"] - poss["end_clock"]
    return pd.DataFrame(ann), poss, dq
