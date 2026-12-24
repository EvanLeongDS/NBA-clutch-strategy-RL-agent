import atexit
import os
import shutil
import tempfile

import pytest

# The dashboard keeps its ratings current from ESPN in a cache folder (app/refresh.py). Tests read the data in
# app/data only, whatever a running dashboard has fetched, and never start the refresh.
os.environ["CLUTCH_CACHE"] = tempfile.mkdtemp(prefix="clutch-test-cache-")
os.environ["CLUTCH_REFRESH"] = "0"
atexit.register(shutil.rmtree, os.environ["CLUTCH_CACHE"], ignore_errors=True)

HOME, AWAY = 1610612744, 1610612738  # GSW, BOS
HP, AP = 201939, 1628369             # one player per team


class GameBuilder:
    """Build a synthetic PlayByPlayV3 action list, one event at a time."""

    def __init__(self):
        self.actions = []

    def _add(self, period, clock, team, atype, sub="", desc="", shot_value=0, team_event=False):
        person = team if team_event else (HP if team == HOME else AP if team == AWAY else 0)
        m, s = divmod(clock, 60)
        self.actions.append({
            "actionNumber": len(self.actions) + 1,
            "clock": f"PT{int(m):02d}M{s:05.2f}S",
            "period": period,
            "teamId": 0 if team_event or team is None else team,
            "personId": person or 0,
            "playerNameI": "",
            "description": desc,
            "actionType": atype,
            "subType": sub,
            "shotValue": shot_value,
            "shotDistance": 0, "xLegacy": 0, "yLegacy": 0,
            "scoreHome": "", "scoreAway": "",
        })
        return self

    def start(self, period=4, clock=720):
        return self._add(period, clock, None, "period", "start", "Start of period")

    def end(self, period=4):
        return self._add(period, 0, None, "period", "end", "End of period")

    def make(self, team, clock, value=2, period=4):
        return self._add(period, clock, team, "Made Shot", "Jump Shot",
                         f"X {'3PT ' if value == 3 else ''}Jump Shot", value)

    def miss(self, team, clock, value=2, period=4):
        return self._add(period, clock, team, "Missed Shot", "Jump Shot",
                         f"MISS X {'3PT ' if value == 3 else ''}Jump Shot", value)

    def ft(self, team, clock, n, of, made=True, kind="", period=4):
        sub = f"Free Throw {kind + ' ' if kind else ''}{n} of {of}"
        return self._add(period, clock, team, "Free Throw", sub,
                         f"X {sub} (1 PTS)" if made else f"MISS X {sub}")

    def reb(self, team, clock, team_event=False, period=4):
        return self._add(period, clock, team, "Rebound", "Unknown", "X REBOUND",
                         team_event=team_event)

    def tov(self, team, clock, period=4):
        return self._add(period, clock, team, "Turnover", "Bad Pass", "X Bad Pass Turnover")

    def foul(self, team, clock, sub="Personal", marker="T1", period=4):
        code = {"Personal": "P.FOUL", "Shooting": "S.FOUL", "Loose Ball": "L.B.FOUL"}.get(sub, sub)
        return self._add(period, clock, team, "Foul", sub, f"X {code} (P1.{marker}) (Ref)")

    def timeout(self, team, clock, period=4):
        return self._add(period, clock, team, "Timeout", "Regular", "Timeout: Regular",
                         team_event=True)


@pytest.fixture
def game():
    return GameBuilder()
