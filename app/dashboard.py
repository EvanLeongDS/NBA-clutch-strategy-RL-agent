"""End-of-game decision dashboard.

    streamlit run app/dashboard.py

Five pages: what to do in the games being played right now (the Phase 2 network), the same for any real
lineups, what to do for the league or any team (the Phase 1 exact tables, with bootstrap bands), how every
team really plays and decides in the last two minutes, and a ranking of the coaches.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

st.set_page_config(page_title="NBA clutch decisions", layout="wide")
# Side-by-side columns stack once they would be narrower than this; Streamlit alone waits for a phone-sized
# window, and names and chart labels get cut off long before that.
st.html("<style>[data-testid=stMain] [data-testid=stHorizontalBlock] {flex-wrap: wrap;} "
        "[data-testid=stMain] [data-testid=stColumn] {min-width: min(350px, 100%);}</style>")
st.navigation([
    st.Page("live_feed.py", title="Live games", icon=":material/sensors:", default=True),
    st.Page("lineups.py", title="By lineup", icon=":material/groups:"),
    st.Page("league.py", title="By team", icon=":material/bar_chart:"),
    st.Page("team_report.py", title="Team report", icon=":material/assignment:"),
    st.Page("coach_rankings.py", title="Coach rankings", icon=":material/leaderboard:"),
]).run()
