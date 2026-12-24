"""End-of-game decision dashboard.

    streamlit run app/dashboard.py

Six pages: what to do in the games being played right now (the Phase 2 network), the same for any real
lineups, what to do for the league or any team (the Phase 1 exact tables, with bootstrap bands), how every
team really plays and decides in the last two minutes, a ranking of the coaches, and how it all works.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

APP = Path(__file__).resolve().parent
sys.path.insert(0, str(APP))


@st.cache_resource(show_spinner=False)
def _imported() -> dict:
    """Once per server: the app's own files as they were when its modules were imported from them."""
    return {}


def stay_in_step() -> None:
    """Import look.py, blocks.py and the app's other modules again once their files change. Streamlit
    Community Cloud pulls a push into the running server and runs the pages from their new files, but keeps
    the modules they import as they were: a page calling something new in look.py failed until a reboot.
    With nothing recorded yet (a new server, or this code changed) every one is imported again, to be safe."""
    now = {p.name: (s.st_mtime_ns, s.st_size) for p in APP.glob("*.py") for s in [p.stat()]}
    then = _imported()
    if then != now:
        for name, module in list(sys.modules.items()):
            path = getattr(module, "__file__", None)
            if name != "__main__" and path and Path(path).resolve().parent == APP:
                del sys.modules[name]                # the next import reads the new file
        then.clear()
        then.update(now)


stay_in_step()                                   # before the imports below, so they get the new files too
import look  # noqa: E402
import refresh  # noqa: E402

st.set_page_config(page_title="NBA clutch decisions", layout="wide")


@st.cache_resource(show_spinner=False)
def keep_current():
    """Once per server: ratings, rosters and injuries from ESPN now and every few hours (refresh.py)."""
    return refresh.start()


keep_current()
# Side-by-side columns stack once they would be narrower than this; Streamlit alone waits for a phone-sized
# window, and names and chart labels get cut off long before that.
st.html("<style>[data-testid=stMain] [data-testid=stHorizontalBlock] {flex-wrap: wrap;} "
        "[data-testid=stMain] [data-testid=stColumn] {min-width: min(350px, 100%);}</style>")
st.html(look.style())                     # team colors, logos and photos: scorebug, cards, play-by-play
st.navigation([
    st.Page("live_feed.py", title="Live games", icon=":material/sensors:", default=True),
    st.Page("lineups.py", title="By lineup", icon=":material/groups:"),
    st.Page("league.py", title="By team", icon=":material/bar_chart:"),
    st.Page("team_report.py", title="Team report", icon=":material/assignment:"),
    st.Page("coach_rankings.py", title="Coach rankings", icon=":material/leaderboard:"),
    st.Page("how_it_works.py", title="How it works", icon=":material/menu_book:"),
]).run()
