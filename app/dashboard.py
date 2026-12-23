"""End-of-game decision dashboard.

    streamlit run app/dashboard.py

Two pages: real lineups (the Phase 2 network) and league averages (the Phase 1 exact tables, with
bootstrap bands and what real coaches did).
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

st.set_page_config(page_title="NBA clutch decisions", layout="wide")
st.navigation([
    st.Page("lineups.py", title="By lineup", icon=":material/groups:", default=True),
    st.Page("league.py", title="League averages", icon=":material/bar_chart:"),
]).run()
