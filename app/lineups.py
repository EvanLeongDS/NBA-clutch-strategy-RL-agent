"""Lineups page (Phase 2): pick two teams and the five players on each side; the recommendation follows.

Win probabilities come from the trained network (engine.py), so every change is instant.
"""

from __future__ import annotations

from datetime import date

import altair as alt
import engine
import pandas as pd
import streamlit as st

BLUE, GRAY, TEXT = "#257de0", "#c4c4c4", "#191919"
COUNTS = {0: "0", 1: "1", 2: "2 or more"}


def changed(name: str) -> float:
    """When a data file last changed. Part of each cache key, so a page reload after `python -m
    clutch.update` shows the new data without restarting the dashboard."""
    return (engine.DATA / name).stat().st_mtime


@st.cache_resource(max_entries=1)
def _network(version: float) -> engine.Network:
    return engine.Network()


@st.cache_data(max_entries=1)
def _ratings(version: float):
    return engine.load_ratings()


def day(iso: str) -> str:
    d = date.fromisoformat(iso)
    return f"{d:%b} {d.day}, {d.year}"


def freshness(info: dict) -> str:
    if not info["rosters"]:
        return f"Ratings and rosters are from the end of the {info['season']} season."
    who = "Rosters and injuries" if info["injuries"] else "Rosters (without injuries)"
    return f"Ratings include games through {day(info['through'])}. {who} as of {day(info['rosters'])}."


players, teams, info = _ratings(changed("side_models.json"))     # written last, after the ratings
net = _network(changed("dqn.npz"))

with st.sidebar:
    st.header("Game state")
    t = st.slider("Seconds left", 1, 120, 10)
    margin = st.slider("Our margin", -engine.MAX_MARGIN, engine.MAX_MARGIN, 3,
                       help="Our score minus theirs.")
    ball = st.radio("Possession", ["We have the ball", "They have the ball"], index=1)
    has_ball = ball == "We have the ball"
    after_timeout = st.checkbox("We just called a timeout") if has_ball else False
    court = st.radio("Court", ["Home", "Away", "Neutral"], horizontal=True)
    c1, c2 = st.columns(2)
    to_us = c1.selectbox("Our timeouts", list(COUNTS), index=1, format_func=COUNTS.get)
    to_them = c2.selectbox("Their timeouts", list(COUNTS), index=1, format_func=COUNTS.get)
    ftg_us = int(st.checkbox("We have a foul to give"))
    ftg_them = int(st.checkbox("They have a foul to give"))

s = engine.Situation(t, margin, has_ball, after_timeout, ftg_us, ftg_them, to_us, to_them)

st.title("End-of-game decisions by lineup")
score = "tied" if margin == 0 else (f"up {margin}" if margin > 0 else f"down {-margin}")
st.caption(f"{t} s left, {score}, {'our' if has_ball else 'their'} ball. {freshness(info)}")


def pick_five(column, who: str, default: str) -> tuple[int, pd.DataFrame]:
    names = teams.name.sort_values()
    team = column.selectbox(f"{who} team", names.index, format_func=names.get, key=f"{who}_team",
                            index=int((names == default).argmax()))
    # only this team's players, most minutes first; the key ties the choice to the team, so another team
    # starts from its own five
    roster = players[players.team_id == team].assign(mpg=lambda d: d.minutes / d.gp.clip(lower=1))
    roster = roster.sort_values("mpg", ascending=False)
    # start from the healthy regulars; the others only fill up a short list
    regular = (roster.gp >= min(20, 0.3 * roster.gp.max())) & (roster.status != "Out")
    start = [*roster.index[regular], *roster.index[~regular]][:5]
    labels = roster.name + roster.status.map(lambda s: f" ({s.lower()})" if s else "")
    ids = column.multiselect(f"{who} five", list(roster.index), default=start, max_selections=5,
                             format_func=labels.get, key=f"{who}_five_{team}",
                             select_all=False, wrap=True)              # wrap: all five names stay readable
    five = players.loc[ids]
    if len(five) == 5:
        star, worst = engine.star_of(five), engine.worst_free_throws(five)
        role = ["star" if i == star else "" for i in range(5)]
        role[worst] = (role[worst] + ", " if role[worst] else "") + "weakest FT"
        column.dataframe(pd.DataFrame({
            "player": five.name.to_numpy(), "FT %": 100 * five.p_ft.to_numpy(),
            "3P %": 100 * five.p_above3.to_numpy(), "rim %": 100 * five.p_rim.to_numpy(), "role": role}),
            hide_index=True, width="stretch",
            column_config={k: st.column_config.NumberColumn(format="%.0f")
                           for k in ("FT %", "3P %", "rim %")})
    return team, five


left, right = st.columns(2, gap="large")
our_team, ours = pick_five(left, "Our", "Golden State Warriors")
their_team, theirs = pick_five(right, "Their", "Minnesota Timberwolves")
if len(ours) < 5 or len(theirs) < 5:
    st.info("Pick five players on each side.")
    st.stop()

home = {"Home": 0.5, "Away": -0.5, "Neutral": 0.0}[court]
us = engine.side(ours, teams.loc[our_team], home, info["models"])
them = engine.side(theirs, teams.loc[their_team], -home, info["models"])
star = ours.name.iloc[engine.star_of(ours)]
worst = theirs.name.iloc[engine.worst_free_throws(theirs)]
table = engine.action_table(net.values(s, us, them), star, worst)
best = table.iloc[0]
typical = engine.action_table(net.values(s, net.average, net.average), "the star", "the weakest shooter")

st.divider()
a, b = st.columns([3, 2], gap="large")
with a:
    st.caption("Best action")
    st.subheader(best.label, anchor=False)
with b:
    st.metric("Win probability, playing optimally", f"{best.win:.1%}")

odd = [w for w, flag in zip(("Our", "Their"), net.unusual(us, them), strict=True) if flag]
if odd:
    who = f"{odd[0]} lineup is" if len(odd) == 1 else "Both lineups are"
    st.warning(f"{who} unlike 99% of the lineups the network was trained on, so it is extrapolating. "
               "Treat these numbers with extra caution.")
close = table[table.behind_best < engine.NEAR_TIE].label.tolist()
if len(close) > 3:
    st.info(f"The choice matters little here: {len(close)} of {len(table)} options are within half a point "
            "of win probability, too close for the network to separate reliably.")
elif len(close) > 1:
    st.info(f"Close call: {' and '.join(close) if len(close) == 2 else ', '.join(close)} are within half a "
            "point of win probability, too close for the network to separate reliably.")

st.subheader("Win probability by action", anchor=False)
st.caption("Take the action now, then play optimally. The opponent plays like real coaches.")
v = table.assign(win_pct=100 * table.win, behind=100 * table.behind_best,
                 kind=["best"] + ["other"] * (len(table) - 1))
x_lo, x_hi = max(0.0, v.win_pct.min() - 2), min(100.0, v.win_pct.max() + 2)
y = alt.Y("label:N", sort=None, title=None, axis=alt.Axis(labelLimit=320))
tip = [alt.Tooltip("label:N", title="Action"), alt.Tooltip("win_pct:Q", title="Win %", format=".1f"),
       alt.Tooltip("behind:Q", title="Behind best (pp)", format=".1f")]
# bars start at the left edge of the zoomed axis (x2): see league.py
bars = alt.Chart(v).mark_bar(cornerRadiusEnd=4, height=16).encode(
    x=alt.X("win_pct:Q", title="win probability (%)", scale=alt.Scale(domain=[x_lo, x_hi], nice=False),
            axis=alt.Axis(grid=True, gridColor="#e6e6e6", domain=False, tickCount=6)),
    x2=alt.X2Datum(x_lo), y=y, tooltip=tip,
    color=alt.Color("kind:N", scale=alt.Scale(domain=["best", "other"], range=[BLUE, GRAY]), legend=None))
text = alt.Chart(v).mark_text(align="left", dx=6, color=TEXT, fontSize=12).encode(
    x="win_pct:Q", y=y, text=alt.Text("win_pct:Q", format=".1f"))
st.altair_chart((bars + text).properties(height=30 * len(v) + 50).configure_view(strokeWidth=0),
                width="stretch")

st.subheader("What the lineups change", anchor=False)
same = typical.action.iloc[0] == best.action
st.write("With league-average players on both sides, the best action here is "
         f"**{typical.label.iloc[0].lower()}** ({typical.win.iloc[0]:.1%})"
         + (", the same choice." if same else "."))
st.divider()
st.caption(
    "A deep Q-network trained in a simulator fit on 2016-17 to " + info["season"] + " play-by-play. Player "
    "percentages are career-to-date, recent seasons counting more, and are pulled toward players of similar "
    "volume. The star is the player with the most recent usage. Gains are measured inside the simulator. "
    "Defensive matchups, play calls and fatigue are not modeled.")
