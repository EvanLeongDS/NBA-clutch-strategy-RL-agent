"""Coach rankings page: whose decisions in the last two minutes are best, and how sure that is."""

from __future__ import annotations

import altair as alt
import blocks
import coaching
import pandas as pd
import streamlit as st

decisions, games, info = blocks.load()
abbr = blocks.teams()["key"].str.upper()

with st.sidebar:
    st.header("Coaches")
    first, last = blocks.season_range(info, info["seasons"][0], "coach_seasons")
    least = st.slider("At least this many close games", 10, 150, 40, step=10,
                      help="Coaches with fewer are left out: their numbers are mostly luck.")
    current = st.checkbox("Only current head coaches")

d, g = coaching.between(decisions, first, last), coaching.between(games, first, last)
span = first if first == last else f"{first} to {last}"
table = coaching.ranking(d, g, "coach", info["close_games_per_82"], least)
st.title("Coach rankings")
if table.empty:
    st.info("Fewer than three coaches have that many close games in these seasons. Lower the minimum.")
    st.stop()
spread = table.attrs["spread"]
if current:
    table = table[table.index.isin(info["current"].values())]
    table["rank"] = range(1, len(table) + 1)
jobs = d.drop_duplicates(["coach", "team_id"]).groupby("coach").team_id.agg(
    lambda s: ", ".join(abbr[i] for i in s))
sure = table.p_above.map(coaching.verdict)

st.caption(f"Decisions in the last two minutes of close games, {span}: {len(table)} coaches with at least "
           f"{least} close games. The score is wins per 82 games from better or worse choices than that "
           "season's average coach would make in the same situations.")
if spread == 0:
    st.info("There are too few games in these seasons to tell any coach's decisions from luck, so everyone "
            "scores 0. Pick a longer range.")
else:
    n = int((sure != "too close to call").sum())
    apart = table.score.max() - table.score.min()
    st.info(f"Coaches differ less than you might think: {apart:.1f} wins per season separate the first from "
            f"the last, and only {n} of {len(table)} are likely better or worse than average. Treat "
            "neighbors in the ranking as equal.")

st.dataframe(pd.DataFrame({
    "rank": table["rank"], "coach": table.index, "teams": table.index.map(jobs), "score": table.score,
    "how sure": sure, "right": 100 * table.right, "offense": table.offense,
    "defense": table.defense, "games": table.games,
    "record": [f"{int(a)}–{int(b)}" for a, b in zip(table.won, table.lost, strict=True)],
    "vs. expected": table.above}), hide_index=True, width="stretch",
    height=35 * min(len(table) + 1, 21) + 3,
    column_config={
        "score": st.column_config.NumberColumn(format="%+.2f", help="Wins per 82 games against the average "
                                               "coach, pulled toward 0 when there are few games."),
        "right": st.column_config.NumberColumn(
            format="%.0f%%", help="Within a quarter point of win probability of the best action."),
        "offense": st.column_config.NumberColumn(
            format="%+.2f", help="Shot choices and holding the ball, in wins per 82 games, not pulled "
                                 "toward 0."),
        "defense": st.column_config.NumberColumn(
            format="%+.2f", help="Fouling on purpose or not, in wins per 82 games, not pulled toward 0."),
        "games": st.column_config.NumberColumn(help="Games with a decision in the last 2:00 within "
                                                  "6 points."),
        "record": st.column_config.TextColumn(help="Games within 6 points with 2:00 left."),
        "vs. expected": st.column_config.NumberColumn(
            format="%+.1f", help="Wins in close games against the score, clock and possession at 2:00. "
                                 "A result, not a decision: mostly players and luck.")})

st.subheader("How sure is the ranking?", anchor=False)
st.caption("Each coach's score with its 95% range. A range that crosses the line at 0 could belong to an "
           "average coach.")
v = table.assign(coach=table.index, sure=sure)
order = ["likely above average", "too close to call", "likely below average"]
y = alt.Y("coach:N", sort=list(v.coach), title=None, axis=alt.Axis(
    labelLimit=0, labelOverlap=False, ticks=False, domain=False, labelColor=blocks.TEXT))
color = alt.Color("sure:N", scale=alt.Scale(domain=order, range=[blocks.BLUE, blocks.GRAY, blocks.ORANGE]),
                  legend=blocks.LEGEND)
tip = [alt.Tooltip("rank:Q", title="Rank"), alt.Tooltip("coach:N", title="Coach"),
       alt.Tooltip("score:Q", title="Wins per 82 games", format="+.2f"),
       alt.Tooltip("lo:Q", title="95% range from", format="+.2f"),
       alt.Tooltip("hi:Q", title="to", format="+.2f"),
       alt.Tooltip("games:Q", title="Close games")]
x = alt.X("lo:Q", title="wins per 82 games against the average coach",
          axis=alt.Axis(gridColor=blocks.GRID, domain=False, format="+.2f", orient="top", tickCount=5))
bars = alt.Chart(v).mark_rule(strokeWidth=2).encode(y=y, x=x, x2="hi:Q", color=color, tooltip=tip)
dots = alt.Chart(v).mark_point(filled=True, size=90, opacity=1, stroke="white", strokeWidth=1.5).encode(
    y=y, x="score:Q", color=color, tooltip=tip)
zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=blocks.TEXT, strokeWidth=1).encode(x="x:Q")
st.altair_chart((zero + bars + dots).properties(height=22 * len(v) + 130).configure_view(strokeWidth=0),
                width="stretch")

st.subheader("One coach's decisions", anchor=False)
who = st.selectbox("Coach", sorted(table.index, key=lambda c: c.split()[-1]), key="one_coach",
                   index=None, placeholder="Pick a coach")
if who:
    r = table.loc[who]
    with st.container(horizontal=True, gap="large"):
        st.metric("Rank", f"{int(r['rank'])} of {len(table)}", width="content")
        st.metric("Score", blocks.signed(r.score), width="content")
        st.metric("Right choices", f"{r.right:.0%}", width="content")
        st.metric("Wins given up per 82 games", f"{r.lost82:.2f}", width="content")
    st.caption(f"{jobs[who]}, {int(r.games)} close games. {coaching.verdict(r.p_above).capitalize()}.")
    blocks.habits_section(d, d.coach == who, who)
    st.markdown("**Costliest decisions**")
    blocks.costliest_table(d[d.coach == who], "coach_playoffs", coach=False)
blocks.explain(info)
