"""Team report page: results, habits and decision quality of one team in the last two minutes."""

from __future__ import annotations

import blocks
import coaching
import core
import look
import pandas as pd
import streamlit as st

decisions, games, info = blocks.load()
teams = blocks.teams()
by_key = teams.reset_index().set_index("key").to_dict("index")
groups = core.team_groups(by_key)

with st.sidebar:
    st.header("Team")
    group = st.selectbox("Conference or division", list(groups), key="report_group")
    keys = groups[group]
    team = st.selectbox("Team", keys, key=f"report_team_{group}", format_func=lambda k: by_key[k]["name"],
                        index=keys.index("gsw") if "gsw" in keys else 0)
    first, last = blocks.season_range(info, "2023-24", "report_seasons")

me, tid = by_key[team], by_key[team]["id"]
d, g = coaching.between(decisions, first, last), coaching.between(games, first, last)
table = coaching.ranking(d, g, "team_id", info["close_games_per_82"])
r, everyone = table.loc[tid], len(table)
span = first if first == last else f"{first} to {last}"

with st.container(horizontal=True, vertical_alignment="center", gap="medium"):     # the logo by the name
    st.html(look.logo(look.team(tid), "cl-biglogo"), width="content")
    st.title(f"{me['name']} in the last two minutes")
own = g[g.team_id == tid].sort_values("game_date").coach.value_counts(sort=False)
st.caption(f"{span}. Head coach{'es' if len(own) > 1 else ''}: "
           + ", ".join(f"{c} ({n} close games)" for c, n in own.items()) + ".")

st.subheader("How well they play", anchor=False)
league = 100 * g.pts_for.sum() / g.poss_for.sum()      # points per 100 possessions, scored and allowed
won = 100 * table.won / (table.won + table.lost).clip(lower=1)


def among(col: pd.Series) -> dict:
    """The other teams' values, for the strips."""
    return {teams.short[i]: float(col[i]) for i in table.index if i != tid}


st.html(look.rates([       # each with its rank and a strip of all the teams, better to the right
    {"label": "Record in close games", "value": won[tid], "avg": 50.0, "others": among(won), "fmt": ".0f",
     "suffix": "%", "text": f"{int(r.won)}–{int(r.lost)}", "chip": f"{won[tid]:.0f}% won", "gap": "+.0f",
     "help": "Games within 6 points with 2:00 left in the 4th quarter. The rank and the strip go by the "
             "share won."},
    {"label": "Wins above expected", "value": r.above, "avg": 0.0, "others": among(table.above),
     "text": blocks.signed(r.above, 1), "chip": f"{'above' if r.above > 0 else 'below'} expected",
     "help": "Expected wins come from the score, the clock and who had the ball at 2:00, with two average "
             "teams from there. Close games are full of luck: wins above expected barely carry over from "
             "one season to the next."},
    {"label": "Points per 100 possessions", "value": r.pts_for, "avg": league, "others": among(table.pts_for),
     "fmt": ".0f"},
    {"label": "Points allowed per 100", "value": r.pts_against, "avg": league,
     "others": among(table.pts_against), "fmt": ".0f", "low": True},
], look.team(tid).ink))

st.subheader("What they decide", anchor=False)
blocks.habits_section(d, d.team_id == tid, me["short"])

st.subheader("How accurate their decisions are", anchor=False)
right = (d.regret <= coaching.CLOSE_CALL).mean()
clear_right = (d.regret[d.gap >= coaching.CLEAR] <= coaching.CLOSE_CALL).mean()
with st.container(horizontal=True, gap="large"):
    st.metric("Right choices", f"{r.right:.0%}", width="content",
              help=f"Within a quarter point of win probability of the best action. League: {right:.0%}.")
    st.metric("Right when it was clear", f"{r.clear_right:.0%}", width="content",
              help="Only decisions where the best action leads by at least one point. League: "
                   f"{clear_right:.0%}.")
    st.metric("Wins given up per 82 games", f"{r.lost82:.2f}", width="content",
              help="Against always making the best choice.")
    st.metric("Rank", f"{int(r['rank'])} of {everyone}", width="content")
if table.attrs["spread"] == 0:
    st.info("There are too few games in these seasons to tell any team's decisions from luck. Pick a longer "
            "range for a ranking that means something.")
else:
    st.caption(f"League: {right:.0%} right, {clear_right:.0%} when it was clear. "
               f"Against the average coach in the same situations, their choices are worth "
               f"{blocks.signed(r.score)} wins per 82 games (95% range {blocks.signed(r.lo)} to "
               f"{blocks.signed(r.hi)}): {coaching.verdict(r.p_above)}.")

st.markdown("**Their costliest decisions**")
blocks.costliest_table(d[d.team_id == tid], "report_playoffs")

st.subheader("All 30 teams", anchor=False)
st.caption("Ranked by decision-making. Click a column to sort by something else.")
st.dataframe(pd.DataFrame({
    "rank": table["rank"], "logo": [look.team(i).logo for i in table.index],
    "team": table.index.map(teams.name), "record": [
        f"{int(a)}–{int(b)}" for a, b in zip(table.won, table.lost, strict=True)],
    "vs. expected": table.above, "scored": table.pts_for, "allowed": table.pts_against,
    "right": 100 * table.right, "score": table.score, "how sure": table.p_above.map(coaching.verdict)}),
    hide_index=True, width="stretch", height=35 * 31 + 3, column_config={
        "logo": st.column_config.ImageColumn("", width=40),
        **{c: st.column_config.NumberColumn(format=f, help=h) for c, f, h in (
            ("vs. expected", "%+.1f", "Wins above expected in close games."),
            ("scored", "%.0f", "Points per 100 possessions."),
            ("allowed", "%.0f", "Points allowed per 100 possessions."),
            ("right", "%.0f%%", "Share of decisions within a quarter point of the best action."),
            ("score", "%+.2f", "Wins per 82 games from better or worse choices than the average coach's, "
                               "pulled toward 0 when there are few games."))}})
blocks.explain(info)
