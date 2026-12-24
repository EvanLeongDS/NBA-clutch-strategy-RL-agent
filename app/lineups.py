"""Lineups page (Phase 2): pick two teams and the five players on each side; the recommendation follows.

Win probabilities come from the trained network (engine.py), so every change is instant.
"""

from __future__ import annotations

import altair as alt
import blocks
import engine
import look
import pandas as pd
import streamlit as st

TEXT = "#191919"
COUNTS = {0: "0", 1: "1", 2: "2 or more"}
BALL = ["We have the ball", "They have the ball"]
# the game state, in session state so "Switch sides" can turn it around; the widgets take these, not defaults
STATE = {"lu_t": 10, "lu_margin": 3, "lu_ball": BALL[1], "lu_ato": False, "lu_court": "Home", "lu_to_us": 1,
         "lu_to_them": 1, "lu_ftg_us": False, "lu_ftg_them": False}
PAIRS = [("Our_team", "Their_team"), ("lu_to_us", "lu_to_them"), ("lu_ftg_us", "lu_ftg_them")]


def freshness(info: dict) -> str:
    if not info["rosters"]:
        return f"Ratings and rosters are from the end of the {info['season']} season."
    who = "Rosters and injuries" if info["injuries"] else "Rosters (without injuries)"
    return (f"Ratings include games through {blocks.day(info['through'])}. {who} as of "
            f"{blocks.day(info['rosters'])}.")


def swap() -> None:
    """The same moment from the other bench: the teams and their fives, the score, the ball, the court,
    the timeouts and the fouls to give all change sides."""
    ss = st.session_state
    us, them = ss.Our_team, ss.Their_team
    ss[f"Our_five_{them}"], ss[f"Their_five_{us}"] = ss[f"Their_five_{them}"], ss[f"Our_five_{us}"]
    for a, b in PAIRS:
        ss[a], ss[b] = ss[b], ss[a]
    ss.lu_margin = -ss.lu_margin
    ss.lu_ball = BALL[ss.lu_ball == BALL[0]]
    ss.lu_court = {"Home": "Away", "Away": "Home"}.get(ss.lu_court, ss.lu_court)
    ss.lu_ato = False                                  # their timeout, if it was one, is not ours


players, teams, info = blocks.ratings()
net = blocks.network()
for k, v in STATE.items():
    st.session_state.setdefault(k, v)

with st.sidebar:
    st.header("Game state")
    t = st.slider("Seconds left", 1, 120, key="lu_t")
    margin = st.slider("Our margin", -engine.MAX_MARGIN, engine.MAX_MARGIN, key="lu_margin",
                       help="Our score minus theirs.")
    has_ball = st.radio("Possession", BALL, key="lu_ball") == BALL[0]
    after_timeout = st.checkbox("We just called a timeout", key="lu_ato") if has_ball else False
    court = st.radio("Court", ["Home", "Away", "Neutral"], horizontal=True, key="lu_court")
    c1, c2 = st.columns(2)
    to_us = c1.selectbox("Our timeouts", list(COUNTS), format_func=COUNTS.get, key="lu_to_us")
    to_them = c2.selectbox("Their timeouts", list(COUNTS), format_func=COUNTS.get, key="lu_to_them")
    ftg_us = int(st.checkbox("We have a foul to give", key="lu_ftg_us"))
    ftg_them = int(st.checkbox("They have a foul to give", key="lu_ftg_them"))

s = engine.Situation(t, margin, has_ball, after_timeout, ftg_us, ftg_them, to_us, to_them)

st.title("End-of-game decisions by lineup")
score = "tied" if margin == 0 else (f"up {margin}" if margin > 0 else f"down {-margin}")
st.caption(f"{t} s left, {score}, {'our' if has_ball else 'their'} ball. {freshness(info)}")
bug = st.empty()                                   # the scorebug, once both teams are picked
flip = st.empty()                                  # and under it, "Switch sides"


def pick_five(column, who: str, default: str, other: int | None = None) -> tuple[int, pd.DataFrame]:
    """A team and five of its players, in a card in the team's color (look.paint, below). other: our team,
    when picking theirs, whose color then switches if the two are alike."""
    column = column.container(key=f"card_{who.lower()}")
    names = teams.name.sort_values()
    st.session_state.setdefault(f"{who}_team", names.index[(names == default).argmax()])
    team = column.selectbox(f"{who} team", names.index, format_func=names.get, key=f"{who}_team")
    # only this team's players, most minutes first; the key ties the choice to the team, so another team
    # starts from its own five
    roster = players[players.team_id == team].assign(mpg=lambda d: d.minutes / d.gp.clip(lower=1))
    roster = roster.sort_values("mpg", ascending=False)
    # start from the healthy regulars; the others only fill up a short list
    regular = (roster.gp >= min(20, 0.3 * roster.gp.max())) & (roster.status != "Out")
    start = [*roster.index[regular], *roster.index[~regular]][:5]
    labels = roster.name + roster.status.map(lambda s: f" ({s.lower()})" if s else "")
    st.session_state.setdefault(f"{who}_five_{team}", start)
    ids = column.multiselect(f"{who} five", list(roster.index), max_selections=5,
                             format_func=labels.get, key=f"{who}_five_{team}",
                             select_all=False, wrap=True)              # wrap: all five names stay readable
    five = players.loc[ids]
    if len(five) == 5:
        star, worst = engine.star_of(five), engine.worst_free_throws(five)
        role = ["star" if i == star else "" for i in range(5)]
        role[worst] = (role[worst] + ", " if role[worst] else "") + "weakest FT"
        column.html(look.lineup([
            {"name": r["name"], "photo": look.nba_photo(i), "role": role[k], "status": r.status or "",
             "ft": r.p_ft, "three": r.p_above3, "rim": r.p_rim} for k, (i, r) in enumerate(five.iterrows())],
            look.pair(look.team(team), look.team(other))[0] if other else look.team(team).ink))
    return team, five


left, right = st.columns(2, gap="large")
our_team, ours = pick_five(left, "Our", "Golden State Warriors")
their_team, theirs = pick_five(right, "Their", "Minnesota Timberwolves", our_team)
# our team keeps its own color; theirs switches if the two are alike
their_color, our_color = look.pair(look.team(their_team), look.team(our_team))
st.html(look.paint({"card_our": our_color, "card_their": their_color, "hero": our_color}))
lead = (f"{look.team(our_team).abbr if margin > 0 else look.team(their_team).abbr} by {abs(margin)}"
        if margin else "Tied")
where = {"Home": ("Home", "Away"), "Away": ("Away", "Home"), "Neutral": ("Neutral court", "")}[court]
bug.html(look.scorebug(
    look.Side(look.team(our_team), teams.name[our_team], None, has_ball, to_us, ftg_us, where[0]),
    look.Side(look.team(their_team), teams.name[their_team], None, not has_ball, to_them, ftg_them, where[1]),
    "4th quarter", f"{t // 60}:{t % 60:02d}", lead, label=f"{t} s left, {score}",
    colors=(our_color, their_color)))
flip.button(f"Switch sides: coach the {look.team(their_team).nick}", icon=":material/swap_horiz:",
            key="swap", on_click=swap)
if len(ours) < 5 or len(theirs) < 5:
    st.info("Pick five players on each side.")
    st.stop()

home = {"Home": 0.5, "Away": -0.5, "Neutral": 0.0}[court]
us = engine.side(ours, teams.loc[our_team], home, info["models"])
them = engine.side(theirs, teams.loc[their_team], -home, info["models"])
star = ours.name.iloc[engine.star_of(ours)]
worst = theirs.name.iloc[engine.worst_free_throws(theirs)]
table = engine.action_table(net.values(s, us, them), star, worst, margin < 0)
best = table.iloc[0]
typical = engine.action_table(net.values(s, net.average, net.average), "the star", "the weakest shooter",
                              margin < 0)

with st.container(key="hero"):                  # in our team's color
    st.subheader(f"Best Action: {best.label}", anchor=False)
    st.metric("Win probability, playing optimally", f"{best.win:.1%}", width="content")
    same = typical.action.iloc[0] == best.action
    st.caption("With league-average players on both sides, the best action here is "
               f"**{typical.label.iloc[0].lower()}** ({typical.win.iloc[0]:.1%})"
               + (", the same choice." if same else "."))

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
shades = [our_color, look.mix(our_color, look.WHITE, 0.62)]          # the best in our color, the rest lighter
x_lo, x_hi = max(0.0, v.win_pct.min() - 2), min(100.0, v.win_pct.max() + 2)
y = alt.Y("label:N", sort=None, title=None, axis=alt.Axis(labelLimit=320))
tip = [alt.Tooltip("label:N", title="Action"), alt.Tooltip("win_pct:Q", title="Win %", format=".1f"),
       alt.Tooltip("behind:Q", title="Behind best (pp)", format=".1f")]
# bars start at the left edge of the zoomed axis (x2): see league.py
bars = alt.Chart(v).mark_bar(cornerRadiusEnd=4, height=16).encode(
    x=alt.X("win_pct:Q", title="win probability (%)", scale=alt.Scale(domain=[x_lo, x_hi], nice=False),
            axis=alt.Axis(grid=True, gridColor="#e6e6e6", domain=False, tickCount=6)),
    x2=alt.X2Datum(x_lo), y=y, tooltip=tip,
    color=alt.Color("kind:N", scale=alt.Scale(domain=["best", "other"], range=shades), legend=None))
text = alt.Chart(v).mark_text(align="left", dx=6, color=TEXT, fontSize=12).encode(
    x="win_pct:Q", y=y, text=alt.Text("win_pct:Q", format=".1f"))
st.altair_chart((bars + text).properties(height=30 * len(v) + 50).configure_view(strokeWidth=0),
                width="stretch")

st.divider()
st.caption(
    "A deep Q-network trained in a simulator fit on 2016-17 to " + info["season"] + " play-by-play. Player "
    "percentages are career-to-date, recent seasons counting more, and are pulled toward players of similar "
    "volume. The star is the player with the most recent usage. Gains are measured inside the simulator. "
    "Defensive matchups, play calls and fatigue are not modeled.")
