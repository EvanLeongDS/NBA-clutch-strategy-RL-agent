"""By team page (Phase 1): any game state, for the league average or any team.

Pick a team and a game state; see the action with the highest win probability, every action's win
probability with its 95% bootstrap band, and what real coaches (and that team) did in similar states.
"""

from __future__ import annotations

import altair as alt
import core
import look
import pandas as pd
import streamlit as st

RATES = (("fg2", "2-point shooting"), ("fg3", "3-point shooting"), ("ft", "Free throws"),
         ("oreb", "Offensive rebounds"))
BLUE, GRAY, TEXT, TEXT_2 = "#257de0", "#9aa3ae", "#191919", "#666666"


@st.cache_data
def _tables(key: str) -> dict:
    return core.load_tables(key)


@st.cache_data
def _meta() -> dict:
    return core.load_meta()


@st.cache_data
def _decisions() -> pd.DataFrame:
    return core.load_decisions()


@st.cache_data
def _teams() -> dict:
    return core.load_teams()


meta, teams = _meta(), _teams()
seasons_team = f"{teams['seasons'][0]} to {teams['seasons'][-1]}"
teams = teams["teams"]
groups = core.team_groups(teams)

with st.sidebar:
    st.header("Team")
    group = st.selectbox("Conference or division", list(groups), key="group")
    # one key per group, so another group starts from the league average instead of a team it does not have
    team = st.selectbox("Team", ["league", *groups[group]], key=f"team_{group}",
                        format_func=lambda k: teams[k]["name"] if k in teams else "League average",
                        help=f"A team's own shooting, free throws and offensive rebounding ({seasons_team}, "
                             "pulled toward the league average) when it has the ball. Everything else is "
                             "league-wide.")
    st.header("Game state")
    t = st.slider("Seconds left", 1, 120, 30)
    margin = st.slider("Our margin", -10, 10, -2, help="Our score minus theirs.")
    has_ball = st.radio("Possession", ["We have the ball", "They have the ball"]) == "We have the ball"
    ftg_us = int(st.checkbox("We have a foul to give"))
    ftg_them = int(st.checkbox("They have a foul to give"))

s = core.State(t=t, margin=margin, has_ball=has_ball, ftg_us=ftg_us, ftg_them=ftg_them)
tab = _tables(team)
values = core.action_values(tab, s)
rec = core.recommendation(values)
v_opt, v_coach = core.win_now(tab, s)

st.title("End-of-game decisions")
us = teams.get(team)
me = look.team(us["id"]) if us else None
color = me.ink if me else BLUE                    # the team's own color on this page, blue for the league
where = f"{us['conference']}ern Conference · {us['division']} Division" if us else "All 30 teams"
fouls = [who for who, f in (("We", ftg_us), ("They", ftg_them)) if f]
fouls = ("Both teams have a foul to give" if len(fouls) == 2
         else f"{fouls[0]} have a foul to give" if fouls else "")
score = "Tied" if margin == 0 else f"{'Up' if margin > 0 else 'Down'} {abs(margin)}"
st.html(look.banner(me, us["name"] if us else "League average", where,             # the moment on the right
                    look.moment("4th quarter", f"{t // 60}:{t % 60:02d}", score, has_ball, fouls)))
st.html(look.paint({"hero": color}))
if us:                                            # its own rates, against the other 29 teams
    others = [o for o in teams.values() if o is not us]
    st.html(look.rates([{"label": name, "value": 100 * us["rates"][k][0], "avg": 100 * us["rates"][k][1],
                         "others": {o["short"]: 100 * o["rates"][k][0] for o in others}, "suffix": "%"}
                        for k, name in RATES], color))

with st.container(horizontal=True, gap="large", key="hero"):   # wraps on narrow screens; columns cut labels
    st.metric("Best action", rec["label"], width="content")
    st.metric("Win probability, playing optimally", f"{v_opt:.1%}", width="content")
    st.metric("Win probability, playing like real coaches", f"{v_coach:.1%}", width="content",
              delta=f"{100 * (v_coach - v_opt):+.1f}%", delta_color="normal")
if rec["near_tie"]:
    st.info(f"Near tie: the best two options are within {100 * rec['gap']:.2f}% of each other. "
            "The choice matters little here.")

left, right = st.columns(2, gap="medium")

with left:
    st.subheader("Win probability by action")
    v = values.assign(win_pct=100 * values.win, lo_pct=100 * values.lo, hi_pct=100 * values.hi,
                      p_best_pct=100 * values.p_best, behind_pp=100 * values.behind_best,
                      kind=values.best.map({True: "best", False: "other"}))
    x_lo = max(0.0, float(v[["win_pct", "lo_pct"]].min().min()) - 5)
    x_hi = min(100.0, float(v[["win_pct", "hi_pct"]].max().max()) + 5)
    enc_y = alt.Y("label:N", sort=None, title=None, axis=alt.Axis(labelLimit=220))
    tooltip = [alt.Tooltip("label:N", title="Action"),
               alt.Tooltip("win_pct:Q", title="Win %", format=".1f"),
               alt.Tooltip("lo_pct:Q", title="95% band from", format=".1f"),
               alt.Tooltip("hi_pct:Q", title="95% band to", format=".1f"),
               alt.Tooltip("behind_pp:Q", title="Behind best (%)", format=".2f"),
               alt.Tooltip("p_best_pct:Q", title="Refits where best (%)", format=".0f")]
    # Start the bars at the left edge of the zoomed x-axis (x2), not at 0: bars that run past the plot
    # break the fit-to-width layout, which then cuts off the action names and the axis title.
    bars = alt.Chart(v).mark_bar(cornerRadiusEnd=4, height=22).encode(
        x=alt.X("win_pct:Q", title="win probability (%)", scale=alt.Scale(domain=[x_lo, x_hi], nice=False),
                axis=alt.Axis(grid=True, gridColor="#e6e6e6", domain=False)),
        x2=alt.X2Datum(x_lo),
        y=enc_y,
        color=alt.Color("kind:N", scale=alt.Scale(domain=["best", "other"],
                                                  range=[color, look.mix(color, look.WHITE, 0.62)]),
                        legend=None),
        tooltip=tooltip)
    whiskers = alt.Chart(v.dropna(subset=["lo_pct"])).mark_rule(color=TEXT, strokeWidth=1.5).encode(
        x="lo_pct:Q", x2="hi_pct:Q", y=enc_y, tooltip=tooltip)
    v["max_x"] = v[["win_pct", "hi_pct"]].max(axis=1)
    labels = alt.Chart(v).mark_text(align="left", dx=6, color=TEXT, fontSize=12).encode(
        x=alt.X("max_x:Q"), y=enc_y, text=alt.Text("win_pct:Q", format=".1f"))
    st.altair_chart((bars + whiskers + labels).properties(height=56 * len(v) + 30)
                    .configure_view(strokeWidth=0), width="stretch")
    with st.expander("Table"):
        st.dataframe(v[["label", "win_pct", "lo_pct", "hi_pct", "behind_pp", "p_best_pct"]].rename(columns={
            "label": "action", "win_pct": "win %", "lo_pct": "95% from", "hi_pct": "95% to",
            "behind_pp": "behind best (%)", "p_best_pct": "refits where best (%)"}).round(2),
            hide_index=True, width="stretch")

with right:
    st.subheader("What real coaches did")
    dec = _decisions()
    w = core.window_for(t)
    shares, n = core.similar_decisions(dec, s)

    def _rows(sh: pd.Series, group: str) -> pd.DataFrame:
        names = [core.LABELS[a] for a in sh.index]
        return pd.DataFrame({"choice": names, "share": sh.values, "group": group})

    seasons = f"{meta['fit_seasons'][0]} to {meta['fit_seasons'][-1]}"
    rows = [_rows(shares, f"All teams (n = {n:,}), {seasons}")]
    if us:
        g_shares, g_n = core.similar_decisions(dec, s, team_id=us["id"], seasons=_teams()["seasons"])
        if g_n:
            rows.append(_rows(g_shares, f"{us['short']} (n = {g_n:,}), {seasons_team}"))
    if us and g_n < 10:
        st.caption(f"Only {g_n} {us['short']} possession{'s' if g_n != 1 else ''} like this: too few to "
                   "show a habit." if g_n else f"The {us['short']} had no possession like this.")
    if n == 0:
        st.write("No real possessions in this state.")
    else:
        cd = pd.concat(rows)
        cd = cd[cd.groupby("choice").share.transform("max") > 0]
        chart = alt.Chart(cd).mark_bar(cornerRadiusEnd=4, height=14).encode(
            x=alt.X("share:Q", title="share of possessions", axis=alt.Axis(format="%", grid=True,
                                                                          gridColor="#e6e6e6")),
            y=alt.Y("choice:N", sort=None, title=None, axis=alt.Axis(labelLimit=200)),
            yOffset=alt.YOffset("group:N"),
            color=alt.Color("group:N", scale=alt.Scale(range=[GRAY if us else BLUE, color]),
                            legend=alt.Legend(orient="bottom", title=None, direction="vertical", labelLimit=0,
                                              labelExpr="split(datum.label, ', ')")),  # seasons on line 2
            tooltip=[alt.Tooltip("group:N", title="Who"), alt.Tooltip("choice:N", title="Choice"),
                     alt.Tooltip("share:Q", title="Share", format=".0%")])
        # The height includes the axis and the two-line legend entries; too short and action names drop out.
        height = 40 * cd.choice.nunique() + 80 + 40 * len(rows)
        st.altair_chart(chart.properties(height=height).configure_view(strokeWidth=0), width="stretch")
    mix = core.coach_mix(tab, s)
    mix = mix[mix >= 0.01].sort_values(ascending=False)
    st.caption("The simulator's smoothed coach policy here: "
               + ", ".join(f"{core.LABELS[a].lower()} {p:.0%}" for a, p in mix.items()) + ".")

st.divider()
st.caption("**Win probability by action:** take the action now, then play optimally. Bars show the point "
           "estimate; whiskers show the 95% bootstrap band across refits of the simulator.")
st.caption(f"**What real coaches did:** possessions with the same margin and possession, starting within "
           f"±{w} s of this moment (last 2:00 of the 4th quarter or overtime). The labels come from "
           "play-by-play.")
st.caption(
    "Win probabilities come from an exact dynamic program over the simulator, fit on "
    f"{meta['fit_seasons'][0]} to {meta['fit_seasons'][-1]} NBA play-by-play and calibrated on a holdout "
    "season. The opponent is assumed to play like real coaches. Gains are measured inside the model: treat "
    "them as upper bounds. Who shoots, the matchup and the play call are not modeled.")
agree = (f" In {rec['confidence']:.0%} of them, **{rec['label'].lower()}** is still the best action here."
         if pd.notna(rec["confidence"]) else "")
st.caption(
    "**How sure is the best action?** The rates behind the simulator come from a limited number of games, "
    f"so it was refit {meta['bootstrap_reps']} times, each time on the games drawn again at random (some "
    "counted twice, some left out)" + (", with the team's own rates redrawn within their margin of error"
                                       if us else "")
    + f", and solved again.{agree} Near 100% means the call holds up to that noise; 50% or less means "
    "other options come out best about as often, so it is a close call. The whiskers on the chart are the "
    "middle 95% of each action's win probability across the same refits. Refits cover only the noise in the "
    "data, not the simulator's own assumptions.")
