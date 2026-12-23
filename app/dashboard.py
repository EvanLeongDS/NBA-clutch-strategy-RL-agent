"""End-of-game decision dashboard.

    streamlit run app/dashboard.py

Pick a game state; see the action with the highest win probability, every action's win
probability with its 95% bootstrap band, and what real coaches did in similar states.
"""

from __future__ import annotations

import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core  # noqa: E402

BLUE, GRAY, TEXT, TEXT_2 = "#257de0", "#c4c4c4", "#191919", "#666666"

st.set_page_config(page_title="NBA clutch decisions", layout="wide")


@st.cache_data
def _tables(key: str) -> dict:
    return core.load_tables(key)


@st.cache_data
def _meta() -> dict:
    return core.load_meta()


@st.cache_data
def _decisions() -> pd.DataFrame:
    return core.load_decisions()


meta = _meta()

with st.sidebar:
    st.header("Game state")
    team = st.radio("Team", ["league", "gsw"], format_func=lambda k: meta["teams"][k],
                    help="Warriors: their shooting, free throws and rebounding (2023-24 to 2025-26, "
                         "shrunk toward the league) when they have the ball. Everything else is league-wide.")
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
fouls = (" · we have a foul to give" if ftg_us else "") + (" · they have a foul to give" if ftg_them else "")
st.caption(f"{meta['teams'][team]} · {s.describe()}{fouls}")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Best action", rec["label"])
c2.metric("Win probability, playing optimally", f"{v_opt:.1%}")
c3.metric("Win probability, playing like real coaches", f"{v_coach:.1%}",
          delta=f"{100 * (v_coach - v_opt):+.1f} pp", delta_color="normal")
if pd.notna(rec["confidence"]):
    c4.metric("Bootstrap refits that agree", f"{rec['confidence']:.0%}")
if rec["near_tie"]:
    st.info(f"Near tie: the best two options are within {100 * rec['gap']:.2f} percentage points. "
            "The choice matters little here.")

left, right = st.columns([3, 2], gap="large")

with left:
    st.subheader("Win probability by action")
    st.caption("Take the action now, then play optimally. Bars show the point estimate; whiskers show "
               "the 95% bootstrap band across refits of the simulator.")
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
               alt.Tooltip("behind_pp:Q", title="Behind best (pp)", format=".2f"),
               alt.Tooltip("p_best_pct:Q", title="Refits where best (%)", format=".0f")]
    # Start the bars at the left edge of the zoomed x-axis (x2), not at 0: bars that run past the plot
    # break the fit-to-width layout, which then cuts off the action names and the axis title.
    bars = alt.Chart(v).mark_bar(cornerRadiusEnd=4, height=22).encode(
        x=alt.X("win_pct:Q", title="win probability (%)", scale=alt.Scale(domain=[x_lo, x_hi], nice=False),
                axis=alt.Axis(grid=True, gridColor="#e6e6e6", domain=False)),
        x2=alt.X2Datum(x_lo),
        y=enc_y,
        color=alt.Color("kind:N", scale=alt.Scale(domain=["best", "other"], range=[BLUE, GRAY]),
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
            "behind_pp": "behind best (pp)", "p_best_pct": "refits where best (%)"}).round(2),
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
    if team == "gsw":
        g_shares, g_n = core.similar_decisions(dec, s, team_id=meta["gsw_team_id"],
                                               seasons=meta["gsw_seasons"])
        if g_n:
            g_seasons = f"{meta['gsw_seasons'][0]} to {meta['gsw_seasons'][-1]}"
            rows.append(_rows(g_shares, f"Warriors (n = {g_n:,}), {g_seasons}"))
    st.caption(f"Possessions with the same margin and possession, starting within ±{w} s of this moment "
               "(last 2:00 of the 4th quarter or overtime). The labels come from play-by-play.")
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
            color=alt.Color("group:N", scale=alt.Scale(range=[BLUE, "#f47230"]),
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
st.caption(
    "Win probabilities come from an exact dynamic program over the simulator, fit on "
    f"{meta['fit_seasons'][0]} to {meta['fit_seasons'][-1]} NBA play-by-play and calibrated on a holdout "
    f"season. Bands: {meta['bootstrap_reps']} bootstrap refits over games. The opponent is assumed to play "
    "like real coaches. Gains are measured inside the model: treat them as upper bounds. Who shoots, the "
    "matchup and the play call are not modeled.")
