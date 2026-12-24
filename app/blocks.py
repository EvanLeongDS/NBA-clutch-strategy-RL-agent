"""Parts shared by several dashboard pages."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import altair as alt
import coaching
import core
import engine
import pandas as pd
import refresh
import streamlit as st

BLUE, ORANGE, GRAY, TEXT, TEXT_2 = "#257de0", "#f47230", "#9a9a9a", "#191919", "#666666"
GRID = "#e6e6e6"
LEGEND = alt.Legend(orient="top", title=None, labelLimit=0, direction="vertical")     # fits any width


@st.cache_data(max_entries=1)
def _load(version: float):
    return coaching.load()


def load():
    """Cached until the file changes, so a page reload after `python -m clutch.update` shows the new data."""
    return _load((coaching.DATA / "coaches.json").stat().st_mtime)


@st.cache_data
def teams() -> pd.DataFrame:
    """key, name, short name, conference and division of every team, by team id."""
    t = pd.DataFrame(core.load_teams()["teams"]).T.rename_axis("key").reset_index()
    return t.assign(id=t.id.astype("int64")).set_index("id")


def _changed(name: str) -> float:
    """When a data file last changed. Part of each cache key, so a page reload after `python -m
    clutch.update` shows the new data without restarting the dashboard."""
    return (engine.DATA / name).stat().st_mtime


@st.cache_resource(max_entries=1)
def _network(version: float, code: int) -> engine.Network:
    return engine.Network()


@st.cache_data(max_entries=1)
def _ratings(where: str, version: float):
    return engine.load_ratings(Path(where))


def network() -> engine.Network:
    """The class is part of the key too: after an edit to engine.py, a running dashboard builds the network
    again instead of handing out one of the old class."""
    return _network(_changed("dqn.npz"), id(engine.Network))


def ratings_version() -> str:
    """Which ratings the pages read and when they were written: app/data, or the copy refresh.py keeps
    current from ESPN once it has one."""
    where = refresh.data_dir()
    return f"{where}|{(where / 'side_models.json').stat().st_mtime}"           # written last, after the rest


def ratings():
    """(players, teams, info)."""
    where, version = ratings_version().split("|")
    return _ratings(where, float(version))


def day(iso: str) -> str:
    d = date.fromisoformat(iso)
    return f"{d:%b} {d.day}, {d.year}"


def season_range(info: dict, first: str, key: str) -> tuple[str, str]:
    return st.select_slider("Seasons", info["seasons"], value=(first, info["seasons"][-1]), key=key)


def signed(x: float, digits: int = 2) -> str:
    text = f"{x:+.{digits}f}"
    return text.replace("-", "−") if float(text) else text[1:]          # no "−0.00"


def habits_chart(h: pd.DataFrame, who: str) -> None:
    """One row per situation: how often they make the choice, everybody else, and the model."""
    names = {"ours": who, "others": "Everyone else", "model": "Best choice (model)"}
    h = h.assign(row=h.situation + "|" + h.what + f", {who}: " + h.n.map("{:,}".format) + " times")
    v = h.melt(["row", "situation", "what", "n"], list(names), "group", "share").dropna(subset=["share"])
    v["group"] = v.group.map(names)
    order = list(names.values())
    y = alt.Y("row:N", sort=list(h.row), title=None,
              axis=alt.Axis(labelLimit=0, labelOverlap=False, labelExpr="split(datum.label, '|')",
                            labelLineHeight=15, labelOffset=-7, ticks=False, domain=False, labelPadding=10,
                            labelColor=TEXT))
    x = alt.X("share:Q", title="how often they do it", scale=alt.Scale(domain=[0, 1]),
              axis=alt.Axis(format="%", gridColor=GRID, domain=False, tickCount=5))
    tip = [alt.Tooltip("group:N", title="Who"), alt.Tooltip("situation:N", title="Situation"),
           alt.Tooltip("what:N", title="Choice"), alt.Tooltip("share:Q", title="How often", format=".0%")]
    line = alt.Chart(v).mark_rule(color=GRID, strokeWidth=2).encode(y=y, x="min(share):Q", x2="max(share):Q")
    dots = alt.Chart(v).mark_point(filled=True, opacity=1, stroke="white", strokeWidth=1.5).encode(
        x=x, y=y, tooltip=tip,
        size=alt.Size("group:N", scale=alt.Scale(domain=order, range=[230, 150, 150]), legend=None),
        color=alt.Color("group:N", scale=alt.Scale(domain=order, range=[BLUE, GRAY, TEXT]),
                        legend=LEGEND),
        shape=alt.Shape("group:N", scale=alt.Scale(domain=order, range=["circle", "circle", "diamond"]),
                        legend=LEGEND))
    st.altair_chart((line + dots).properties(height=50 * len(h) + 125).configure_view(strokeWidth=0),
                    width="stretch")


def habits_section(d: pd.DataFrame, mine: pd.Series, who: str) -> None:
    h = coaching.habits(d, mine)
    habits_chart(h, who)
    st.caption("The model's mark is the share of those same situations where the choice was the best one. "
               "With only a handful of situations, a big gap can be chance.")
    with st.expander("Table"):
        st.dataframe(pd.DataFrame({
            "situation": h.situation, "choice": h.what, "times": h.n, who: 100 * h.ours,
            "everyone else": 100 * h.others, "best choice (model)": 100 * h.model,
            "vs average coach": h.edge}), hide_index=True, width="stretch", column_config={
                **{c: st.column_config.NumberColumn(format="%.0f%%")
                   for c in (who, "everyone else", "best choice (model)")},
                "vs average coach": st.column_config.NumberColumn(
                    format="%+.2f", help="Points of win probability saved per decision, against that "
                                         "season's average coach in the same situations.")})


def costliest_table(d: pd.DataFrame, key: str, n: int = 10, coach: bool = True) -> None:
    if st.toggle("Playoffs only", key=key):
        d = d[d.playoffs]
        if d.empty:
            st.info("No playoff decisions in these seasons.")
            return
    x, short = coaching.costliest(d, n), teams().short
    labels = {**core.LABELS, "run_out": "Keep the ball"}     # once ahead with the shot clock off
    text = [core.State(int(r.t), int(r.m), bool(r.ball)).describe()
            + (", foul to give" if r.ftg and not r.ball else "") for r in x.itertuples()]
    out = pd.DataFrame({
        "date": [day(s) for s in x.game_date.astype(str)],
        "game": x.stage.astype(str).replace("", "Regular season").to_numpy(),
        "team": x.team_id.map(short).to_numpy(),
        "opponent": x.opp_id.map(short).to_numpy(), "coach": x.coach.to_numpy(), "situation": text,
        "their choice": [labels[c] for c in x.choice], "best choice": [labels[c] for c in x.best],
        "cost": [f"{100 * r:.1f}" for r in x.regret]})
    # a static table wraps long names; st.dataframe would cut them off
    st.table(out.drop(columns="team" if coach else "coach"), hide_index=True)
    st.caption("The cost is in points of win probability, according to the model. It is what the choice "
               "gives up on average, whether or not it worked out that night, and a point counts the same in "
               "the Finals as in October.")


def explain(info: dict) -> None:
    st.divider()
    st.caption(
        "**How it works.** Every decision in the last 2:00 of the 4th quarter or overtime, with the score "
        "within 6, is compared with the best action in the same situation, according to the exact Phase 1 "
        "model. A choice is right if it is within a quarter point of win probability of the best one. "
        "Comparisons are with that season's average coach in the same situations, so hard ones do not "
        "count against anyone. Possessions that start with under 4 seconds left are left out: there is no "
        "time to choose. A team that is ahead with the shot clock off and shoots anyway is compared with "
        "keeping the ball, which usually means being fouled, and its shot is priced as a dunk, a layup or a "
        "jumper. A team that is behind with the shot clock off counts as fouling unless it let the clock "
        "run. Playoffs are included, and games through "
        f"{day(info['through'])}.")
    st.caption(
        "**What it cannot see.** Who is on the floor, which play was called, and whether the players "
        "followed it. The coach gets the credit or the blame for whatever the team did.")
