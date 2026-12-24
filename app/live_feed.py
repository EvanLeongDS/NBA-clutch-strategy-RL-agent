"""Live page: the best choice for both teams in a clutch game being played right now, updated every few
seconds. Today's scoreboard waits for one and switches to it by itself. A finished game can be replayed play
by play through the same code.
"""

from __future__ import annotations

import time
from datetime import UTC, date, datetime, timedelta
from functools import cache

import altair as alt
import blocks
import engine
import live
import look
import pandas as pd
import requests
import streamlit as st

REFRESH = 3                    # seconds between requests to ESPN while a clutch game is on
QUIET = 15                     # and while there is none (or none at all is being played, on the scoreboard)
REDRAW = 1                     # seconds between redraws of the numbers, from the last answer
PLAY_SPEED = 2                 # seconds per play in a replay
BOTH = "Both teams"
LIVE, BOARD, REPLAY = "Live now", "Today's scoreboard", "Replay a finished game"
# Room kept for what changes size with the play (5 lines of notes under each team, 2 for the last play, 5
# options, though a team on defense has 2 or 3, and the five on the floor), so that nothing below it moves;
# and no "running" sign blinking in the corner at every redraw.
STYLE = ("<style>[class*='st-key-notes_'] {min-height: 7rem} .st-key-playline {min-height: 2.8rem} "
         "[class*='st-key-options_'] {min-height: 13rem} [class*='st-key-floor_'] {min-height: 8.6rem} "
         "[data-testid='stStatusWidget'] {visibility: hidden}</style>")
TOO_LATE = 6                   # seconds: below this the network is above what real teams managed (see show)
FEED_ERRORS = (requests.RequestException, ValueError, KeyError, TypeError)


@st.cache_data(max_entries=8, show_spinner=False)
def _scoreboard(day: str, tick: int) -> dict:
    return live.get("scoreboard", **({"dates": day} if day else {}))


@st.cache_data(max_entries=30, show_spinner=False)
def _summary(game: str, tick: int) -> dict:
    return live.get("summary", event=game)


def fetch(read, key: str, every: int) -> dict | None:
    """One request per `every` seconds, shared by everybody who has the page open. If the feed does not
    answer, the last answer stays up. every = 0: a finished game, which does not change."""
    try:
        st.session_state[f"last_{key}"] = read(key, int(time.time() // every) if every else 0)
        st.session_state.pop("feed_down", None)
    except FEED_ERRORS:
        st.session_state["feed_down"] = True
    return st.session_state.get(f"last_{key}")


def nick(name: str) -> str:
    return "Trail Blazers" if name.endswith("Trail Blazers") else name.split()[-1]


def matchup(g: live.Game) -> str:
    return f"{nick(g.names[g.away])} at {nick(g.names[g.home])}"


def colors(g: live.Game) -> dict[str, str]:
    """Each team's color, the away team's switched when the two are alike."""
    away, home = look.pair(*(look.team(g.names[t]) for t in (g.away, g.home)))
    return {g.away: away, g.home: home}


def paint(g: live.Game) -> None:
    """Team colors for the cards. Called outside the fragments, which then only change numbers."""
    st.html(look.paint({f"card_{t}": c for t, c in colors(g).items()}))


@st.cache_resource(max_entries=20, show_spinner=False)
def _advisor(names: tuple, home: str | None, code: int, net: int, ratings: str) -> live.Advisor:
    return live.Advisor(blocks.network(), blocks.ratings(), dict(names), home)


def advisor(g: live.Game, summary: dict) -> live.Advisor:
    """One per game, kept between redraws: it remembers the advice it has worked out."""
    neutral = summary["header"]["competitions"][0].get("neutralSite", False)
    # a new one when live.py, the network (a new file, or an edit to engine.py) or the ratings change
    return _advisor(tuple(sorted(g.names.items())), None if neutral else g.home, id(live.Advisor),
                    id(blocks.network()), blocks.ratings_version())


def parsed(summary: dict) -> tuple[list[live.Moment], list[live.Moment]]:
    """(every state, the decisions) of a play log, worked out once per answer from ESPN."""
    hit = st.session_state.get("live_parsed")
    if hit is None or hit[0] is not summary:
        states = live.moments(summary)
        hit = st.session_state["live_parsed"] = (summary, states, live.decisions(states))
    return hit[1], list(hit[2])


def slot(kind: str, text: str) -> None:
    """A place on the page that is there whether or not it has something to say, so that everything after it
    keeps its place and is redrawn in place instead of moving down and back up."""
    box = st.empty()
    if text:
        getattr(box, kind)(text)


# ------------------------------------------------------------------------------- one moment
def on_floor(ad: live.Advisor, m: live.Moment, team: str, roster: dict, color: str) -> str:
    """The five on the floor with their photos: who the network treats as the star (the shots "for" him) and
    the weakest free-throw shooter (whom the other team would wait to foul)."""
    names = m.floor[team]
    if names is None:
        return ('<div class="cl-floorbox"><div class="cl-label">On the floor</div>'
                '<div class="cl-ps">Not known yet.</div></div>')
    five = ad.side(team, names)[1]                 # rows in the order of `names`, or None
    star = worst = None
    if five is not None:
        star, worst = engine.star_of(five), engine.worst_free_throws(five)
    players = []
    for i, name in enumerate(names):
        who = roster.get(name, {})
        url = (look.espn_photo(who["id"]) if who.get("id")
               else look.nba_photo(five.index[i]) if five is not None else "")
        sub = [f"#{who['jersey']}" if who.get("jersey") else who.get("position", "")]
        if five is not None:
            sub.append(f"FT {five.p_ft.iloc[i]:.0%}")
        players.append({"name": name, "photo": url, "sub": " · ".join(x for x in sub if x),
                        "badges": ["Star"] * (i == star) + ["Weakest FT"] * (i == worst)})
    # the bench too, out of sight: a player coming in then has his photo at once
    bench = [look.espn_photo(r["id"]) for n, r in roster.items() if r.get("team") == team and n not in names]
    return look.floor(players, color, preload=bench)


def card(ad: live.Advisor, m: live.Moment, before: live.Moment | None, team: str, name: str,
         roster: dict, color: str) -> None:
    """What this team should do now, how much it matters, what comes next if nothing changes, and who is on
    the floor. Each part is its own element, so a redraw only touches the ones whose numbers moved."""
    q = ad.table(m, team)
    best, close = q.iloc[0], q[q.behind_best < engine.NEAR_TIE].label.tolist()
    ball = m.ball == team
    st.html(look.team_head(look.team(name), name, "With the ball" if ball else "On defense", ball, color))
    st.subheader(best.label, anchor=False)
    change = (None if before is None
              else f"{100 * (best.win - ad.win(before, team)):+.1f} points since the last play")
    st.metric("Win probability, playing optimally", f"{best.win:.1%}", change, width="content")
    top = q.head(5)
    with st.container(key=f"options_{team}"):     # a least height (STYLE), so the card keeps its size
        st.html(look.options(zip(top.label, top.win, top.behind_best, strict=True), color))
    with st.container(key=f"floor_{team}"):
        st.html(on_floor(ad, m, team, roster, color))
    plan = ad.plan(m, team)
    steps = [f"{r.label} ({r['from']} to {r.to} s)" if r["from"] > r.to else f"{r.label} ({r.to} s)"
             for _, r in plan.iterrows()]
    names = " and ".join(close) if len(close) == 2 else ", ".join(close)
    notes = [f"The choice matters little here: {len(close)} of {len(q)} options are within half a point."
             if len(close) > 3 else
             f"Close call: {names} are within half a point of each other." if len(close) > 1 else "",
             "As the clock runs, if nothing changes: " + ", then ".join(steps) + "." if len(plan) > 1 else "",
             f"Somebody on the floor for the {name} has no rating, so they count as an average lineup."
             if ad.side(team, m.floor[team])[1] is None else ""]
    with st.container(key=f"notes_{team}"):         # a least height (STYLE), so notes coming and going as the
        st.caption(" ".join(n for n in notes if n) or "\u00a0")       # clock runs do not move the page


def situation(m: live.Moment, g: live.Game) -> str:
    score = f"{nick(g.names[g.away])} {m.score[g.away]}, {nick(g.names[g.home])} {m.score[g.home]}"
    return f"{live.period_text(m.period)}, {live.clock_text(m.clock)} left. {score}"


def points(plays: list, g: live.Game) -> str:
    total = {}
    for _, team, n in plays:
        total[team] = total.get(team, 0) + n
    return ", ".join(f"{nick(g.names[t])} +{n}" for t, n in total.items())


def last_play(states: list[live.Moment], last: live.Moment, g: live.Game) -> str:
    """The last play, with the points it scored, or else the last play that scored."""
    plays = live.scoring(states, -1, last.n)
    if plays and plays[-1][0].n == last.n:
        return f"Last play: {last.text} ({points(plays[-1:], g)})."
    out = f"Last play: {last.text}. No points."
    if plays:
        m = plays[-1][0]
        when = live.clock_text(m.clock)
        when += "" if m.period == last.period else f" in {live.period_text(m.period)}"
        out += f" Last score: {m.text} ({points(plays[-1:], g)}, {when} left)."
    return out


def period_name(period: int) -> str:
    return "4th quarter" if period == 4 else live.period_text(period)


def scorebug(m: live.Moment, g: live.Game, tag: str = "", hot: bool = False) -> str:
    """Both teams at this moment: score, the ball, timeouts left and fouls to give, and the clock."""
    sides = [look.Side(look.team(g.names[t]), nick(g.names[t]), m.score[t], m.ball == t, m.timeouts[t],
                       m.to_give[t]) for t in (g.away, g.home)]
    return look.scorebug(*sides, period_name(m.period), live.clock_text(m.clock), tag, hot,
                         label=f"{matchup(g)}: {situation(m, g)}")


@cache
def timeline_spec(color: str) -> dict:
    """The chart, without its data. It changes only with the team followed, so on a new play the browser only
    moves the points; a chart whose spec changed would be built again from nothing, and blink."""
    x = alt.X("left:Q", title="seconds left", scale=alt.Scale(domain=[live.SECONDS, 0], nice=False),
              axis=alt.Axis(gridColor=blocks.GRID, domain=False, values=list(range(120, -1, -20))))
    y = alt.Y("win:Q", title=None, scale=alt.Scale(domain=[0, 1]),
              axis=alt.Axis(format="%", gridColor=blocks.GRID, domain=False, tickCount=5))
    tip = [alt.Tooltip("period:N", title="Period"), alt.Tooltip("time:N", title="Clock"),
           alt.Tooltip("score:N", title="Score"), alt.Tooltip("play:N", title="Play"),
           alt.Tooltip("best:N", title="Best choice"),
           alt.Tooltip("win:Q", title="Win probability", format=".1%")]
    order = alt.Order("left:Q", sort="descending")
    layers = [alt.Chart().transform_filter("datum.now")          # shaded from 50% to the line
              .mark_area(color=color, opacity=0.12, interpolate="step-after")
              .encode(x=x, y=y, y2=alt.Y2Datum(0.5), detail="period:N", order=order),
              alt.Chart(alt.Data(values=[{"y": 0.5}])).mark_rule(color=blocks.GRAY, strokeDash=[4, 4])
              .encode(y="y:Q")]
    for keep, color_, size in (("!datum.now", blocks.GRAY, 50), ("datum.now", color, 80)):
        layers += [
            alt.Chart().transform_filter(keep)
            .mark_line(color=color_, strokeWidth=2.5, interpolate="step-after")
            .encode(x=x, y=y, detail="period:N", order=order),
            alt.Chart().transform_filter(keep).mark_point(filled=True, size=size, opacity=1, color=color_,
                                                          stroke="white", strokeWidth=1.5)
            .encode(x=x, y=y, tooltip=tip)]
    layers += [                                     # each earlier period named at its end; the last value
        alt.Chart().transform_filter("datum.end")
        .mark_text(dx=10, align="left", fontSize=12, color=blocks.TEXT).encode(x=x, y=y, text="period:N"),
        alt.Chart().transform_filter("datum.last").mark_text(dy=-14, fontSize=13, fontWeight="bold",
                                                             color=blocks.TEXT)
        .encode(x=x, y=y, text=alt.Text("win:Q", format=".0%"))]
    pad = {"top": 12, "bottom": 5, "left": 5, "right": 12}
    return alt.layer(*layers).properties(height=260, padding=pad).configure_view(strokeWidth=0).to_dict()


def timeline(ad: live.Advisor, ms: list[live.Moment], team: str, name: str, color: str) -> None:
    """Win probability of one team through the clutch: the period being played in blue, earlier ones (the 4th
    quarter of a game in overtime) in gray."""
    now = ms[-1]
    d = pd.DataFrame([{"left": m.clock, "win": ad.win(m, team), "play": m.text,
                       "period": live.period_text(m.period), "now": m.period == now.period,
                       "time": live.clock_text(m.clock), "best": ad.table(m, team).label.iloc[0],
                       "score": f"{m.score[team]}–{m.score[team] - m.margin(team)}"} for m in ms])
    d["last"] = d.index == d.index[-1]
    d["end"] = d.index.isin(d[~d.now].groupby("period", sort=False).tail(1).index)
    title = f"{name}: win probability, {live.period_text(now.period)}"
    if not d.now.all():
        title += " (" + " and ".join(d[~d.now].period.unique()) + " in gray)"
    st.subheader(title, anchor=False)
    st.vega_lite_chart(d, timeline_spec(color), width="stretch")


def log(ad: live.Advisor, states: list[live.Moment], ms: list[live.Moment], g: live.Game) -> None:
    """Every decision so far, newest first, as a play-by-play: who made the play, the score after it, and the
    best choice for both teams (a dot marks the team with the ball)."""
    st.subheader("Every play so far", anchor=False)
    color, rows = colors(g), []
    for i in range(len(ms) - 1, -1, -1):
        m = ms[i]
        plays = live.scoring(states, ms[i - 1].n if i else -1, m.n)
        rows.append({
            "team": look.team(g.names[m.actor]) if m.actor in g.names else None,
            "clock": f"{live.period_text(m.period)} {live.clock_text(m.clock)}", "text": m.text,
            "away": m.score[g.away], "home": m.score[g.home], "scored": points(plays, g),
            "color": color[plays[-1][1]] if plays else "",
            "best": [(nick(g.names[t]), ad.table(m, t).label.iloc[0], m.ball == t)
                     for t in (g.away, g.home)]})
    st.html(look.plays(rows))


def show(g: live.Game, ad: live.Advisor, states: list[live.Moment], ms: list[live.Moment], follow: str,
         waiting: str = "", logged: list[live.Moment] | None = None, status: str | None = None,
         tag: str = "", roster: dict | None = None) -> None:
    """states: every state of the game up to now; ms: the decisions so far, the last one is now. waiting: why
    nobody can decide anything right now. logged: the decisions as the play log has them, for the chart and
    the list of plays, which then change only when a play is logged and not with every tick of the clock.
    status: live only, a line that is always there, so that the page never moves: why nobody can decide (in
    blue) or else this. tag: the chip under the clock ("Final", "Replay"); in the clutch it says so.
    roster: live.roster of the box score, for the players' photos and numbers."""
    name, color = {t: nick(n) for t, n in g.names.items()}, colors(g)
    now, before = ms[-1], ms[-2] if len(ms) > 1 else None
    hot = not tag and g.state == "in" and live.in_clutch(now.period, now.clock, now.margin(g.home))
    st.html(scorebug(now, g, "Clutch" if hot else tag, hot))
    with st.container(key="playline"):
        st.caption(last_play(states, states[-1] if waiting else now, g))
    if status is None:
        slot("info", waiting)
    else:
        st.caption(f":blue[**{waiting}**]" if waiting else status or "\u00a0")
    pick = [t for t in (g.away, g.home) if follow in (BOTH, name[t])]
    for col, t in zip(st.columns(len(pick), gap="medium"), pick, strict=True):
        with col, st.container(key=f"card_{t}"):
            card(ad, now, before, t, name[t], roster or {}, color[t])
    # under the numbers, so that they do not move when it shows up
    behind = -now.margin(now.ball)
    late = (behind == 1 and now.clock < TOO_LATE) or (behind == 2 and now.clock < 1.5)
    slot("warning", "With this little time left, read the team with the ball's chances as an upper bound. "
         "Down 1 with 3.5 to 5.5 seconds left, the network says about 37% if it plays its best, but real "
         "teams won 25% of the time. Down 1 or 2 with under 1.5 seconds left it says about 14%, and they won "
         "4%. Part of the gap is better choices (a timeout, a drive to the rim), part is the simulator, "
         "which lets a team call a timeout at once." if late else "")
    chart_team = pick[0] if len(pick) == 1 else g.home
    timeline(ad, logged or ms, chart_team, name[chart_team], color[chart_team])
    log(ad, states, logged or ms, g)


def follow_menu(g: live.Game) -> str:
    return st.segmented_control("Follow", [BOTH, nick(g.names[g.away]), nick(g.names[g.home])], default=BOTH,
                                key=f"follow_{g.id}") or BOTH


# ------------------------------------------------------------------------------- live
def today(games: list[live.Game]) -> None:
    """Every game of the day as a tile: games being played first, a game in the clutch marked."""
    order = {"in": 0, "pre": 1, "post": 2}
    rows = sorted(games, key=lambda g: (order.get(g.state, 3), g.start))
    st.html(look.tiles([(
        *(look.Side(look.team(g.names[t]), nick(g.names[t]), None if g.state == "pre" else g.score[t])
          for t in (g.away, g.home)),
        g.detail, "Clutch" if g.clutch else "Live" if g.state == "in" else "") for g in rows]))


def weekday(d: date) -> str:
    return f"{d:%A}, {d:%B} {d.day}"


def no_games(data: dict) -> str:
    """What to say on a day without games, when ESPN's scoreboard is empty or about the next day that has
    some; "" when there are games today."""
    when, day = live.slate(data), live.nba_today()
    if when is not None and when > day:
        return f"No NBA games today, {weekday(day)}. The next ones are on {weekday(when)}."
    return "" if data.get("events") else f"No NBA games today, {weekday(day)}."


def hot(games: list[live.Game]) -> list[live.Game]:
    """Games that Live now has advice for at this moment."""
    return [g for g in games if g.state == "in" and (g.clutch or g.overtime)]


def getting_close(games: list[live.Game]) -> str:
    seen = st.session_state.get("live_seen", [])
    soon = [g for g in games if g.close and not g.clutch and g.id not in seen]
    return ("Getting close: " + ", ".join(f"{matchup(g)} ({g.detail})" for g in soon)
            + ". Advice starts with 2:00 left if the score is within 6.") if soon else ""


WAITING = {"rebound": "The shot is off. The advice returns when somebody has the ball.",
           "free throws": "Free throws. The advice returns when they are done.",
           "jump ball": "Jump ball. The advice returns when somebody has the ball."}


def following(games: list[live.Game]) -> dict[str, live.Game]:
    """The games to pick from: in the clutch at some point and still being played. A final one is dropped."""
    seen = st.session_state.get("live_seen", [])
    return {g.id: g for g in games if g.id in seen and g.state == "in"}


def shape(games: list[live.Game]) -> tuple:
    """What redraws the whole page when it changes: the games to pick from. Everything else, the score
    included, is redrawn in place (numbers)."""
    return tuple(following(games))


@st.fragment(run_every=REFRESH)
def poll(mode: str) -> None:
    """Asks ESPN for news every few seconds, out of sight, and keeps the answers in the session. On the
    scoreboard, a game reaching the clutch switches the page to Live now, once per game, so that going back
    to the scoreboard sticks."""
    ss = st.session_state
    inline = ss.get("poll_run") != ss.get("page_run")         # part of a run of the whole page
    ss["poll_run"] = ss.get("page_run")
    busy = ss.get("live_now") or mode == BOARD and ss.get("live_playing")
    data = fetch(_scoreboard, "", REFRESH if busy else QUIET)
    if data is None:
        return
    games = live.scoreboard(data)
    seen = ss.setdefault("live_seen", [])     # stay with a game once it was in the clutch
    seen += [g.id for g in games if (g.clutch or g.overtime) and g.id not in seen]
    ss["live_now"] = any(g.clutch or g.close or g.overtime for g in games)
    ss["live_playing"] = any(g.state == "in" for g in games)
    pulled = ss.setdefault("live_pulled", [])
    new = [g for g in hot(games) if g.id not in pulled]
    pulled += [g.id for g in new]
    if mode == BOARD:
        if new:
            ss["live_switch"] = ", ".join(matchup(g) for g in new)
            st.rerun(scope="app")
        return
    shown = next((g for g in games if g.id == ss.get("live_shown")), None)
    if shown is not None:
        fetch(_summary, shown.id, REFRESH if shown.state == "in" else 60)
    if not inline and shape(games) != ss.get("live_drawn"):
        st.rerun(scope="app")


def live_view() -> None:
    ss = st.session_state
    poll(LIVE)
    data = ss.get("last_")
    if data is None:
        st.warning("ESPN's feed does not answer. Trying again every few seconds.")
        ss["live_drawn"] = None
        return
    games = live.scoreboard(data)
    options = following(games)
    picked, follow = None, BOTH
    if options:
        first = next((i for i, g in options.items() if g.clutch or g.overtime), next(iter(options)))
        picked = first if len(options) == 1 else st.segmented_control(
            "Game", list(options), default=first, key="live_game",
            format_func=lambda i: matchup(options[i])) or first
        g = options[picked]
        if ss.get("live_shown") != picked:
            fetch(_summary, picked, REFRESH if g.state == "in" else 60)
        paint(g)
        follow = follow_menu(g)
    ss["live_shown"] = picked
    ss["live_drawn"] = shape(games)
    numbers(picked, follow)


@st.fragment(run_every=REDRAW)
def numbers(picked: str | None, follow: str) -> None:
    """Everything that moves with the play, redrawn in place from the last answers poll() kept. It takes a
    fraction of a second, so nothing on the page flickers."""
    ss = st.session_state
    data = ss.get("last_")
    if data is None:
        return
    slot("warning", "ESPN's feed stopped answering. These are the last numbers it sent."
         if ss.get("feed_down") else "")
    games = live.scoreboard(data)
    soon = getting_close(games)
    slot("info", soon)
    if picked is None:
        going = sum(g.state == "in" for g in games)
        slot("info", "" if soon else no_games(data) or
             "No game is in the clutch right now"
             + (f", but {going} {'is' if going == 1 else 'are'} being played" if going else "")
             + ". This page checks by itself and opens the game as soon as one is: 2:00 or less left in the "
               "4th quarter or overtime, with the score within 6. A game leaves this page when it ends. "
               "Meanwhile, the sidebar has today's scoreboard, finals included, and replays of finished "
               "games.")
        return
    g = next((x for x in games if x.id == picked), None)
    summary = ss.get(f"last_{picked}")
    if g is None or summary is None:
        st.warning("ESPN has no play-by-play for this game yet.")
        return
    states, ms = parsed(summary)
    if not ms:
        st.info("Waiting for the first play in the clutch.")
        return
    latest, waiting, logged = states[-1], "", list(ms)
    if g.state == "post":
        waiting = (f"Final: {nick(g.names[g.away])} {g.score[g.away]}, "
                   f"{nick(g.names[g.home])} {g.score[g.home]}.")
    elif latest.period >= 5 and latest.clock > live.SECONDS:
        waiting = (f"{live.period_text(latest.period)}: {nick(g.names[g.away])} {g.score[g.away]}, "
                   f"{nick(g.names[g.home])} {g.score[g.home]}, {g.detail}. The advice starts again with "
                   "2:00 left if the score is within 6. Until then, this is the last decision before it.")
    elif not live.in_clutch(latest.period, latest.clock, latest.margin(g.home)):
        waiting = "Not in the clutch at the moment. This is the last decision that was."
    elif latest.waiting:
        waiting = WAITING[latest.waiting]
    elif latest.score != g.score:
        waiting = (f"The scoreboard says {g.score[g.away]}–{g.score[g.home]}, so the play log is behind. The "
                   "advice below may be about the previous play.")
    else:
        ms[-1] = live.catch_up(ms[-1], g)
    ago = ""
    if latest.at and g.state == "in":
        ago = (datetime.now(UTC) - datetime.fromisoformat(latest.at.replace("Z", "+00:00"))).total_seconds()
        ago = f"The last play was logged {max(ago, 0):.0f} seconds ago."
    show(g, advisor(g, summary), states, ms, follow, waiting, logged, ago,
         tag="Final" if g.state == "post" else "", roster=live.roster(summary))


# ------------------------------------------------------------------------------- scoreboard
def board_view() -> None:
    poll(BOARD)
    scores()


@st.fragment(run_every=REDRAW)
def scores() -> None:
    """Every game of the day, redrawn in place from the last answer poll() kept."""
    ss = st.session_state
    data = ss.get("last_")
    if data is None:
        st.warning("ESPN's feed does not answer. Trying again every few seconds.")
        return
    slot("warning", "ESPN's feed stopped answering. These are the last scores it sent."
         if ss.get("feed_down") else "")
    games = live.scoreboard(data)
    slot("info", getting_close(games))
    st.subheader("Today's scoreboard", anchor=False)
    if none := no_games(data):
        st.info(none)
        return
    st.caption(weekday(live.slate(data)))
    today(games)
    st.caption("When a game reaches the clutch (2:00 or less in the 4th quarter or overtime, with the score "
               "within 6), the page switches to Live now by itself.")


# ------------------------------------------------------------------------------- replay
def replay_view(g: live.Game, summary: dict, playing: bool) -> None:
    states, ms = parsed(summary)
    if not ms:
        st.info("This game was never within 6 points in the last two minutes. Pick a closer one.")
        return
    key = f"step_{g.id}"
    if len(ms) > 1:
        if playing:
            st.session_state[key] = min(st.session_state.get(key, 0) + 1, len(ms))
        step = st.slider("Play", 1, len(ms), 1, key=key)
    else:
        step = 1
    show(g, advisor(g, summary), states, ms[:step], follow_menu(g), tag="Replay", roster=live.roster(summary))


def replay() -> None:
    yesterday = date.today() - timedelta(days=1)
    with st.sidebar:
        when = st.date_input("Date", yesterday, max_value=date.today(), key="replay_date")
    data = fetch(_scoreboard, f"{when:%Y%m%d}", 0 if when < yesterday else 60)
    if data is None:
        st.warning("ESPN's feed does not answer. Try again in a moment.")
        return
    games = {g.id: g for g in sorted(live.scoreboard(data), key=lambda g: abs(g.margin)) if g.state == "post"}
    if not games:
        st.info(f"No finished games on {blocks.day(when.isoformat())}. Pick another date in the sidebar.")
        return
    label = lambda i: (f"{matchup(games[i])}, {games[i].score[games[i].away]}–"             # noqa: E731
                       f"{games[i].score[games[i].home]}")
    with st.sidebar:
        picked = st.selectbox("Game, closest first", list(games), format_func=label,
                              key=f"replay_game_{when}")
        playing = st.toggle("Play it", key="replay_play", help=f"One play every {PLAY_SPEED} seconds.")
    summary = fetch(_summary, picked, 0)
    if summary is None:
        st.warning("ESPN has no play-by-play for this game.")
        return
    st.subheader(label(picked), anchor=False)
    st.caption(f"{blocks.day(when.isoformat())}. Players are rated as of today, not as of that night.")
    paint(games[picked])
    st.fragment(run_every=PLAY_SPEED if playing else None)(replay_view)(games[picked], summary, playing)


ss = st.session_state
ss["page_run"] = ss.get("page_run", 0) + 1     # not counting fragment reruns
if "live_mode" not in ss:                     # open on Live now only if it has a game to show
    data = fetch(_scoreboard, "", REFRESH)
    ss["live_pulled"] = [g.id for g in hot(live.scoreboard(data) if data else [])]
    ss["live_mode"] = LIVE if ss["live_pulled"] else BOARD
if switch := ss.pop("live_switch", None):     # from poll(), on the scoreboard
    ss["live_mode"] = LIVE
    st.toast(f"In the clutch: {switch}.", icon=":material/sensors:")
st.html(STYLE)
st.title("Live clutch games")
with st.sidebar:
    mode = st.radio("Show", [LIVE, BOARD, REPLAY], key="live_mode")
if mode == LIVE:
    live_view()
elif mode == BOARD:
    board_view()
else:
    replay()
st.divider()
st.caption(
    "**How it works.** The score, clock, fouls, timeouts and the ten players on the floor come from ESPN's "
    "public play-by-play. The Phase 2 network then gives every option's win probability for both teams, each "
    "playing optimally against an opponent that plays like real coaches, so the two teams' numbers do not "
    "add up to 100%.")
st.caption(
    "**What to keep in mind.** The feed is unofficial and runs behind the arena, often by more than a TV "
    "broadcast. The network's own error is about half a point, so smaller differences mean nothing.")
