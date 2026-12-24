"""Live page: the best choice for both teams in a clutch game being played right now, updated every few
seconds. Today's scoreboard waits for one and switches to it by itself. A finished game can be replayed play
by play through the same code.
"""

from __future__ import annotations

import time
from datetime import UTC, date, datetime, timedelta

import altair as alt
import blocks
import engine
import live
import pandas as pd
import requests
import streamlit as st

REFRESH = 3                    # seconds between requests to ESPN while a clutch game is on
QUIET = 15                     # and while there is none (or none at all is being played, on the scoreboard)
REDRAW = 1                     # seconds between redraws of the numbers, from the last answer
PLAY_SPEED = 2                 # seconds per play in a replay
BOTH = "Both teams"
LIVE, BOARD, REPLAY = "Live now", "Today's scoreboard", "Replay a finished game"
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


@st.cache_resource(max_entries=20, show_spinner=False)
def _advisor(names: tuple, home: str | None) -> live.Advisor:
    return live.Advisor(blocks.network(), blocks.ratings(), dict(names), home)


def advisor(g: live.Game, summary: dict) -> live.Advisor:
    """One per game, kept between redraws: it remembers the advice it has worked out."""
    neutral = summary["header"]["competitions"][0].get("neutralSite", False)
    return _advisor(tuple(sorted(g.names.items())), None if neutral else g.home)


def parsed(summary: dict) -> tuple[list[live.Moment], list[live.Moment]]:
    """(every state, the decisions) of a play log, worked out once per answer from ESPN."""
    hit = st.session_state.get("live_parsed")
    if hit is None or hit[0] is not summary:
        states = live.moments(summary)
        hit = st.session_state["live_parsed"] = (summary, states, live.decisions(states))
    return hit[1], list(hit[2])


# ------------------------------------------------------------------------------- one moment
def card(ad: live.Advisor, m: live.Moment, before: live.Moment | None, team: str, name: str) -> None:
    """What this team should do now, how much it matters, and what comes next if nothing changes."""
    q = ad.table(m, team)
    best, close = q.iloc[0], q[q.behind_best < engine.NEAR_TIE].label.tolist()
    st.caption(f"{name}, {'with the ball' if m.ball == team else 'on defense'}")
    st.subheader(best.label, anchor=False)
    change = (None if before is None
              else f"{100 * (best.win - ad.win(before, team)):+.1f} points since the last play")
    st.metric("Win probability, playing optimally", f"{best.win:.1%}", change, width="content")
    if len(close) > 3:
        st.caption(f"The choice matters little here: {len(close)} of {len(q)} options are within half a "
                   "point.")
    elif len(close) > 1:
        st.caption(f"Close call: {' and '.join(close) if len(close) == 2 else ', '.join(close)} are within "
                   "half a point of each other.")
    top = q.head(5)
    st.table(pd.DataFrame({
        "option": top.label, "win": [f"{100 * w:.1f}%" for w in top.win],
        "behind the best": ["" if b == 0 else f"−{100 * b:.1f}" for b in top.behind_best]}), hide_index=True)
    plan = ad.plan(m, team)
    if len(plan) > 1:
        steps = [f"{r.label} ({r['from']} to {r.to} s)" if r["from"] > r.to else f"{r.label} ({r.to} s)"
                 for _, r in plan.iterrows()]
        st.caption("As the clock runs, if nothing changes: " + ", then ".join(steps) + ".")
    if ad.side(team, m.floor[team])[1] is None:
        st.caption(f"Somebody on the floor for the {name} has no rating, so they count as an average lineup.")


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


def details(m: live.Moment, g: live.Game) -> str:
    part = [f"{nick(g.names[t])}: {m.timeouts[t]} timeout{'' if m.timeouts[t] == 1 else 's'}, "
            f"{'a' if m.to_give[t] else 'no'} foul to give" for t in (g.away, g.home)]
    return "; ".join(part) + "."


def timeline(ad: live.Advisor, ms: list[live.Moment], team: str, name: str) -> None:
    """Win probability of one team through the clutch: the period being played in blue, earlier ones (the 4th
    quarter of a game in overtime) in gray."""
    now = ms[-1]
    d = pd.DataFrame([{"left": m.clock, "win": ad.win(m, team), "play": m.text,
                       "period": live.period_text(m.period), "now": m.period == now.period,
                       "time": live.clock_text(m.clock), "best": ad.table(m, team).label.iloc[0],
                       "score": f"{m.score[team]}–{m.score[team] - m.margin(team)}"} for m in ms])
    title = f"{name}: win probability, {live.period_text(now.period)}"
    if not d.now.all():
        title += " (" + " and ".join(d[~d.now].period.unique()) + " in gray)"
    st.subheader(title, anchor=False)
    x = alt.X("left:Q", title="seconds left", scale=alt.Scale(domain=[live.SECONDS, 0], nice=False),
              axis=alt.Axis(gridColor=blocks.GRID, domain=False, values=list(range(120, -1, -20))))
    y = alt.Y("win:Q", title=None, scale=alt.Scale(domain=[0, 1]),
              axis=alt.Axis(format="%", gridColor=blocks.GRID, domain=False, tickCount=5))
    tip = [alt.Tooltip("period:N", title="Period"), alt.Tooltip("time:N", title="Clock"),
           alt.Tooltip("score:N", title="Score"), alt.Tooltip("play:N", title="Play"),
           alt.Tooltip("best:N", title="Best choice"),
           alt.Tooltip("win:Q", title="Win probability", format=".1%")]
    half = alt.Chart(pd.DataFrame({"y": [0.5]})).mark_rule(color=blocks.GRAY, strokeDash=[4, 4]).encode(
        y="y:Q")
    layers = [half]
    for current, color in ((False, blocks.GRAY), (True, blocks.BLUE)):
        part = d[d.now == current]
        if part.empty:
            continue
        layers += [
            alt.Chart(part).mark_line(color=color, strokeWidth=2, interpolate="step-after").encode(
                x=x, y=y, detail="period:N", order=alt.Order("left:Q", sort="descending")),
            alt.Chart(part).mark_point(filled=True, size=80 if current else 50, opacity=1, color=color,
                                       stroke="white", strokeWidth=1.5).encode(x=x, y=y, tooltip=tip)]
    past = d[~d.now].groupby("period", sort=False).tail(1)
    if not past.empty:                                              # name each earlier period at its end
        layers.append(alt.Chart(past).mark_text(dx=10, align="left", fontSize=12, color=blocks.TEXT).encode(
            x=x, y=y, text="period:N"))
    layers.append(alt.Chart(d.tail(1)).mark_text(dy=-14, fontSize=13, fontWeight="bold", color=blocks.TEXT)
                  .encode(x=x, y=y, text=alt.Text("win:Q", format=".0%")))
    pad = {"top": 12, "bottom": 5, "left": 5, "right": 12}
    st.altair_chart(alt.layer(*layers).properties(height=260, padding=pad).configure_view(strokeWidth=0),
                    width="stretch")


def log(ad: live.Advisor, states: list[live.Moment], ms: list[live.Moment], g: live.Game) -> None:
    st.subheader("Every play so far", anchor=False)
    rows = []
    for i in range(len(ms) - 1, -1, -1):
        m = ms[i]
        plays = live.scoring(states, ms[i - 1].n if i else -1, m.n)
        r = {"clock": f"{live.period_text(m.period)} {live.clock_text(m.clock)}",
             "score": f"{m.score[g.away]}–{m.score[g.home]}", "what happened": m.text,
             "scored": points(plays, g), "ball": nick(g.names[m.ball])}
        for t in (g.away, g.home):
            r[f"best for the {nick(g.names[t])}"] = ad.table(m, t).label.iloc[0]
        rows.append(r)
    st.table(pd.DataFrame(rows), hide_index=True)


def show(g: live.Game, ad: live.Advisor, states: list[live.Moment], ms: list[live.Moment], follow: str,
         waiting: str = "") -> None:
    """states: every state of the game up to now; ms: the decisions so far, the last one is now. waiting: why
    nobody can decide anything right now."""
    name = {t: nick(n) for t, n in g.names.items()}
    now, before = ms[-1], ms[-2] if len(ms) > 1 else None
    st.markdown(f"**{situation(now, g)}**")
    st.caption(f"{last_play(states, states[-1] if waiting else now, g)} {details(now, g)}")
    if waiting:
        st.info(waiting)
    behind = -now.margin(now.ball)
    if (behind == 1 and now.clock < TOO_LATE) or (behind == 2 and now.clock < 1.5):
        st.warning("With this little time left, read the team with the ball's chances as an upper bound. "
                   "Down 1 with 3.5 to 5.5 seconds left, the network says about 37% if it plays its best, "
                   "but real teams won 25% of the time. Down 1 or 2 with under 1.5 seconds left it says "
                   "about 14%, and they won 4%. Part of the gap is better choices (a timeout, a drive to the "
                   "rim), part is the simulator, which lets a team call a timeout at once.")
    pick = [t for t in (g.away, g.home) if follow in (BOTH, name[t])]
    if len(pick) == 2:
        for col, t in zip(st.columns(2, gap="large"), pick, strict=True):
            with col:
                card(ad, now, before, t, name[t])
    else:
        card(ad, now, before, pick[0], name[pick[0]])
    chart_team = pick[0] if len(pick) == 1 else g.home
    timeline(ad, ms, chart_team, name[chart_team])
    log(ad, states, ms, g)


def follow_menu(g: live.Game) -> str:
    return st.segmented_control("Follow", [BOTH, nick(g.names[g.away]), nick(g.names[g.home])], default=BOTH,
                                key=f"follow_{g.id}") or BOTH


# ------------------------------------------------------------------------------- live
def today(games: list[live.Game]) -> None:
    order = {"in": 0, "pre": 1, "post": 2}
    rows = sorted(games, key=lambda g: (order.get(g.state, 3), g.start))
    st.table(pd.DataFrame([{
        "game": matchup(g), "status": g.detail + (" · clutch" if g.clutch else ""),
        "score": "" if g.state == "pre" else f"{g.score[g.away]}–{g.score[g.home]}"} for g in rows]),
        hide_index=True)


def hot(games: list[live.Game]) -> list[live.Game]:
    """Games that Live now has advice for at this moment."""
    return [g for g in games if g.state == "in" and (g.clutch or g.overtime)]


def getting_close(games: list[live.Game]) -> None:
    soon = [g for g in games if g.close and not g.clutch and g.id not in st.session_state.get("live_seen", [])]
    if soon:
        st.info("Getting close: " + ", ".join(f"{matchup(g)} ({g.detail})" for g in soon)
                + ". Advice starts with 2:00 left if the score is within 6.")


WAITING = {"rebound": "The shot is off. The advice returns when somebody has the ball.",
           "free throws": "Free throws. The advice returns when they are done.",
           "jump ball": "Jump ball. The advice returns when somebody has the ball."}


def shape(games: list[live.Game]) -> tuple:
    """What redraws the whole page when it changes: the clutch games to pick from, and the score, period and
    state of the one on screen. Everything else is redrawn in place (numbers)."""
    ss = st.session_state
    ids = {g.id for g in games}
    g = next((g for g in games if g.id == ss.get("live_shown")), None)
    return (tuple(i for i in ss.get("live_seen", []) if i in ids),
            None if g is None else (g.id, g.score[g.away], g.score[g.home], g.period, g.state))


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
    options = {g.id: g for g in games if g.id in ss.get("live_seen", [])}
    picked, follow = None, BOTH
    if options:
        first = next((i for i, g in options.items() if g.clutch or g.overtime), next(iter(options)))
        picked = first if len(options) == 1 else st.segmented_control(
            "Game", list(options), default=first, key="live_game",
            format_func=lambda i: matchup(options[i])) or first
        g = options[picked]
        if ss.get("live_shown") != picked:
            fetch(_summary, picked, REFRESH if g.state == "in" else 60)
        st.subheader(matchup(g), anchor=False)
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
    if ss.get("feed_down"):
        st.warning("ESPN's feed stopped answering. These are the last numbers it sent.")
    games = live.scoreboard(data)
    getting_close(games)
    if picked is None:
        if not any(g.close for g in games):
            going = sum(g.state == "in" for g in games)
            st.info("No game is in the clutch right now"
                    + (f", but {going} {'is' if going == 1 else 'are'} being played" if going else "")
                    + ". This page checks by itself and opens the game as soon as one is: 2:00 or less left "
                      "in the 4th quarter or overtime, with the score within 6. Meanwhile, the sidebar has "
                      "today's scoreboard and replays of finished games.")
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
    latest, waiting = states[-1], ""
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
    show(g, advisor(g, summary), states, ms, follow, waiting)
    if latest.at and g.state == "in":
        ago = (datetime.now(UTC) - datetime.fromisoformat(latest.at.replace("Z", "+00:00"))).total_seconds()
        st.caption(f"The last play was logged {max(ago, 0):.0f} seconds ago.")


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
    if ss.get("feed_down"):
        st.warning("ESPN's feed stopped answering. These are the last scores it sent.")
    games = live.scoreboard(data)
    getting_close(games)
    st.subheader("Today's scoreboard", anchor=False)
    if not games:
        st.info("No games today.")
        return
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
    show(g, advisor(g, summary), states, ms[:step], follow_menu(g))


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
