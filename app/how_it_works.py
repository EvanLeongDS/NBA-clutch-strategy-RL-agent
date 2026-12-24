"""How it works page: the data, the models and the algorithms behind every other page, in plain words.

The numbers here come from the reports in results/ and the README; keep them in step when those change.
"""

from __future__ import annotations

import streamlit as st

# top to bottom, so that it keeps a readable size in a narrow window
PIPELINE = """
digraph {
  rankdir=TB; nodesep=0.18; ranksep=0.32; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fillcolor="#f5f6f8", color="#d5d9e0", fontname="Inter",
        fontsize=12, fontcolor="#191919", margin="0.14,0.06"];
  edge [color="#9aa3af", arrowsize=0.6];

  data [label="10 seasons of play-by-play\\n(stats.nba.com)"];
  poss [label="Possessions, lineups\\nand decisions"];
  sim1 [label="Simulator v1\\nclock, score, ball, fouls"];
  exact [label="Exact solution\\n(backward induction)"];
  qlearn [label="Q-learning\\n(a check)"];
  ratings [label="Player and\\nteam ratings"];
  outcomes [label="7 outcome models"];
  sim2 [label="Simulator v2\\n+ both lineups,\\ntimeouts, zones"];
  dqn [label="Deep Q-network"];
  espn [label="ESPN feed", style="rounded,dashed", fillcolor="white"];

  node [fillcolor="#e3effc", color="#257de0", fontcolor="#0b3d78"];
  byteam [label="By team"]; report [label="Team report"]; coaches [label="Coach\\nrankings"];
  live [label="Live games"]; lineup [label="By lineup"];
  { rank=same; byteam; report; coaches; lineup; live; }
  { rank=same; ratings; espn; }

  data -> poss -> sim1 -> exact -> byteam;
  exact -> report; exact -> coaches;
  sim1 -> qlearn;
  poss -> ratings -> outcomes -> sim2 -> dqn -> lineup;
  dqn -> live;
  sim1 -> sim2 [style=dashed];
  espn -> ratings [style=dashed];
  espn -> live [style=dashed];
}
"""
SECTIONS = {"data": "1. The data", "phase-1": "2. Phase 1: the game in a few numbers",
            "phase-2": "3. Phase 2: who is on the floor", "scoring": "4. Scoring real decisions",
            "live": "5. Live games and fresh ratings", "value": "6. What better decisions are worth",
            "limits": "7. What to keep in mind"}

st.title("How it works")
intro, picture = st.columns([1, 1], gap="large")
with intro:
    st.markdown(
        "Every page answers one question: **in the last two minutes of a close game, what should a team "
        "do?** \"Close\" means 2:00 or less left in the 4th quarter or overtime, with the score within 6. "
        "The answer comes in three steps: build a model of how those minutes play out from ten seasons of "
        "NBA play-by-play, test it on a season it never saw, then find the choices that win most often "
        "against a team that plays the way real coaches do.")
    st.markdown("**On this page**\n\n" + "\n".join(f"- [{t}](#{k})" for k, t in SECTIONS.items()))
with picture:
    st.graphviz_chart(PIPELINE, width="content")
    st.caption("How the pieces fit together. Blue boxes are the dashboard's pages. Dashed lines are inputs "
               "that update while the dashboard runs, or that one simulator borrows from the other.")


def section(key: str) -> None:
    st.header(SECTIONS[key], anchor=key)


# ---------------------------------------------------------------------------------------------- data
section("data")
st.markdown("""
Ten seasons, 2016-17 to 2025-26, regular season and playoffs, from stats.nba.com: 12,812 games and
6.3 million play-by-play events.

- **Possessions.** Play-by-play lists events, not possessions. A state machine walks through each game
  and rebuilds 2.56 million possessions, keeping track of who has the ball, each team's foul to give
  (under the last-two-minutes rule) and timeouts left. It handles the awkward cases: and-ones whose free
  throw is logged before the basket, team rebounds after a missed first free throw, and fouls after which
  the fouled team keeps the ball (flagrant, clear-path, away-from-play and take fouls).
- **Checks.** Points added up from the events equal the final score in every game, and fouls to give agree
  with the official scorer's penalty markers in all but 5 of 470,148 fouls. The 44 games whose logs fail
  these checks, and the 171 games of the 2020 bubble, are left out.
- **Lineups.** Who is on the floor is rebuilt from substitutions. It matches the NBA's official rotation
  data in 98% of the possessions checked.
- **Decisions.** Each clutch possession is labeled with what the defense chose (foul on purpose, or
  defend) and what the offense chose (a quick 2, a quick 3, hold for a late shot, run out the clock). A
  hand check of 135 possessions found the labels right 97% to 100% of the time, depending on the label.
- **Recency.** Recent seasons count more (a half-life of three seasons), so the model follows today's
  game, with more 3s and the take-foul rule. 2025-26 was held out to test the model, then added back for
  the final fit.
""")

# ---------------------------------------------------------------------------------------------- phase 1
section("phase-1")
st.subheader("The simulator", anchor=False)
st.markdown("""
A situation is four things: seconds left (up to 120), the score margin, who has the ball, and whether
each team has a foul to give. On each possession the defense chooses first (foul on purpose, or defend),
then the offense: shoot a 2 or a 3 at normal pace, hold the ball and then shoot one, or run out the clock.

What happens next is drawn from rates measured in real clutch possessions:

- makes and shooting fouls by shot type and clock. Shots at the end of a hold go in far less often
  (40% of 2s, against 55%);
- defenses give a team down 4 or more easier shots and guard a one-possession game harder, and a team that
  gets the ball with 4 seconds or less has to rush;
- offensive rebounds, turnovers, free throws (with a separate rate after intentional fouls) and how long
  possessions take;
- a team that trails with the shot clock off must chase the ball, which ends in a foul, a steal or a
  layup at measured rates. A deliberate foul has to come before the shot: up 3, the defense gets there
  first 70% to 90% of the time;
- with a few seconds left a team often can't get a shot off at all (62% of possessions that start with
  under 2 seconds), whatever its strategy.

Rates with little data behind them are pulled toward a broader rate (beta-binomial shrinkage). The other
team always plays like real coaches: in each situation it picks each action as often as NBA coaches did.
This is called the coach policy.
""")
st.markdown("""
**Tested on a season it never saw.** Each of 432 close 2025-26 games was replayed from its first
possession inside 2:00. The simulator gave the team with the ball 48.6% wins; those teams really won
50.2% (the bar was within 2%). Its Brier score (0.1570) matched a lookup table of historical win rates
(0.1572), and 29 of 30 score-and-clock situations fell inside its 95% interval. The first version failed
this test. Each fix came from the data: slower, worse shots after a hold, non-shooting fouls, a turnover
rate that depends on the margin, and a fairer starting point for the test.
""")

st.subheader("Solving it exactly: backward induction", anchor=False)
st.markdown("""
Every event takes at least a second, so the game can be solved backward. With 1 second left the result of
each action is easy to work out. With 2 seconds left, each action leads either to the end of the game or to
a 1-second situation whose value is already known, and so on up to 120 seconds. At each step a situation
is worth the win probability of its best action. This is **backward induction**, a form of dynamic
programming. It gives the exact win probability of every action in every situation, in under a second.
The *By team* page shows these tables.
""")

st.subheader("Learning it: Q-learning", anchor=False)
st.markdown("""
To check that reinforcement learning finds the same answers without being told the rules, a **tabular
Q-learning** agent played 30 million simulated games. It keeps a table with an estimated win probability
for every action in every situation, and after each game it nudges each estimate it used toward what
followed. It explores by trying a random action with probability ε, which falls from 100% to 5%. Each game
starts in a random situation with a random first action, so rarely chosen actions keep being tried. It
ends up choosing the exact best action in 91% of clear decisions (those where the best action is better by
at least 1%), and gives up 0.11% of win probability per decision.
""")

st.subheader("How sure: the bootstrap", anchor=False)
st.markdown("""
The simulator was refit 100 times, each time on a resample of the games: a **Poisson bootstrap**, which
multiplies every game's weight by a random whole number that averages 1. The whiskers on the *By team*
page are the spread of those 100 answers, and "how sure" is the share of them in which the same action is
still best. A team's own version uses its shooting, free throws and offensive rebounding from the last
three seasons, pulled toward the league average (more so when there is less data), together with its own
clutch decisions.
""")

# ---------------------------------------------------------------------------------------------- phase 2
section("phase-2")
st.subheader("Player and team ratings", anchor=False)
st.markdown("""
Before every game each player gets ratings built only from earlier games: makes and attempts from four
zones (at the rim, mid-range, corner 3, above-the-break 3), free throws, shooting fouls drawn, and
possessions used. Old games fade. Shooting skill has a half-life of 500 days, a player's role (how often
and from where they shoot) 60 days, and team ratings (rebounding, turnovers, opponents' shooting by zone)
90 days. A player with few attempts from a zone is pulled toward players who shoot about as often from
there, not toward the league average: a center who takes one 3 a month is not an average 3-point shooter.
""")

st.subheader("Outcome models", anchor=False)
st.markdown("""
Seven small **logistic regressions** turn the ten players' ratings into the probabilities the simulator
needs. They are fit on last-two-minute possessions, weighted toward recent seasons.

| Model | Predicts | From |
|---|---|---|
| Who shoots | which player shoots, and from which zone (a conditional logit) | the five on the floor |
| Make | whether the shot goes in | zone, shooter, defense, home, timeout, a 3 everyone expects |
| Shooting foul | whether the shooter is fouled | 2 or 3, shooter |
| Offensive rebound | who gets a missed shot | zone, both teams' rebounding |
| Turnover | whether the possession ends in a turnover | time, margin, both teams' turnover rates |
| Free throw | whether it goes in | shooter |
| Who is fouled | whom an intentional foul sends to the line | the five on the floor |

All seven beat the league averages they replace on the held-out season, five of them clearly. Each was
also compared with a gradient-boosted model (LightGBM) given more features.
""")

st.subheader("Simulator v2", anchor=False)
st.markdown("""
Simulator v2 plays the same two minutes with the real ten players. It adds timeouts (and the better
possession after one), four shot zones, a star (the player with the highest recent usage of the five) and a
choice of whom to foul. The offense has 15 options: take the first good look, hunt a 2 or a 3, hunt one
zone, get the star a 2 or a 3, hold the ball and then do one of those, run out the clock, or call a
timeout. The defense has 3: defend, foul whoever has the ball, or wait for their worst free-throw shooter
to touch it and foul that player (pressing while it waits when it is behind).

A hunted shot is not available on demand. Looks come second by second at the rates measured for teams
that needed that shot, so the agent cannot simply order a layup. Simulator v2 passes the same test as v1
(1.4% off on the 432 held-out games), and with ten average players it gives v1's answers.
""")

st.subheader("The network: a Deep Q-Network", anchor=False)
st.markdown("""
With two lineups fixed, simulator v2 can still be solved exactly, but each pair takes a few seconds and
there are millions of pairs. So one neural network learns to answer for any pair at once.

- **Input: 143 numbers.** The situation (the clock in several forms, margin, ball, fouls to give, timeouts,
  just after a timeout or not) and, for each team, what the outcome models say about its five: how often
  the star and the others shoot from each zone, how much better or worse than average they make shots,
  draw fouls and make free throws, and the team's rebounding, turnovers and defense by zone.
- **Output:** the win probability of each of the 18 actions. Actions that are not allowed, such as a
  timeout with none left, are masked out.
- **Training.** A **Double DQN** with **dueling heads** and **prioritized replay**. Double: one network
  picks the next action and a slowly updated copy rates it, which stops the estimates from creeping
  upward. Dueling: the network estimates separately how good the situation is and how much each action
  adds. Prioritized replay: the past decisions it got most wrong are replayed more often. It played 40
  million decisions against the coach policy, exploring at random at first, in about an hour on a laptop.
  Like Q-learning, it learns only from wins and losses.
- **Graded, never taught.** The exact solutions are used only to grade it, on 24 real matchups from games
  it never trained on. Its choice is within 0.25% of the best action in about 96% of situations, it gets
  99% of clear decisions right, and its win probabilities are off by about 0.5% on average.
- **Weak spots.** Up 3, it never waits for their worst free-throw shooter, which the exact answer does in
  about a quarter of the situations with 24 seconds or less (a cost of about 0.08% per situation). Down 3,
  it hardly notices who takes the 3. The *By lineup* page warns about lineups unlike those it trained on,
  and about options too close to call.
""")

# ---------------------------------------------------------------------------------------------- real choices
section("scoring")
st.markdown("""
*Team report* and *Coach rankings* score more than 80,000 real decisions since 2016-17, playoffs and the
current season included, with the exact Phase 1 model.

1. A decision costs the win probability it gave up against the best action in that situation. It counts as
   right if it is within 0.25% of the best.
2. That cost is compared with what the average coach of the same season gives up in the same situations,
   so nobody is marked down for facing harder ones.
3. One season of close games is mostly noise, so each coach's score is pulled toward average, the more so
   the fewer close games they have (**empirical Bayes**). It is shown with a 95% range and scaled to wins
   per 82 games.

Possessions that start with 3 seconds or less are not scored: there is no time to choose. Coaches really do
differ, but not by much. When each coach's games are split into two random halves, the halves' scores
correlate 0.35, and the best and worst coaches are about 0.1 wins a season apart.
""")

# ---------------------------------------------------------------------------------------------- live
section("live")
st.markdown("""
- **Live games** reads ESPN's public scoreboard and play-by-play every 3 seconds and rebuilds the
  situation: score, clock, who has the ball, fouls to give, timeouts and the ten players on the floor.
  Checked on 56 finished games against stats.nba.com, the ball, score and clock agreed in 521 of 530
  situations, and the lineups in 580 of 583. The network then rates every option for both teams. Each
  team's numbers assume it plays its best against an opponent that plays like real coaches, so the two
  don't add up to 100%.
- **Every 3 hours** the dashboard adds newly finished games from ESPN to the ratings and updates rosters
  and injuries. Rebuilt this way over the current season, the ratings match those made from stats.nba.com:
  games played are identical, and the network's inputs differ by at most 0.03.
""")

# ---------------------------------------------------------------------------------------------- value
section("value")
st.markdown("""
One team switches from real coaches' choices to the model's at the first close moment inside 2:00, while
its opponent keeps playing like real coaches. Measured in simulator v2:

| Policy | Wins per team per 82 games, against real coaches |
|---|---|
| Phase 1 policy | +0.29 |
| The network, which sees both lineups | +0.89 |
| Exact best for each pair of lineups | +1.01 |

Most of the gain comes from more choices: the spot, the star, whom to foul and timeouts. Knowing which ten
players are on the floor adds only 0.03; clock and score decide the end of a game far more. In the simpler
v1 simulator the Phase 1 policy is worth +0.67, so either simulator's gains could be off by about a factor
of two on calls this close.
""")

# ---------------------------------------------------------------------------------------------- limits
section("limits")
st.markdown("""
- Every gain is measured inside the simulator, so it is an upper bound on what a real team would gain.
- Make rates come from the shots teams chose to take, which may flatter quick shots and 3s where the model
  recommends them.
- Play calls, individual matchups beyond the ratings, exact court position and zone defense are not
  modeled. Zone was tested as a scenario: up to 40% zone does not change the answers tested.
- The live feed is unofficial and runs behind the arena. In the last 5 seconds the network rates a
  trailing team with the ball higher than real teams did (about 37% against 25% down 1 with 4 to 5 seconds
  left).
""")
