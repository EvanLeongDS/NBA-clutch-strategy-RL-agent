# NBA Clutch Strategy RL Agent

An RL agent that learns what to do in the last 2 minutes of close NBA games (shoot a 2 or a 3, foul on purpose, or hold for the last shot), then checks real coaches' decisions against it.

A "clutch" situation here is the last 2:00 of the 4th quarter or overtime with the score within 6 points. See [PLAN.md](PLAN.md) for the full roadmap: data, simulator, value iteration and Q-learning, evaluation, a Streamlit dashboard, then player-level detail and a Deep Q-Network.

**Status:** both phases are done ([results/RESULTS.md](results/RESULTS.md)).

- **Phase 1 (weeks 1 to 3):** data, a simulator that passes its validation gate on a held-out season, exact and Q-learning agents, and the evaluation against real coaches. Inside that simulator the optimal policy is worth about 1.2 wins per team per season.
- **Phase 2 (weeks 4 to 7):** the ten real players, shot locations, timeouts, and a Deep Q-Network. In the more detailed simulator the Phase 1 policy is worth 0.8 wins and the best policy 1.3. Knowing who is on the floor accounts for only 0.02 of that. The network passes three of its four checks: it does not react enough to who takes the shot when down 3.
- **Not run yet:** the dashboard is ready for Azure Container Apps but not deployed. The network was trained on a laptop; the Azure ML jobs in [`infra/aml/`](infra/aml/) are written and checked offline only.

## Data

Ten seasons (2016-17 to 2025-26), regular season and playoffs, pulled from stats.nba.com with [`nba_api`](https://github.com/swar/nba_api).

| | |
|---|---|
| Games | 12,812 |
| Play-by-play events | 6,297,864 |
| Reconstructed possessions | 2,557,787 |
| Clutch possessions | 51,618, in 5,864 games |
| Games within 6 at 2:00 of the 4th | 4,540 |

### Pipeline

```
stats.nba.com ──► data/raw/ (gzipped JSON cache, also copied to Azure Blob)
                     │  python -m clutch.parse
                     ▼
              data/processed/*.parquet   (events, possessions, games, parse quality)
                     │  python -m clutch.db load
                     ▼
              PostgreSQL:  raw.*  →  staging.*  →  marts.*
                     │  python -m clutch.sim.params
                     ▼
              data/processed/sim_params.json  →  simulator, solver, agents
```

- **`raw`**: game results and player season stats, as delivered.
- **`staging`**: normalized events, reconstructed possessions, per-game parse quality (`game_quality`), and decision labels (`possession_labels`, `clutch_possessions`, `entry_states`).
- **`marts`**: summary probability tables (make rates by shot type and game clock, shooting-foul and and-one rates, clutch FT%, offensive rebound rates, turnover rates, possession lengths, intentional-foul outcomes, the empirical coach policy, real win rates at 2:00). Sparse cells are shrunk toward a parent rate (beta-binomial).

### Possession reconstruction

Play-by-play data records events, not possessions. [`possessions.py`](src/clutch/parse/possessions.py) rebuilds possessions with a state machine that handles:
- and-ones, including the free throw that is sometimes logged before its basket,
- dead-ball team rebounds after a missed first free throw,
- flagrant, clear-path, away-from-play, inbound and take fouls, after which the fouled team keeps the ball,
- loose-ball fouls by the offense.

It also tracks each team's **fouls to give**, using the last-2-minutes rule, and **timeouts left**.

### Data-quality checks

All pass on the full dataset ([`tests/test_data_quality.py`](tests/test_data_quality.py)):

| Check | Result |
|---|---|
| Points summed from events = box-score final score | **100%** of games |
| Home/away possession counts within 1, every period | 99.992% of periods |
| Fouls-to-give logic agrees with the scorer's penalty (`PN`) markers | 5 disagreements in 470,148 fouls |
| Possession boundaries the parser had to infer | 0.09 per game (0.04% of possessions) |
| Possessions per team per game / points per possession | 99.8 / 1.11 (league norm) |

Quirks in the feed that the reconciliation test caught:
- **The feed's own running score is wrong in ~0.06% of games.** Scores are rebuilt from event points instead.
- **Made free throws are recognized by their `(N PTS)` tag, not by the word "MISS".** Rookie Yves Missi's makes (`Missi Free Throw 1 of 2 (1 PTS)`) matched a `startswith("MISS")` check, and 2016-17 writes some misses as a bare `Free Throw 2 of 2`.
- **Older seasons put team-foul markers on offensive fouls**, which threw off the fouls-to-give count until the marker itself was used.
- **Neutral-site games** (Paris, Mexico City, NBA Cup knockouts) list both teams as `A @ B`.

### Outlier games

The model learns only from games it can trust, and only from conditions that will recur:

| Screen | Games | Why |
|---|---|---|
| Parse quality fails (score doesn't reconcile, > 2 inferred possession boundaries, clock runs backward, fouls-to-give disagrees with the scorer, home/away possessions off by > 1) | 44 (31 in 2017-18, whose feed has ordering errors) | possessions in these games may be wrong |
| 2020 bubble (Orlando, no crowd, no home court) | 171 | not representative of future games |
| **Used for fitting** | **12,597** | |

Within the games used, possessions that start or end at an inferred boundary are skipped. Seasons are weighted by recency (half-life 3 seasons), so the model follows the current game (more threes, the take-foul rule) while borrowing strength from older seasons. 2025-26 is held out for validation; once validated, the model is refit on all ten seasons for use on future games (`data/processed/sim_params_full.json`).

## The simulator (week 2)

State: seconds left (0–120), score margin, possession, and each team's foul to give. At each possession the defense chooses first (intentional foul or defend), then the offense chooses `shoot2`, `shoot3`, `hold2`, `hold3` (run the clock, then shoot) or `run_out` (shot clock off). The opponent always plays the empirical coach policy. Every rate comes from the clutch data:

- make and shooting-foul rates by shot type, game clock, and **tempo**: shots that end a hold come late in the shot clock and go in far less often (2s: 40% vs 54%),
- and-ones, FT% (intentional-foul trips separately), offensive rebounds after missed 2s, 3s and FTs,
- turnover rate by offense margin (a team up 10 lets the shot clock run out),
- **incidental fouls**: when the defense has no foul to give, it still fouls before any shot at an empirical rate by time and margin, for coaches and the agent alike,
- **no shot before the buzzer**: with a few seconds left a team that needs to score often can't get a shot off (62% of possessions that start with under 2 s, 6% with 3 s, under 2% after 5 s, measured on teams tied or down 1 to 3). It applies to every policy, so the agent gets no credit for always getting a shot away,
- possession lengths, time to an intentional foul, and the coach policies, smoothed hierarchically.

[`model.py`](src/clutch/sim/model.py) solves it exactly by backward induction (every event takes at least a second, so one pass from t = 1 to 120 is exact). [`env.py`](src/clutch/sim/env.py) is the same model as a Monte Carlo simulator, and a test checks that the two agree.

### Validation gate: PASS

For every real game, the first possession that starts inside the last 2:00 of the 4th quarter with the score within 6 is replayed in the simulator, with both teams following the coach policy ([results/VALIDATION.md](results/VALIDATION.md)):

| Held-out 2025-26 (432 games) | |
|---|---|
| Actual win rate, team with the ball | 50.2% |
| Simulator | 48.8% (−1.5 pp; gate: within 2) |
| Brier score: simulator / historical lookup | 0.1568 / 0.1572 |
| Margin rows inside the 95% interval | 12 of 13 |

![calibration](results/figures/validation_calibration.png)

The first version failed: it overrated whichever team was ahead by about 2 points. Four fixes, each backed by the data:
1. Held shots got the same make rate as normal shots. Leading teams hold on 39% of possessions, so the leader was too efficient.
2. Non-shooting fouls outside the intentional-foul window (5% of possessions; 9% when the leader has the ball) were dropped, so the leader burned clock it doesn't get in real games.
3. A single turnover rate per side mixed close games with teams up 10 dribbling out the shot clock.
4. The gate used the possession in progress at 2:00. Possessions that straddle a fixed moment skew long and end in poor late-clock shots, so the team with the ball was being treated as fresher than it was.

### The optimal policy

Exact backward induction gives the win probability of every action in every state ([results/POLICY.md](results/POLICY.md)). A few examples, against the same team following the coach policy from that point on:

| Situation | Optimal | Win % optimal / coach |
|---|---|---|
| Up 3, on defense, 10 s | foul | 96.6% / 92.5% (coaches foul 35% of the time) |
| Down 3, ball, 30 s | shoot a 3 at normal pace | 15.3% / 12.1% |
| Down 1, ball, 15 s | shoot a 2 now, don't hold | 45.4% / 37.6% |
| Tied, ball, 20 s | shoot a 2 now | 67.2% vs 65.4% for holding |

![optimal policy](results/figures/optimal_policy.png)

Adding the 2025-26 season to the fit changes none of the 5,253 clear decisions (those where the best action is at least 1 pp better).

### Q-learning

A tabular Q-learning agent learns from simulated games only, never from the model's equations, and is scored against the exact answer ([results/QLEARNING.md](results/QLEARNING.md)). After 10 million episodes (16 minutes):

| | |
|---|---|
| Agreement with the exact policy, clear decisions | 90.4% |
| Mean win probability lost per decision (regret) | 0.14 pp |
| Mean \|Q − Q*\| | 0.0065 |

![Q-learning convergence](results/figures/qlearning_convergence.png)

The decisions it still gets wrong are mostly in close games (84% within 2 points), where each simulated game is nearly a coin flip and the best action's edge is small. The first version used exploring starts with a random state but an ε-greedy first action. Its agreement peaked at 86% and then slid back to 81% once ε hit its floor, because rarely chosen actions stopped being updated. Randomizing the first action as well fixed it. The exact solver produces the whole table in about 0.1 seconds, which is why it is the reference policy for Phase 1 and why the DQN waits for Phase 2's state, which is too rich to enumerate.

## Evaluation against real coaches (week 3)

Every number here is measured inside the simulator, so it is an upper bound on what a real team would gain ([results/EVALUATION.md](results/EVALUATION.md); intervals are 95% bootstrap intervals over games, 100 refits).

**The optimal policy is worth about 1.2 wins per team per season.** One team switches policy at the first close state inside 2:00 while its opponent keeps playing like real coaches. 35% of regular-season games reach that state.

| Policy | Win % in games close at 2:00 | Wins per team per 82 games, vs real coaches |
|---|---|---|
| Optimal | 54.3% | +1.23 (1.17 to 1.31) |
| Real coaches | 50.0% | reference |
| Always shoot 2 right away | 51.5% | +0.44 (0.32 to 0.55) |
| Never foul | 50.3% | +0.08 (0.06 to 0.09) |
| Always shoot 3 right away | 46.3% | −1.06 (−1.26 to −0.81) |
| Always foul when trailing | 45.7% | −1.24 (−1.32 to −1.16) |
| Random | 37.6% | −3.55 (−3.77 to −3.40) |

**Where the wins go.** Scoring every real clutch decision against the optimal action gives the same answer a second way: 1.11 wins lost per team per season (1.06 to 1.18), two thirds of it with the ball. The costliest habits:

- **Not fouling when up 3 in the last 12 seconds.** Coaches foul 24% of the time; the model says always. That costs 0.12 wins per team per season, the largest single leak.
- **Shooting 3s when down 1 late.** Coaches take a 3 on 29% of those possessions; a 2 wins the game just the same and goes in far more often (0.11 wins).
- **Holding for the last shot when tied with 13 to 60 seconds left.** The model prefers shooting now (when ahead it is closer to a toss-up). Part of that is selection bias: held possessions end in late, contested shots (see the caveats).

**Correction (December 2026).** This list used to include fouling when down 1 or 2 with 13 to 24 seconds left. That was wrong: with the shot clock off, a team that does not foul lets the leader run out the clock. The model rated defending higher because the teams that "defended" in the data mostly got a steal or an early shot before they could foul. When neither came within 8 seconds, teams down 1 to 3 won 0 of 24. The dashboard and the coach ranking correct for this. The simulators and the network are not refit yet, so the numbers in this README and in the reports still include it: without it, the 1.11 wins lost would be about 0.99, and the best policy's gain per close game about 3.9 points instead of 4.3.

![where wins are lost](results/figures/regret_map.png)

**Warriors case study (2023-24 to 2025-26).** Shrunk toward the league, the Warriors' rates were close to average except offensive rebounding (31.3% against 29.9%). Their optimal policy barely moves: it differs from the league's in under 1% of the states they faced. It does not shift toward 3s (34% of their clutch shot decisions, against 33% with league rates), while the Warriors actually took a 3 on 47% of them, more than the rest of the league (42%). Their real decisions cost 1.19 wins per 82 games (0.90 to 1.59), against a league average of 1.06; the intervals overlap.

![Warriors policy shift](results/figures/gsw_policy_shift.png)

**Dashboard, by team.** One page of [`app/dashboard.py`](app/dashboard.py) (Streamlit) takes a game state (seconds, margin, possession, fouls to give) and either the league average or any of the 30 teams, picked from a menu of conferences and divisions. The other teams get what the Warriors got in the case study: their own shooting, free throws and offensive rebounding from 2023-24 to 2025-26, and their own clutch decisions ([`eval/teams.py`](src/clutch/eval/teams.py)). It shows the best action, every action's win probability with its bootstrap band and the share of refits that agree, and what real coaches, and that team, did in similar states. It reads precomputed tables in `app/data/`, so it needs no database and answers instantly. It is packaged for Azure Container Apps ([`app/Dockerfile`](app/Dockerfile), [`infra/dashboard.bicep`](infra/dashboard.bicep), setup in [infra/README.md](infra/README.md#dashboard-week-3)).

**Caveats.** The gains assume the simulator is right, and the policy is optimal for the simulator. Make rates come from the shots teams chose to take, which favors 3s and quick shots where the model recommends them. Team rates are shrunk, so team policies are conservative. Shooter, matchup, play call and court position are not modeled; a last-second heave is a 3 by necessity.

## Phase 2: who is on the floor (weeks 4 to 7)

Phase 1 plays every game with average players. Phase 2 puts the ten players on the floor into the model.

**Outcome models (week 4).** Seven small models predict who shoots and from where, whether it goes in, fouls, rebounds, turnovers and free throws, from ratings that use only earlier games. All 7 beat the league average on held-out 2025-26 games, 5 of them clearly ([results/OUTCOME_MODELS.md](results/OUTCOME_MODELS.md)). Lineups are rebuilt from substitutions and match the official rotations in 98% of possessions checked.

**Simulator v2 (week 5).** Adds real lineups, shot locations, timeouts and a choice of whom to foul. It passes the same gate as v1 (−1.4 pp on 432 held-out games) and gives the same answers as v1 when all ten players are average ([results/VALIDATION_V2.md](results/VALIDATION_V2.md)). It is also a Gymnasium environment with action masking.

**DQN (week 6).** A Double DQN with dueling heads and prioritized replay, in plain PyTorch, takes the situation and both lineups. The exact solution of any one matchup is its answer key, never its teacher ([results/DQN.md](results/DQN.md)).

| Validation ladder, three seeds | |
|---|---|
| With average players, agrees with the exact policy (target 95%) | ✅ 97 to 98% |
| Fouls their weakest free-throw shooter in particular | ✅ |
| Takes more 3s when down 3 with a better shooter | ❌ hardly reacts to who is shooting |
| Flags unusual lineups, and is less accurate on them | ✅ |

"Agrees" means within 0.25 points of win probability of the best action. On 24 games it never saw, it gets 99% of the clear decisions right (those where the best action leads by a point or more).

### How much do player-level details add? (week 7)

| Policy | Win % in games close at 2:00 | Wins per team per 82 games, vs real coaches |
|---|---|---|
| Real coaches | 50.0% | reference |
| Phase 1 policy (tabular, v1 simulator) | 52.7% | +0.77 (0.74 to 0.81) |
| Also calls its own timeouts | 53.2% | +0.92 (0.89 to 0.96) |
| Also picks the spot, the star, and whom to foul | 54.4% | +1.25 (1.20 to 1.30) |
| DQN (sees both lineups) | 54.0% | +1.16 (1.11 to 1.22) |
| Exact optimum for each pair of lineups | 54.4% | +1.27 (1.21 to 1.32) |

- **More choices are worth 0.48 wins per team per season** on top of Phase 1: 0.33 from choosing the spot (often the rim rather than just "a 2"), the star and whom to foul, 0.10 from timeouts, and the rest from solving in the better simulator.
- **Phase 1 was too optimistic about itself.** Its policy is worth 0.77 wins here, against 1.22 in its own simulator on the same games. The likely reason is that a team now has to spend time finding the shot it asks for.
- **Knowing which ten players are on the floor adds 0.02.** Clock and score decide the end of a game far more than who is on the floor does, at least in what this model can see.
- **The DQN** is worth 0.39 wins more than the Phase 1 policy, but 0.09 less than the best fixed policy that ignores the lineups. What it offers is one network that answers instantly for any two lineups.
- **Foul up 3? With 15 seconds or less, always:** it was better for all 600 real lineup pairs tested. **With about 24 seconds left, it depends on who you'd send to the line:** 76% of lineups should foul when the weakest free-throw shooter is under 55%, and 16% when that player makes 70% or more.

![foul up 3](results/figures/foul_up3_by_shooter.png)

These gains are upper bounds, like those of Phase 1. The largest assumption is how fast a team finds the shot it wants: if hunting for one were no faster than normal offense, the best policy would gain 3.8 points of win probability instead of 4.4 ([results/EVALUATION_V2.md](results/EVALUATION_V2.md)).

### Zone defense

Public play-by-play does not say when a team plays zone. Of the three options in PLAN.md §7.5 this project uses the third, zone as a scenario to vary: labeled possessions (Synergy) are paid, and team-level zone rates would say nothing about the possession at hand. Down 2 with 10 seconds left it changes the answer: a 2 is 1.2 points better against a normal defense, and a 3 is 0.7 points better against a zone that gives up 20% more looks from three.

### Teams and coaches in the last two minutes

Two dashboard pages show what teams really do in these situations, for any range of seasons including the one being played:

- **Team report:** the record in close games against what the score, clock and ball at 2:00 predict, points per possession, what the team chooses in six typical spots next to everyone else and the model, how often it is right, and its ten costliest decisions, with a switch for the playoffs only.
- **Coach rankings:** every head coach since 2016-17, ranked by wins per 82 games from better or worse decisions than that season's average coach would make in the same situations.

**Read the ranking with care.** Over a career the difference between coaches is real but small: 0.2 wins per season between first and last, while every team gives up about 1. Most coaches cannot be told apart, and one season says almost nothing, so scores are pulled toward average and shown with their range. The ranking, the checks and the caveats are in [results/COACHES.md](results/COACHES.md). The code is [`eval/coaches.py`](src/clutch/eval/coaches.py) and [`app/coaching.py`](app/coaching.py).

### Live games

The dashboard's *Live games* page follows the games being played. When one is in the clutch (2:00 or less left in the 4th quarter or overtime, score within 6), it opens by itself and shows, every 3 seconds, the best choice for both teams or for the one you follow: each option's win probability, what to do as the clock runs, the win probability so far, and the advice at every play. Any finished game can be replayed the same way.

It reads ESPN's public scoreboard and play-by-play ([`app/live.py`](app/live.py)) and works out who has the ball, fouls to give, timeouts and the ten players on the floor. Checked on 56 finished games against the possessions parsed from stats.nba.com, the ball, score and clock agree in 521 of 530 states, fouls to give in all of those, and lineups in 580 of 583. The feed is unofficial and runs behind the arena. In the last 5 seconds the network is too optimistic about a team that trails by a point or two and has the ball, and the page says so.

### Dashboard, by lineup

The first page of the dashboard: pick two teams and the five players on each side, and the recommendation follows at once. The player menus list each team's current roster, with injured players marked. It warns when a lineup is unlike the ones the network was trained on, and when the best options are too close to call.

## Quickstart

```bash
python -m venv .venv && .venv/Scripts/activate      # (source .venv/bin/activate on macOS/Linux)
pip install -e ".[dev]"
docker compose up -d                                 # local Postgres 16 (or point DATABASE_URL at Azure)

python -m clutch.ingest backfill    # ~3 h for 10 seasons; resumable, skips cached games
python -m clutch.parse              # ~10 min
python -m clutch.db load            # ~4 min local, ~15 min to Azure B1ms
python -m clutch.db summary

python -m clutch.sim.params         # fit the simulator (2025-26 held out)
python -m clutch.eval.validate      # validation gate → results/VALIDATION.md
python -m clutch.eval.policy        # optimal policy → results/POLICY.md
python -m clutch.agents             # Q-learning vs. the exact solution → results/QLEARNING.md
python -m clutch.sim.params --include-holdout --out data/processed/sim_params_full.json   # for future games
python -m clutch.eval.compare       # policy comparison + bootstrap → results/EVALUATION.md, app/data/ (~15 min)
python -m clutch.eval.teams         # the dashboard's tables for all 30 teams (~7 min)
pytest -q

pip install -e ".[dashboard]"
streamlit run app/dashboard.py      # http://localhost:8501
```

Phase 2 needs no database, only the parquet files `clutch.parse` writes (on Linux, add `--extra-index-url https://download.pytorch.org/whl/cpu` for the small CPU build of PyTorch):

```bash
pip install -e ".[dev,rl,dashboard]"
python -m clutch.features.lineups build                 # who is on the floor, from substitutions
python -m clutch.features.segments                      # possessions split at every shot, foul and timeout
python -m clutch.features.players                       # player and team ratings as of every game
python -m clutch.features.outcomes                      # outcome models → results/OUTCOME_MODELS.md
python -m clutch.features.outcomes --include-holdout    # the same, refit on all ten seasons
python -m clutch.sim.params2                            # simulator v2 (2025-26 held out)
python -m clutch.sim.params2 --include-holdout          # simulator v2 for future games
python -m clutch.eval.validate2                         # validation gate → results/VALIDATION_V2.md (~4 min)

python -m clutch.agents.dqn key                         # exact answers to grade the network with
python -m clutch.agents.dqn sweep                       # settings, one change at a time
python -m clutch.agents.dqn train --name dqn            # train the network
python -m clutch.agents.sb3_baseline                    # Stable-Baselines3 sanity check
python -m clutch.eval.ladder                            # validation ladder → results/DQN.md
python -m clutch.eval.compare2 run                      # DQN vs Phase 1 vs coaches (~10 min)
python -m clutch.eval.compare2 sensitivity              # zone defense, how fast a shot can be found
python -m clutch.eval.compare2 report                   # → results/EVALUATION_V2.md
python -m clutch.eval.bundle                            # network and ratings → app/data/
python -m clutch.eval.coaches build                     # team report and coach rankings → app/data/ (seconds)
python -m clutch.eval.coaches report                    # → results/COACHES.md
```

To use **Azure** (Blob Storage plus PostgreSQL Flexible Server, defined in Bicep), see [infra/README.md](infra/README.md).

### Keeping the dashboard current

```bash
python -m clutch.update             # about a minute on a normal day; then reload the page
```

This brings player ratings, rosters and injuries up to today, so the lineup page lists the players each team has now, with trades and injuries included. It also adds the newest games to the team report and the coach rankings:

| What | Source |
|---|---|
| This season's games, play-by-play, minutes and rosters | stats.nba.com, through `nba_api` |
| Head coaches, checked every few days | stats.nba.com. A new one is counted from the day it is noticed; past changes are in [`coaches.csv`](src/clutch/features/coaches.csv) |
| Injuries (Out, Day-To-Day) | ESPN's public JSON feed. It is unofficial, so if it is down the update goes on without it and the page says so |

- **Only the ratings move.** The simulator, the outcome models and the network stay fit on completed seasons, and this season's games are stored in separate files, so every validation number can still be reproduced. When the season ends, move `CURRENT_SEASON` into `SEASONS` in [`config.py`](src/clutch/config.py) and refit.
- Ratings carry on the same decayed counts as before: each new game counts in full and old ones fade. A test checks that this equals recomputing them from the first season.
- Players listed as Out can still be picked, but a team's starting five skips them. A rostered player who has not played an NBA game yet has no rating and is not listed.
- Basketball-Reference was the other candidate. It has no API, and its [bot policy](https://www.sports-reference.com/bot-traffic.html) limits automated requests, so it is not used.
- Run it from your own computer: stats.nba.com often blocks requests from cloud servers. For the deployed dashboard, run it locally and then rebuild the image.

## Decision labels and the audit

Each clutch possession is labeled with the defense's choice (`foul_trailing`, `foul_up3`, `defend`) and the offense's choice (`shoot2`, `shoot3`, `hold`, `run_out_clock`, `turnover`, `other`). The heuristics are documented in [`sql/02_staging.sql`](sql/02_staging.sql). `python -m clutch.audit sample` drew a stratified sample of 135 possessions from all ten seasons, with their play-by-play text, into [`audit/label_audit.csv`](audit/label_audit.csv), and every one was labeled by hand. `python -m clutch.audit score` compares the hand labels with the labeler.

The first labeler fell short on one class: only 57% of its `hold` labels were right, because short possessions that ended in a forced late shot were counted as holds. The notes in the audit also pointed to missed take fouls, fouls on the inbound, and penalty fouls followed by an offensive rebound. Labeler v2 fixes these:

| Label | Precision v1 | Precision v2 |
|---|---|---|
| foul_trailing | 97% | 97% (34/35) |
| foul_up3 | 100% | 100% (21/21) |
| shoot2 | 100% | 100% |
| shoot3 | 100% | 100% (27/27) |
| hold | 57% | 100% (16/16) |
| other | 100% | 100% (13/13) |

v2 was tuned on the same sample, so its precision is optimistic; a fresh sample would confirm it: `python -m clutch.audit sample --seed 11 --path audit/label_audit_2.csv`, label it, then `python -m clutch.audit score --path audit/label_audit_2.csv`. `python -m clutch.audit refresh` rewrites the predicted columns with the current labeler and keeps the original ones as `*_at_sampling`.

## Repo layout

```
src/clutch/ingest/   nba_api download + cache, Azure Blob upload
src/clutch/parse/    event normalization, possession state machine
src/clutch/db.py     Postgres loader (COPY) + SQL runner
src/clutch/features/ lineups, possession segments, player and team ratings, outcome models (Phase 2),
                     decision labels without the database, who coached when
src/clutch/sim/      parameter fitting, exact solver, Monte Carlo simulator; v2 with real lineups
                     (params2, matchup, model2, vec_env) and its Gymnasium environment (gym_env)
src/clutch/agents/   tabular Q-learning, DQN, Stable-Baselines3 baseline
src/clutch/eval/     validation gates, optimal-policy report, policy comparisons, decision regrets,
                     team-specific rates (Warriors case study, all 30 teams), the DQN's validation ladder,
                     decision scores of teams and coaches
src/clutch/audit.py  label audit
src/clutch/update.py this season's games, rosters and injuries for the dashboard
app/                 Streamlit dashboard: by lineup, live games, by team, team report, coach rankings (reads
                     only app/data/, and ESPN's feed for live games), Dockerfile
sql/                 schema, staging views, marts
results/             reports and figures (RESULTS.md is the summary)
infra/               Azure Bicep (data platform, dashboard hosting, Azure ML), training and sweep jobs, setup guide
tests/               unit tests (synthetic games and parameters, dashboard) + data-quality tests
```
