# NBA Clutch Strategy RL Agent

An RL agent that learns what to do in the last 2 minutes of close NBA games (shoot a 2 or a 3, foul on purpose, or hold for the last shot), then checks real coaches' decisions against it.

A "clutch" situation here is the last 2:00 of the 4th quarter or overtime with the score within 6 points. See [PLAN.md](PLAN.md) for the full roadmap: data, simulator, value iteration and Q-learning, evaluation, a Streamlit dashboard, then a Deep Q-Network on Azure ML.

**Status:** weeks 1 (data) and 2 (simulator and agents) are done. The simulator passes its validation gate on a held-out season. Week 3 (evaluation against coaches) is next.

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
- possession lengths, time to an intentional foul, and the coach policies, smoothed hierarchically.

[`model.py`](src/clutch/sim/model.py) solves it exactly by backward induction (every event takes at least a second, so one pass from t = 1 to 120 is exact). [`env.py`](src/clutch/sim/env.py) is the same model as a Monte Carlo simulator, and a test checks that the two agree.

### Validation gate: PASS

For every real game, the first possession that starts inside the last 2:00 of the 4th quarter with the score within 6 is replayed in the simulator, with both teams following the coach policy ([results/VALIDATION.md](results/VALIDATION.md)):

| Held-out 2025-26 (432 games) | |
|---|---|
| Actual win rate, team with the ball | 50.2% |
| Simulator | 48.7% (−1.5 pp; gate: within 2) |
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
| Up 3, on defense, 10 s | foul | 96.4% / 92.7% (coaches foul 32% of the time) |
| Down 3, ball, 30 s | shoot a 3 at normal pace | 15.4% / 11.4% |
| Down 1, ball, 15 s | shoot a 2 now, don't hold | 48.4% / 37.6% |
| Tied, ball, 20 s | shoot a 2 now; holding is a near-tie | 68.7% vs 68.2% for holding |

![optimal policy](results/figures/optimal_policy.png)

Adding the 2025-26 season to the fit changes none of the 5,263 clear decisions (those where the best action is at least 1 pp better).

### Q-learning

A tabular Q-learning agent learns from simulated games only, never from the model's equations, and is scored against the exact answer ([results/QLEARNING.md](results/QLEARNING.md)). After 10 million episodes (23 minutes):

| | |
|---|---|
| Agreement with the exact policy, clear decisions | 89.2% |
| Mean win probability lost per decision (regret) | 0.15 pp |
| Mean \|Q − Q*\| | 0.0065 |

![Q-learning convergence](results/figures/qlearning_convergence.png)

The decisions it still gets wrong are mostly in close games (88% within 2 points), where each simulated game is nearly a coin flip and the best action's edge is small. The first version used exploring starts with a random state but an ε-greedy first action. Its agreement peaked at 86% and then slid back to 81% once ε hit its floor, because rarely chosen actions stopped being updated. Randomizing the first action as well fixed it. The exact solver produces the whole table in 0.3 seconds, which is why it is the reference policy for Phase 1 and why the DQN waits for Phase 2's state, which is too rich to enumerate.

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
pytest -q
```

To use **Azure** (Blob Storage plus PostgreSQL Flexible Server, defined in Bicep), see [infra/README.md](infra/README.md).

## Decision labels and the audit

Each clutch possession is labeled with the defense's choice (`foul_trailing`, `foul_up3`, `defend`) and the offense's choice (`shoot2`, `shoot3`, `hold`, `run_out_clock`, `turnover`, `other`). The heuristics are documented in [`sql/02_staging.sql`](sql/02_staging.sql). To check them, `python -m clutch.audit sample` draws a stratified sample of 135 possessions from all ten seasons, with their play-by-play text, into [`audit/label_audit.csv`](audit/label_audit.csv). Once it's hand-labeled, `python -m clutch.audit score` reports precision. The target is at least 90%, before the week-3 comparison with coaches.

## Repo layout

```
src/clutch/ingest/   nba_api download + cache, Azure Blob upload
src/clutch/parse/    event normalization, possession state machine
src/clutch/db.py     Postgres loader (COPY) + SQL runner
src/clutch/sim/      parameter fitting, exact solver, Monte Carlo simulator
src/clutch/agents/   tabular Q-learning
src/clutch/eval/     validation gate, optimal-policy report
src/clutch/audit.py  label audit
sql/                 schema, staging views, marts
results/             reports and figures
infra/               Azure Bicep + setup guide
tests/               unit tests (synthetic games and parameters) + data-quality tests
```
