# The DQN (week 6)

One network that takes the game situation and both lineups, and returns the win probability of every action. Double DQN, dueling heads, prioritized replay and action masking, written in PyTorch ([dqn.py](../src/clutch/agents/dqn.py)). It learns from simulated games only. With the lineups fixed, the game is small enough to solve exactly, so the exact answers are used to grade it, never to train it.

**Why a network, if the exact answer exists?** Solving one pair of lineups takes about 1.4 seconds. The network covers every pair at once and answers instantly, with no solver, which is what lets the dashboard react to each change of player.

## The validation ladder

| Step | Result |
|---|---|
| 1. With league-average players it agrees with the exact solution in ≥ 95% of states, error < 1 pp | ✅ 96.7% to 98.2%, error 0.29 to 0.37 pp |
| 2a. Up 3 late, it fouls their worst free-throw shooter in particular | ✅ in 87% to 94% of those states |
| 2b. Down 3, a better 3-point shooter makes it value the 3 more | ❌ by -0.10 to +0.37 pp; the exact answer moves by +0.83 pp |
| 3. Unusual lineups are flagged, and it is less accurate on them | ✅ |

"Agrees" means its choice is within 0.25 points of win probability of the best one. Many states have several choices that are equal for practical purposes, so the share with exactly the same action is lower (next table). A "clear" decision is one where the best action leads by at least 1 point.

## 1. Against the exact solution

The real matchups come from 24 games of 2025-26 that were not trained on and not used to choose any setting.

| Seed | Matchups | Same action | Within 0.25 pp of the best | Clear decisions right | Win probability lost per decision | Win-probability error, mean / 99th percentile |
|---|---|---|---|---|---|---|
| 0 | league-average players | 79.0% | 98.2% | 99.6% | 0.017 pp | 0.29 / 1.56 pp |
| 0 | 24 unseen real matchups | 76.6% | 97.0% | 99.4% | 0.026 pp | 0.62 / 3.63 pp |
| 1 | league-average players | 78.5% | 97.2% | 99.0% | 0.027 pp | 0.34 / 1.79 pp |
| 1 | 24 unseen real matchups | 75.4% | 96.0% | 99.0% | 0.034 pp | 0.60 / 3.49 pp |
| 2 | league-average players | 78.6% | 96.7% | 99.8% | 0.026 pp | 0.37 / 2.06 pp |
| 2 | 24 unseen real matchups | 78.0% | 95.8% | 99.5% | 0.033 pp | 0.59 / 3.35 pp |

Seed 0 is the one in the dashboard, chosen before any results.

![learning curves](figures/dqn_learning.png)

## 2. Known edge cases

**Their weak free-throw shooter.** We are defending with no foul to give, all seconds and timeouts:

| Opponent's lineup | Up 3, last 24 s: fouls him (DQN / exact) | Behind, last 40 s: fouls him (DQN / exact) | Up 3, 10 s: fouling him beats defending by (exact) |
|---|---|---|---|
| typical five | 89% / 98% | 0% / 0% | +1.2 pp |
| with Oso Ighodaro (53% FT) | 89% / 99% | 0% / 0% | +1.3 pp |
| with the same player at 45% FT | 89% / 100% | 0% / 0% | +1.3 pp |

**Our shooter, down 3.** 5 to 60 seconds left. The first two changes touch only the star's 3-point percentages; the last two swap in a real player with all his other skills.

| Our lineup | Best 3 minus best 2, points of win probability: exact | seed 0 | seed 1 | seed 2 | How often a 3 is best: exact | seed 0 | seed 1 | seed 2 |
|---|---|---|---|---|---|---|---|---|
| typical five | +1.75 | +2.09 | +2.08 | +1.85 | 62% | 65% | 46% | 60% |
| same five, star shoots 3s worse by 5 points | +1.35 | +1.87 | +2.15 | +1.76 | 40% | 56% | 48% | 57% |
| same five, star shoots 3s better by 5 points | +2.19 | +2.24 | +2.05 | +2.02 | 86% | 68% | 45% | 63% |
| star is Jamal Murray (39% above the break) | +1.92 | +2.26 | +1.98 | +2.13 | 73% | 71% | 41% | 66% |
| star is Alperen Sengun (31% above the break) | +1.44 | +1.77 | +1.94 | +2.11 | 43% | 47% | 47% | 87% |

**This is the network's weak spot.** It knows how good a 3 is in general, but hardly reacts to who takes it. The likely reason is noise: it learns from wins and losses, and a star who shoots 5 points better is worth less than one point of win probability here, which takes a huge number of games to notice. When we are down 3, read the dashboard's 3-or-2 advice as the answer for that score and clock, not as a judgment of the shooter.

One fix was tried. The first version was given the margin and the clock as separate inputs and blurred neighboring situations together, so the first layer now also sees every clock input separately for each margin and side of the ball. Down 3 in the last minute, when 3 or 2 matters by more than half a point, the network went from right 75% of the time to 84% (mean of three seeds, on the matchups used to choose settings). It did not make the network notice the shooter, and it left the overall loss about the same (0.033 points per decision before, 0.032 after).

## 3. Lineups unlike the training data

A lineup is flagged when it is further from the training lineups than 99% of them are. The dashboard then shows a warning.

| Lineups | Matchups | Flagged | Win probability lost per decision | Win-probability error |
|---|---|---|---|---|
| Real, unseen games | 24 | 1 | 0.026 pp | 0.62 pp |
| Invented, not flagged | 28 | 0 | 0.027 pp | 0.60 pp |
| Invented, flagged | 4 | 4 | 0.046 pp | 1.43 pp |

## Settings

One change at a time from a base (10 million decisions each, one seed), graded on 24 other unseen matchups. The final settings are `lr 3e-3` and `tau 0.15` with 20 million decisions. Differences of a few hundredths are within the spread between seeds. Plain replay did at least as well as prioritized replay here; prioritized stayed because it was the planned design, not because it won.

| Setting | Clear decisions right | Win probability lost per decision | Error |
|---|---|---|---|
| lr 3e-3 | 98.9% | 0.049 pp | 0.90 pp |
| uniform replay | 98.8% | 0.066 pp | 1.03 pp |
| tau 0.15 | 98.0% | 0.070 pp | 1.12 pp |
| no dueling | 97.1% | 0.073 pp | 1.15 pp |
| no double | 96.9% | 0.074 pp | 1.14 pp |
| hidden 128 | 97.8% | 0.082 pp | 1.09 pp |
| base | 96.3% | 0.084 pp | 1.12 pp |
| tau 0.01 | 91.1% | 0.160 pp | 2.30 pp |
| lr 3e-4 | 90.9% | 0.169 pp | 1.61 pp |

**Sanity check.** Stable-Baselines3's own DQN on the same environment and grading: 3.0M decisions, 107 min: clear decisions 69.2%, lost 0.327 pp, error 2.79 pp. It learns the same game but gets less out of it: it has no action masking, dueling head or prioritized replay, and it is trained on fewer decisions because it runs far slower.

The sweep ran on a laptop. The same command runs as an Azure ML job ([infra/README.md](../infra/README.md)); that part is written and checked offline but has not been run in the cloud.
