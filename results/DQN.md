# The DQN (week 6)

One network that takes the game situation and both lineups, and returns the win probability of every action. Double DQN, dueling heads, prioritized replay and action masking, written in PyTorch ([dqn.py](../src/clutch/agents/dqn.py)). It learns from simulated games only. With the lineups fixed, the game is small enough to solve exactly, so the exact answers are used to grade it, never to train it.

**Why a network, if the exact answer exists?** Solving one pair of lineups takes a few seconds on a laptop. The network covers every pair at once and answers instantly, with no solver, which is what lets the dashboard react to each change of player.

## The validation ladder

| Step | Result |
|---|---|
| 1. With league-average players it agrees with the exact solution in ≥ 95% of states, error < 1 pp | ✅ 97.9% to 98.1%, error 0.32 to 0.36 pp |
| 2a. Up 3 late, it fouls their worst free-throw shooter in particular | ❌ waits for him in 0% of those states (exact answer: 23%); with 9 seconds or less it fouls in 73% to 88% of the states where the exact answer does |
| 2b. Down 3, a better 3-point shooter makes it value the 3 more | ❌ by -0.01 to +0.27 pp; the exact answer moves by +0.73 pp |
| 3. Unusual lineups are flagged, and it is less accurate on them | ✅ |

"Agrees" means its choice is within 0.25 points of win probability of the best one. Many states have several choices that are equal for practical purposes, so the share with exactly the same action is lower (next table). A "clear" decision is one where the best action leads by at least 1 point.

## 1. Against the exact solution

The real matchups come from 24 games of 2025-26 that were not trained on and not used to choose any setting.

| Seed | Matchups | Same action | Within 0.25 pp of the best | Clear decisions right | Win probability lost per decision | Win-probability error, mean / 99th percentile |
|---|---|---|---|---|---|---|
| 0 | league-average players | 83.6% | 98.1% | 99.6% | 0.016 pp | 0.36 / 1.54 pp |
| 0 | 24 unseen real matchups | 77.8% | 95.6% | 99.4% | 0.034 pp | 0.55 / 2.98 pp |
| 1 | league-average players | 82.9% | 98.0% | 99.4% | 0.017 pp | 0.32 / 1.62 pp |
| 1 | 24 unseen real matchups | 78.6% | 96.5% | 99.1% | 0.029 pp | 0.51 / 2.70 pp |
| 2 | league-average players | 83.5% | 97.9% | 99.5% | 0.019 pp | 0.36 / 1.58 pp |
| 2 | 24 unseen real matchups | 78.6% | 95.5% | 99.2% | 0.035 pp | 0.48 / 2.64 pp |

Seed 0 is the one in the dashboard, chosen before any results.

![learning curves](figures/dqn_learning.png)

## 2. Known edge cases

**Their weak free-throw shooter.** We are defending with no foul to give, all seconds and timeouts:

| Opponent's lineup | Up 3, last 24 s: fouls him (DQN / exact) | Behind, last 40 s: fouls him (DQN / exact) | Up 3, 10 s: fouling him beats defending by (exact) |
|---|---|---|---|
| typical five | 0% / 23% | 73% / 74% | +0.1 pp |
| with Oso Ighodaro (53% FT) | 0% / 23% | 75% / 77% | +0.2 pp |
| with the same player at 45% FT | 0% / 23% | 75% / 78% | +0.2 pp |

Up 3, the exact answer fouls at once with a few seconds left and, with a little more time, waits for their worst free-throw shooter: the defense gives the offense up to 8 seconds to get him the ball, then fouls whoever has it. The network never waits for him; when it fouls, it fouls whoever has the ball. Against the typical five its choices up 3 cost 0.08 points of win probability per state from 3 to 24 seconds for seed 0, and 0.06 and 0.07 for seeds 1 and 2. The costliest single state loses 1.4 points, with 9 seconds left, and most of the cost comes when the offense has no timeouts left. The training game agrees with the exact solver in these states ([tests/test_sim2.py](../tests/test_sim2.py)), so the gap is the network's.

**Our shooter, down 3.** 5 to 60 seconds left. The first two changes touch only the star's 3-point percentages; the last two swap in a real player with all his other skills.

| Our lineup | Best 3 minus best 2, points of win probability: exact | seed 0 | seed 1 | seed 2 | How often a 3 is best: exact | seed 0 | seed 1 | seed 2 |
|---|---|---|---|---|---|---|---|---|
| typical five | +1.87 | +1.84 | +2.03 | +2.22 | 100% | 99% | 95% | 97% |
| same five, star shoots 3s worse by 5 points | +1.52 | +1.84 | +1.93 | +2.18 | 100% | 99% | 87% | 99% |
| same five, star shoots 3s better by 5 points | +2.25 | +1.82 | +2.21 | +2.32 | 100% | 99% | 100% | 97% |
| star is Jamal Murray (39% above the break) | +2.03 | +1.91 | +2.00 | +2.46 | 100% | 99% | 90% | 100% |
| star is Alperen Sengun (31% above the break) | +1.61 | +2.00 | +2.08 | +2.35 | 100% | 100% | 98% | 100% |

**This is the network's other weak spot.** It knows how good a 3 is in general, but hardly reacts to who takes it. The likely reason is noise: it learns from wins and losses, and a star who shoots 5 points better is worth less than one point of win probability here, which takes a huge number of games to notice. When we are down 3, read the dashboard's 3-or-2 advice as the answer for that score and clock, not as a judgment of the shooter.

One fix was tried. The first version was given the margin and the clock as separate inputs and blurred neighboring situations together, so the first layer now also sees every clock input separately for each margin and side of the ball. Down 3 in the last minute, when 3 or 2 matters by more than half a point, the network went from right 75% of the time to 84% (mean of three seeds, on the matchups used to choose settings). It did not make the network notice the shooter, and it left the overall loss about the same (0.033 points per decision before, 0.032 after). Those runs used the earlier version of the simulator (before the fixes of December 2026: the chase, rebound time, the foul against the shot) and were not repeated.

## 3. Lineups unlike the training data

A lineup is flagged when it is further from the training lineups than 99% of them are. The dashboard then shows a warning.

| Lineups | Matchups | Flagged | Win probability lost per decision | Win-probability error |
|---|---|---|---|---|
| Real, unseen games | 24 | 1 | 0.035 pp | 0.56 pp |
| Invented, not flagged | 28 | 0 | 0.040 pp | 0.54 pp |
| Invented, flagged | 4 | 4 | 0.058 pp | 0.93 pp |

## Settings

One change at a time from a base (10 million decisions each, one seed), graded on 24 other unseen matchups. The final settings are `lr 3e-3` and `tau 0.15`, now with 40 million decisions. The sweep ran on the earlier version of the simulator, before the fixes of December 2026, and was not repeated. Differences of a few hundredths are within the spread between seeds. Plain replay did at least as well as prioritized replay here; prioritized stayed because it was the planned design, not because it won.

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

**Sanity check.** Stable-Baselines3's own DQN on the same environment and grading: 3.0M decisions, 9 min: clear decisions 53.4%, lost 0.435 pp, error 2.23 pp. It learns the same game but gets less out of it: it has no action masking, dueling head or prioritized replay, and it is trained on fewer decisions because it runs about half as fast.

The sweep ran on a laptop. The same command runs as an Azure ML job ([infra/README.md](../infra/README.md)); that part is written and checked offline but has not been run in the cloud.
