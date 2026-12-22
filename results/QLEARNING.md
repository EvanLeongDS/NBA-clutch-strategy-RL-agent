# Q-learning vs. the exact solution

A tabular Q-learning agent plays simulated end-of-game situations against the empirical coach policy. It never sees the model's equations, only sampled outcomes. Its greedy policy and values are compared with the exact backward-induction answer for every state with 1–120 seconds left and the margin within 6.

- Episodes: 10,000,000 (16.2 minutes, seed 0)
- Exploring starts: random time (1–120 s), margin (−8..8), possession, fouls to give, and a random first action
- ε-greedy, ε from 1.0 to 0.05 over the first 80% of episodes; step size 1/N^0.6

| Metric | Final |
|---|---|
| Policy agreement, clear decisions (best action ≥ 1 pp better) | 90.4% |
| Policy agreement, all decisions | 78.6% |
| Share of decisions that are clear | 42.5% |
| Mean regret of the greedy action | 0.0014 |
| Worst-case regret of the greedy action | 0.066 |
| Mean \|V − V*\| | 0.0056 |
| Mean \|Q − Q*\| | 0.0065 |
| 99th percentile \|Q − Q*\| | 0.043 |
| Max \|Q − Q*\| | 0.114 |

Regret is the win probability lost by taking Q-learning's choice once and then playing optimally, so it measures how much the remaining errors matter.

![convergence](figures/qlearning_convergence.png)

## Where it is still wrong

Agreement on clear decisions, by how often the agent visited the state:

| Visits | States | Agreement |
|---|---|---|
| never | 0 | – |
| 1-99 | 0 | – |
| 100-999 | 613 | 84.0% |
| 1k-10k | 4,371 | 90.6% |
| 10k+ | 324 | 99.4% |

![visits](figures/qlearning_visits.png)

509 of 5,308 clear decisions are still wrong. 84% of them are in close games (margin within 2), where the outcome is nearest a coin flip (mean win probability 0.56), so each simulated game is the noisiest possible sample. They are also closer calls: the best action's edge is a median 1.4 pp, against 2.4 pp for the decisions it gets right. Agreement rises with visits, so more episodes keep helping, slowly.

The exact solver computes the whole table in 0.12 seconds; Q-learning needed 16 minutes of simulated games to get within this distance of it. With a model this small, solving it exactly is the right tool, and it is the reference policy for Phase 1. Phase 2's richer state (players, lineups, shot locations) cannot be enumerated, and that is where a learned value function is needed.

## Learning curve

| Episodes | Agreement (clear) | Agreement (all) | Mean regret | Mean \|Q − Q*\| | Max \|Q − Q*\| |
|---|---|---|---|---|---|
| 10,000 | 0.712 | 0.555 | 0.0061 | 0.2883 | 0.920 |
| 15,849 | 0.620 | 0.505 | 0.0073 | 0.2675 | 0.920 |
| 25,119 | 0.525 | 0.442 | 0.0088 | 0.2450 | 0.878 |
| 39,811 | 0.487 | 0.419 | 0.0091 | 0.2222 | 0.875 |
| 63,096 | 0.513 | 0.440 | 0.0086 | 0.2018 | 0.875 |
| 100,000 | 0.544 | 0.473 | 0.0081 | 0.1810 | 0.735 |
| 158,489 | 0.603 | 0.519 | 0.0069 | 0.1603 | 0.614 |
| 251,189 | 0.635 | 0.546 | 0.0062 | 0.1376 | 0.606 |
| 398,107 | 0.657 | 0.572 | 0.0055 | 0.1115 | 0.535 |
| 630,957 | 0.701 | 0.605 | 0.0047 | 0.0836 | 0.501 |
| 1,000,000 | 0.731 | 0.637 | 0.0041 | 0.0574 | 0.460 |
| 1,584,893 | 0.780 | 0.674 | 0.0031 | 0.0360 | 0.419 |
| 2,511,886 | 0.819 | 0.706 | 0.0026 | 0.0213 | 0.339 |
| 3,981,072 | 0.860 | 0.743 | 0.0020 | 0.0123 | 0.241 |
| 6,309,573 | 0.892 | 0.765 | 0.0017 | 0.0078 | 0.176 |
| 10,000,000 | 0.904 | 0.786 | 0.0014 | 0.0065 | 0.114 |
