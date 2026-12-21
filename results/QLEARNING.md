# Q-learning vs. the exact solution

A tabular Q-learning agent plays simulated end-of-game situations against the empirical coach policy. It never sees the model's equations, only sampled outcomes. Its greedy policy and values are compared with the exact backward-induction answer for every state with 1–120 seconds left and the margin within 6.

- Episodes: 10,000,000 (23.0 minutes, seed 0)
- Exploring starts: random time (1–120 s), margin (−8..8), possession, fouls to give, and a random first action
- ε-greedy, ε from 1.0 to 0.05 over the first 80% of episodes; step size 1/N^0.6

| Metric | Final |
|---|---|
| Policy agreement, clear decisions (best action ≥ 1 pp better) | 89.2% |
| Policy agreement, all decisions | 77.3% |
| Share of decisions that are clear | 41.3% |
| Mean regret of the greedy action | 0.0015 |
| Worst-case regret of the greedy action | 0.087 |
| Mean \|V − V*\| | 0.0056 |
| Mean \|Q − Q*\| | 0.0065 |
| 99th percentile \|Q − Q*\| | 0.043 |
| Max \|Q − Q*\| | 0.133 |

Regret is the win probability lost by taking Q-learning's choice once and then playing optimally, so it measures how much the remaining errors matter.

![convergence](figures/qlearning_convergence.png)

## Where it is still wrong

Agreement on clear decisions, by how often the agent visited the state:

| Visits | States | Agreement |
|---|---|---|
| never | 0 | – |
| 1-99 | 0 | – |
| 100-999 | 583 | 83.0% |
| 1k-10k | 4,291 | 89.4% |
| 10k+ | 284 | 98.2% |

![visits](figures/qlearning_visits.png)

559 of 5,158 clear decisions are still wrong. 88% of them are in close games (margin within 2), where the outcome is nearest a coin flip (mean win probability 0.52), so each simulated game is the noisiest possible sample. They are also closer calls: the best action's edge is a median 1.5 pp, against 2.2 pp for the decisions it gets right. Agreement rises with visits, so more episodes keep helping, slowly.

The exact solver computes the whole table in 0.28 seconds; Q-learning needed 23 minutes of simulated games to get within this distance of it. With a model this small, solving it exactly is the right tool, and it is the reference policy for Phase 1. Phase 2's richer state (players, lineups, shot locations) cannot be enumerated, and that is where a learned value function is needed.

## Learning curve

| Episodes | Agreement (clear) | Agreement (all) | Mean regret | Mean \|Q − Q*\| | Max \|Q − Q*\| |
|---|---|---|---|---|---|
| 10,000 | 0.712 | 0.556 | 0.0061 | 0.2903 | 0.955 |
| 15,849 | 0.605 | 0.495 | 0.0078 | 0.2707 | 0.955 |
| 25,119 | 0.510 | 0.435 | 0.0090 | 0.2495 | 0.955 |
| 39,811 | 0.473 | 0.411 | 0.0094 | 0.2268 | 0.955 |
| 63,096 | 0.492 | 0.430 | 0.0089 | 0.2056 | 0.868 |
| 100,000 | 0.533 | 0.463 | 0.0081 | 0.1851 | 0.798 |
| 158,489 | 0.580 | 0.499 | 0.0072 | 0.1647 | 0.655 |
| 251,189 | 0.614 | 0.533 | 0.0063 | 0.1412 | 0.616 |
| 398,107 | 0.640 | 0.558 | 0.0054 | 0.1146 | 0.543 |
| 630,957 | 0.666 | 0.586 | 0.0050 | 0.0863 | 0.508 |
| 1,000,000 | 0.709 | 0.629 | 0.0041 | 0.0596 | 0.467 |
| 1,584,893 | 0.762 | 0.665 | 0.0033 | 0.0377 | 0.426 |
| 2,511,886 | 0.813 | 0.698 | 0.0026 | 0.0225 | 0.366 |
| 3,981,072 | 0.845 | 0.729 | 0.0022 | 0.0129 | 0.257 |
| 6,309,573 | 0.875 | 0.751 | 0.0018 | 0.0079 | 0.165 |
| 10,000,000 | 0.892 | 0.773 | 0.0015 | 0.0065 | 0.133 |
