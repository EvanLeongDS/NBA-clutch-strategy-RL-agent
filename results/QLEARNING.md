# Q-learning vs. the exact solution

A tabular Q-learning agent plays simulated end-of-game situations against the empirical coach policy. It never sees the model's equations, only sampled outcomes. Its greedy policy and values are compared with the exact backward-induction answer for every state with 1–120 seconds left and the margin within 6.

- Episodes: 30,000,000 (88.0 minutes, seed 0)
- Exploring starts: random time (1–120 s), margin (−8..8), possession, fouls to give, and a random first action
- ε-greedy, ε from 1.0 to 0.05 over the first 80% of episodes; step size 1/N^0.6

| Metric | Final |
|---|---|
| Policy agreement, clear decisions (best action ≥ 1 pp better) | 91.2% |
| Policy agreement, all decisions | 75.1% |
| Share of decisions that are clear | 30.9% |
| Mean regret of the greedy action | 0.0011 |
| Worst-case regret of the greedy action | 0.064 |
| Mean \|V − V*\| | 0.0042 |
| Mean \|Q − Q*\| | 0.0053 |
| 99th percentile \|Q − Q*\| | 0.033 |
| Max \|Q − Q*\| | 0.115 |

Regret is the win probability lost by taking Q-learning's choice once and then playing optimally, so it measures how much the remaining errors matter.

![convergence](figures/qlearning_convergence.png)

## Where it is still wrong

Agreement on clear decisions, by how often the agent visited the state:

| Visits | States | Agreement |
|---|---|---|
| never | 0 | – |
| 1-99 | 0 | – |
| 100-999 | 0 | – |
| 1k-10k | 2,452 | 86.8% |
| 10k+ | 1,399 | 99.0% |

![visits](figures/qlearning_visits.png)

338 of 3,851 clear decisions are still wrong. 96% of them are in close games (margin within 2), where the outcome is nearest a coin flip (mean win probability 0.55), so each simulated game is the noisiest possible sample. They are also closer calls: the best action's edge is a median 1.4 pp, against 2.3 pp for the decisions it gets right. Agreement rises with visits, so more episodes keep helping, slowly.

The exact solver computes the whole table in 0.68 seconds; Q-learning needed 88 minutes of simulated games to get within this distance of it. With a model this small, solving it exactly is the right tool, and it is the reference policy for Phase 1. Phase 2's richer state (players, lineups, shot locations) cannot be enumerated, and that is where a learned value function is needed.

## Learning curve

| Episodes | Agreement (clear) | Agreement (all) | Mean regret | Mean \|Q − Q*\| | Max \|Q − Q*\| |
|---|---|---|---|---|---|
| 10,000 | 0.734 | 0.571 | 0.0049 | 0.2873 | 0.979 |
| 17,053 | 0.632 | 0.514 | 0.0061 | 0.2651 | 0.933 |
| 29,081 | 0.555 | 0.466 | 0.0071 | 0.2409 | 0.933 |
| 49,593 | 0.529 | 0.434 | 0.0074 | 0.2170 | 0.933 |
| 84,573 | 0.540 | 0.446 | 0.0070 | 0.1955 | 0.814 |
| 144,225 | 0.566 | 0.471 | 0.0065 | 0.1724 | 0.747 |
| 245,951 | 0.585 | 0.492 | 0.0059 | 0.1461 | 0.799 |
| 419,427 | 0.634 | 0.527 | 0.0049 | 0.1140 | 0.565 |
| 715,261 | 0.680 | 0.560 | 0.0042 | 0.0811 | 0.492 |
| 1,219,755 | 0.736 | 0.594 | 0.0035 | 0.0524 | 0.453 |
| 2,080,084 | 0.800 | 0.630 | 0.0028 | 0.0324 | 0.378 |
| 3,547,226 | 0.831 | 0.651 | 0.0024 | 0.0199 | 0.264 |
| 6,049,187 | 0.870 | 0.680 | 0.0019 | 0.0127 | 0.174 |
| 10,315,852 | 0.891 | 0.703 | 0.0016 | 0.0082 | 0.142 |
| 17,591,917 | 0.897 | 0.728 | 0.0013 | 0.0059 | 0.100 |
| 30,000,000 | 0.912 | 0.751 | 0.0011 | 0.0053 | 0.115 |
