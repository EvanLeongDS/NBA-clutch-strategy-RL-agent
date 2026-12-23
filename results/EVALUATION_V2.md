# Phase 2 evaluation (week 7)

DRAFT

5 84
| Policy | Win % in games close at 2:00 | Wins per team per 82 games, vs real coaches |
|---|---|---|
| Real coaches | 50.0% | reference |
| Phase 1 policy (tabular, v1 simulator) | 52.8% | +0.81 (0.56 to 1.05) |
| Same five choices, re-solved in v2 | 53.0% | +0.85 (0.60 to 1.09) |
| + calls its own timeouts | 53.3% | +0.96 (0.67 to 1.24) |
| + picks the spot, the star, and whom to foul | 54.5% | +1.29 (0.87 to 1.70) |
| DQN (sees both lineups) | 54.2% | +1.21 (0.83 to 1.60) |
| Exact optimum for each pair of lineups | 54.6% | +1.32 (0.89 to 1.71) |

| Step | Win probability | Wins per team per 82 games |
|---|---|---|
| Phase 1 policy instead of coaching instincts | +2.81 pp | +0.81 (+0.54 to +1.05) |
| Same choices, re-solved in the better simulator | +0.16 pp | +0.05 (+0.04 to +0.05) |
| Choosing when to call timeout | +0.36 pp | +0.10 (+0.07 to +0.14) |
| A richer menu: where to shoot from, the star, whom to foul | +1.17 pp | +0.34 (+0.20 to +0.46) |
| Knowing which ten players are on the floor | +0.08 pp | +0.02 (+0.01 to +0.04) |
| **DQN over the Phase 1 policy, in all** | +1.39 pp | +0.40 (+0.26 to +0.55) |
| What the DQN still leaves on the table | +0.38 pp | +0.11 (+0.06 to +0.16) |

| Policy | Not the best choice for these ten players | Win probability lost per decision |
|---|---|---|
| Phase 1 policy (tabular, v1 simulator) | 26.2% | 0.198 pp |
| + picks the spot, the star, and whom to foul | 1.2% | 0.007 pp |
| DQN (sees both lineups) | 8.3% | 0.053 pp |

| Free-throw % of the player fouled | 5 s left | 10 s left | 20 s left |
|---|---|---|---|

| Situation | How often the first option is better | Its edge: median (5th to 95th percentile of lineups) |
|---|---|---|
| Up 3, defending, 5 s: foul or defend | 100% | +0.8 pp (+0.7 to +0.8) |
| Up 3, defending, 10 s: foul or defend | 100% | +1.2 pp (+1.0 to +1.3) |
| Up 3, defending, 20 s: foul or defend | 100% | +0.7 pp (+0.4 to +1.0) |
| Up 2, defending, 10 s: foul or defend | 100% | +0.2 pp (+0.2 to +0.5) |
| Down 1, defending, 20 s: foul or defend | 0% | -3.7 pp (-4.6 to -2.7) |
| Down 2, defending, 30 s: foul or defend | 0% | -3.2 pp (-3.7 to -2.6) |
| Down 3, ball, 20 s: 3 or 2 | 100% | +2.7 pp (+2.3 to +3.1) |
| Down 2, ball, 10 s: 3 or 2 | 10% | -1.6 pp (-2.8 to +0.4) |
| Down 2, ball, 24 s: 3 or 2 | 0% | -2.0 pp (-2.8 to -0.7) |
| Down 1, ball, 10 s: 3 or 2 | 0% | -16.9 pp (-19.2 to -13.5) |

| 3 over 2, points of win probability | man (as measured) | zone, 10% | zone, 20% | zone, 30% | zone, 40% |
|---|---|---|---|---|---|
| Down 3, ball, 20 s | +2.7 | +3.4 | +4.1 | +4.7 | +5.4 |
| Down 2, ball, 10 s | -1.2 | -0.3 | +0.7 | +1.7 | +2.8 |
| Down 2, ball, 24 s | -1.7 | -0.4 | +1.0 | +2.3 | +3.5 |
| Down 1, ball, 10 s | -16.2 | -14.3 | -12.4 | -10.4 | -8.3 |

4.39 3.81 60
