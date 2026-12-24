# Phase 2 evaluation: what player-level detail adds (week 7)

**Giving the agent more choices is worth 0.69 wins per team per season on top of Phase 1. Knowing which ten players are on the floor adds 0.03.** The end of a game is decided mostly by the clock and the score.

300 regular-season games that were within 6 at 2:00 (all ten seasons, sampled at random) are replayed from both teams' side with their real lineups in simulator v2. One team switches policy; the other keeps playing like real coaches. Every policy is evaluated exactly, by backward induction, so there is no simulation noise. The intervals resample games. They do not cover errors in the simulator, so read every gain as an upper bound.

## 1. How much do player-level details add?

| Policy | Win % in games close at 2:00 | Wins per team per 82 games, vs real coaches |
|---|---|---|
| Real coaches | 50.0% | reference |
| Phase 1 policy (tabular, v1 simulator) | 51.0% | +0.29 (0.28 to 0.31) |
| Same five choices, re-solved in v2 | 51.4% | +0.40 (0.38 to 0.42) |
| + calls its own timeouts | 51.8% | +0.53 (0.50 to 0.55) |
| + picks the spot, the star, and whom to foul | 53.4% | +0.98 (0.95 to 1.02) |
| DQN (sees both lineups) | 53.1% | +0.89 (0.86 to 0.93) |
| Exact optimum for each pair of lineups | 53.5% | +1.01 (0.97 to 1.04) |

![gains by policy](figures/phase2_gains.png)

| Step | Win probability | Wins per team per 82 games |
|---|---|---|
| Phase 1 policy instead of coaching instincts | +1.02 pp | +0.29 (+0.28 to +0.31) |
| Same choices, re-solved in the better simulator | +0.36 pp | +0.10 (+0.10 to +0.11) |
| Choosing when to call timeout | +0.45 pp | +0.13 (+0.12 to +0.14) |
| A richer menu: where to shoot from, the star, whom to foul | +1.57 pp | +0.45 (+0.44 to +0.47) |
| Knowing which ten players are on the floor | +0.09 pp | +0.03 (+0.02 to +0.03) |
| **DQN over the Phase 1 policy, in all** | +2.08 pp | +0.60 (+0.58 to +0.62) |
| What the DQN still leaves on the table | +0.40 pp | +0.12 (+0.11 to +0.12) |

- **Phase 1 overstated its own gain.** On these same games its policy is worth 0.66 wins in the Phase 1 simulator and 0.29 here. Most of the drop comes when the team is behind (1.7 points of win probability, against 0.7 when ahead). The two simulators fit the real games equally well, and a shot takes as long to get off in both. They differ in what the shot is worth: league make rates in Phase 1, shot locations in Phase 2. Down 2 with 15 to 35 seconds left, for example, Phase 1 rates a 2 and a 3 about even and Phase 2 prefers the 3 by 1 to 2 points, so the Phase 1 policy's 2s cost it here. Real games are too few to settle calls that close, so the size of either simulator's gains could be off by about a factor of two.
- **The richer menu** is where Phase 2 pays off. Instead of "a 2", the agent can ask for a shot at the rim, and does on 46% of its possessions. It can also call timeout, and choose whom to foul.
- **The lineups** change little. The ratings of players who finish games are closer together than their raw percentages suggest, the actions already say "the star" and "their weakest free-throw shooter", and the best action usually leads by more than any lineup moves it. The validation says the same thing: real lineups improve the simulator's held-out Brier score by an amount that cannot be told apart from zero ([VALIDATION_V2.md](VALIDATION_V2.md)).
- **The DQN** gets 89% of the possible gain over coaches. It is worth +0.60 wins per season over the Phase 1 policy and 0.12 less than the exact optimum. Against the best policy that ignores the lineups, the difference is -0.09.

## 2. How often does the lineup change the decision?

5,680 real decisions from these games, each scored with its own ten players. A choice counts as wrong when it gives up more than 0.25 points of win probability.

| Policy | Not the best choice for these ten players | Win probability lost per decision |
|---|---|---|
| Phase 1 policy (tabular, v1 simulator) | 29.6% | 0.296 pp |
| + picks the spot, the star, and whom to foul | 1.6% | 0.010 pp |
| DQN (sees both lineups) | 5.1% | 0.039 pp |

## 3. Foul up 3?

With 8 seconds or less, every lineup pair should foul; around 10 seconds it depends on the players; from 15 seconds on, none should.

| Seconds left | Lineup pairs that should foul | Average edge (lowest to highest) |
|---|---|---|
| 3 | 600 of 600 | +0.69 pp (+0.60 to +0.78) |
| 5 | 600 of 600 | +0.46 pp (+0.36 to +0.56) |
| 8 | 600 of 600 | +0.22 pp (+0.10 to +0.39) |
| 10 | 509 of 600 | +0.08 pp (-0.22 to +0.30) |
| 12 | 73 of 600 | -0.13 pp (-0.59 to +0.27) |
| 15 | 0 of 600 | -0.61 pp (-1.28 to -0.06) |
| 20 | 0 of 600 | -0.78 pp (-1.46 to -0.18) |
| 24 | 0 of 600 | -1.48 pp (-2.43 to -0.66) |
| 36 | 0 of 600 | -1.13 pp (-2.16 to -0.06) |

Late, there is no time for both trips to the line and an answer, so fouling wins with every real lineup (8 seconds or less). From 15 seconds on, defending is better for every pair. With 10 seconds left it is a close call, and then the players decide it:

| Their weakest free-throw shooter | Lineup pairs | Should foul | Average edge |
|---|---|---|---|
| under 55% | 66 | 100% | +0.17 pp |
| 55 to 60% | 64 | 100% | +0.15 pp |
| 60 to 65% | 122 | 100% | +0.11 pp |
| 65 to 70% | 186 | 81% | +0.06 pp |
| 70% and up | 162 | 65% | +0.02 pp |

Our own free throws matter too, because the other team fouls us back: the edge at 10 seconds correlates +0.38 with the free-throw percentage of the players we would have fouled, and -0.71 with their weakest shooter's. The stakes there are small: the edge runs from -0.22 to +0.30 points of win probability.

![foul up 3](figures/foul_up3_by_shooter.png)

Up 2 with 10 seconds left, fouling is better for 1% of lineup pairs.

## 4. Other decisions by lineup

One timeout each, no fouls to give.

| Situation | How often the first option is better | Its edge: median (5th to 95th percentile of lineups) |
|---|---|---|
| Up 3, defending, 5 s: foul or defend | 100% | +0.5 pp (+0.4 to +0.5) |
| Up 3, defending, 10 s: foul or defend | 85% | +0.1 pp (-0.1 to +0.2) |
| Up 3, defending, 20 s: foul or defend | 0% | -0.8 pp (-1.1 to -0.4) |
| Up 2, defending, 10 s: foul or defend | 1% | -0.5 pp (-0.7 to -0.1) |
| Down 1, defending, 20 s: foul or defend | 100% | +14.6 pp (+13.4 to +16.4) |
| Down 2, defending, 30 s: foul or defend | 13% | -0.7 pp (-1.5 to +0.3) |
| Down 3, ball, 20 s: 3 or 2 | 100% | +2.6 pp (+2.0 to +3.1) |
| Down 2, ball, 10 s: 3 or 2 | 90% | +1.3 pp (-0.4 to +2.8) |
| Down 2, ball, 24 s: 3 or 2 | 85% | +0.7 pp (-0.5 to +1.9) |
| Down 1, ball, 10 s: 3 or 2 | 0% | -13.8 pp (-16.8 to -11.2) |

## 5. If the opponent plays zone

Public data does not say when a team plays zone, so this is a scenario, not a measurement (option 3 in [PLAN.md](../PLAN.md) §7.5). A zone of strength 20% means 20% more good looks at 3s, 20% fewer at 2s, and 20% less of the rim among those 2s. The table shows how much better a 3 is than a 2, averaged over 120 lineup pairs:

| 3 over 2, points of win probability | man (as measured) | zone, 10% | zone, 20% | zone, 30% | zone, 40% |
|---|---|---|---|---|---|
| Down 3, ball, 20 s | +2.6 | +3.4 | +4.1 | +4.9 | +5.6 |
| Down 2, ball, 10 s | +1.5 | +2.4 | +3.4 | +4.5 | +5.6 |
| Down 2, ball, 24 s | +0.9 | +2.1 | +3.4 | +4.6 | +5.8 |
| Down 1, ball, 10 s | -13.6 | -11.7 | -9.6 | -7.5 | -5.3 |

In every situation here, no zone in this range changes the answer: down 3 with 20 seconds left (a 3), down 2 with 10 seconds left (a 3), down 2 with 24 seconds left (a 3), down 1 with 10 seconds left (a 2). Each 10% of zone moves the 3 by about +0.7 to +2.1 points.

## Caveats

- **Finding the shot you want.** The agent's gain depends on how fast a team that hunts for one shot gets it. That rate comes from teams that had to have a 2 or a 3. If hunting were no faster than normal offense, the best policy would gain 2.9 points of win probability over coaches instead of 3.4 (60 games).
- **Selection bias.** Shots at the rim were taken when the rim was open. The model charges time for finding one, but a defense that expects it would give up fewer.
- **The opponent** follows the average coach whatever the lineups, and does not adapt.
- **Not modeled:** who guards whom, play calls and fatigue. Those are the places where lineups could matter more than they do here.
