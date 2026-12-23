# Phase 2 evaluation: what player-level detail adds (week 7)

**Giving the agent more choices is worth 0.48 wins per team per season on top of Phase 1. Knowing which ten players are on the floor adds 0.02.** The end of a game is decided mostly by the clock and the score.

300 regular-season games that were within 6 at 2:00 (all ten seasons, sampled at random) are replayed from both teams' side with their real lineups in simulator v2. One team switches policy; the other keeps playing like real coaches. Every policy is evaluated exactly, by backward induction, so there is no simulation noise. The intervals resample games. They do not cover errors in the simulator, so read every gain as an upper bound.

## 1. How much do player-level details add?

| Policy | Win % in games close at 2:00 | Wins per team per 82 games, vs real coaches |
|---|---|---|
| Real coaches | 50.0% | reference |
| Phase 1 policy (tabular, v1 simulator) | 52.7% | +0.77 (0.74 to 0.81) |
| Same five choices, re-solved in v2 | 52.9% | +0.83 (0.79 to 0.86) |
| + calls its own timeouts | 53.2% | +0.92 (0.89 to 0.96) |
| + picks the spot, the star, and whom to foul | 54.4% | +1.25 (1.20 to 1.30) |
| DQN (sees both lineups) | 54.0% | +1.16 (1.11 to 1.22) |
| Exact optimum for each pair of lineups | 54.4% | +1.27 (1.21 to 1.32) |

![gains by policy](figures/phase2_gains.png)

| Step | Win probability | Wins per team per 82 games |
|---|---|---|
| Phase 1 policy instead of coaching instincts | +2.69 pp | +0.77 (+0.74 to +0.81) |
| Same choices, re-solved in the better simulator | +0.18 pp | +0.05 (+0.05 to +0.05) |
| Choosing when to call timeout | +0.34 pp | +0.10 (+0.09 to +0.10) |
| A richer menu: where to shoot from, the star, whom to foul | +1.14 pp | +0.33 (+0.31 to +0.34) |
| Knowing which ten players are on the floor | +0.06 pp | +0.02 (+0.02 to +0.02) |
| **DQN over the Phase 1 policy, in all** | +1.35 pp | +0.39 (+0.37 to +0.41) |
| What the DQN still leaves on the table | +0.37 pp | +0.11 (+0.10 to +0.11) |

- **Phase 1 overstated its own gain.** On these same games its policy is worth 1.22 wins in the Phase 1 simulator and 0.77 here. Most of the drop comes when the team is behind (2.4 points of win probability, against 0.6 when ahead). The likely reason: there, a team that wanted a 2 or a 3 got it at the normal pace, and here it has to spend time finding it.
- **The richer menu** is where Phase 2 pays off. Instead of "a 2", the agent can ask for a shot at the rim, and does on 47% of its possessions. It can also call timeout, and choose whom to foul.
- **The lineups** change little. The ratings of players who finish games are closer together than their raw percentages suggest, the actions already say "the star" and "their weakest free-throw shooter", and the best action usually leads by more than any lineup moves it. The validation says the same thing: real lineups improve the simulator's held-out Brier score by an amount that cannot be told apart from zero ([VALIDATION_V2.md](VALIDATION_V2.md)).
- **The DQN** gets 92% of the possible gain over coaches. It is worth +0.39 wins per season over the Phase 1 policy and 0.11 less than the exact optimum. Against the best policy that ignores the lineups, the difference is -0.09.

## 2. How often does the lineup change the decision?

5,680 real decisions from these games, each scored with its own ten players. A choice counts as wrong when it gives up more than 0.25 points of win probability.

| Policy | Not the best choice for these ten players | Win probability lost per decision |
|---|---|---|
| Phase 1 policy (tabular, v1 simulator) | 22.2% | 0.198 pp |
| + picks the spot, the star, and whom to foul | 0.7% | 0.006 pp |
| DQN (sees both lineups) | 5.4% | 0.050 pp |

## 3. "Foul up 3? It depends on who you'd send to the line"

With 15 seconds or less, no. With about 24 seconds left, yes.

| Seconds left | Lineup pairs that should foul | Average edge (lowest to highest) |
|---|---|---|
| 5 | 600 of 600 | +0.77 pp (+0.65 to +0.89) |
| 10 | 600 of 600 | +1.20 pp (+0.80 to +1.56) |
| 15 | 600 of 600 | +0.83 pp (+0.14 to +1.37) |
| 20 | 598 of 600 | +0.71 pp (-0.16 to +1.42) |
| 24 | 253 of 600 | -0.05 pp (-1.07 to +0.85) |
| 30 | 89 of 600 | -0.35 pp (-1.40 to +0.53) |
| 36 | 0 of 600 | -1.54 pp (-2.35 to -0.36) |

Late, there is no time for both trips to the line and an answer, so fouling wins with every real lineup. Around the length of one shot clock it is close to a coin flip, and then the players decide it:

| Their weakest free-throw shooter | Lineup pairs | Should foul | Average edge |
|---|---|---|---|
| under 55% | 66 | 76% | +0.19 pp |
| 55 to 60% | 64 | 59% | +0.08 pp |
| 60 to 65% | 122 | 55% | +0.02 pp |
| 65 to 70% | 186 | 39% | -0.07 pp |
| 70% and up | 162 | 16% | -0.22 pp |

Our own free throws matter even more, because the other team fouls us back: the edge at 24 seconds correlates +0.71 with the free-throw percentage of the players we would have fouled, and -0.47 with their weakest shooter's. The stakes there are small, though, mostly under one point of win probability.

![foul up 3](figures/foul_up3_by_shooter.png)

Up 2 with 10 seconds left it also depends on the players: fouling is better for 80% of lineup pairs.

## 4. Other decisions by lineup

One timeout each, no fouls to give.

| Situation | How often the first option is better | Its edge: median (5th to 95th percentile of lineups) |
|---|---|---|
| Up 3, defending, 5 s: foul or defend | 100% | +0.8 pp (+0.7 to +0.8) |
| Up 3, defending, 10 s: foul or defend | 100% | +1.2 pp (+1.0 to +1.4) |
| Up 3, defending, 20 s: foul or defend | over 99% | +0.7 pp (+0.3 to +1.1) |
| Up 2, defending, 10 s: foul or defend | 80% | +0.2 pp (-0.2 to +0.8) |
| Down 1, defending, 20 s: foul or defend | 0% | -3.8 pp (-5.1 to -2.2) |
| Down 2, defending, 30 s: foul or defend | 0% | -3.2 pp (-3.9 to -2.3) |
| Down 3, ball, 20 s: 3 or 2 | 100% | +2.7 pp (+2.2 to +3.1) |
| Down 2, ball, 10 s: 3 or 2 | 7% | -1.3 pp (-3.1 to +0.1) |
| Down 2, ball, 24 s: 3 or 2 | 1% | -1.8 pp (-3.1 to -0.6) |
| Down 1, ball, 10 s: 3 or 2 | 0% | -16.4 pp (-19.3 to -13.9) |

## 5. If the opponent plays zone

Public data does not say when a team plays zone, so this is a scenario, not a measurement (option 3 in [PLAN.md](../PLAN.md) §7.5). A zone of strength 20% means 20% more good looks at 3s, 20% fewer at 2s, and 20% less of the rim among those 2s. The table shows how much better a 3 is than a 2, averaged over 120 lineup pairs:

| 3 over 2, points of win probability | man (as measured) | zone, 10% | zone, 20% | zone, 30% | zone, 40% |
|---|---|---|---|---|---|
| Down 3, ball, 20 s | +2.7 | +3.4 | +4.1 | +4.7 | +5.4 |
| Down 2, ball, 10 s | -1.2 | -0.3 | +0.7 | +1.7 | +2.8 |
| Down 2, ball, 24 s | -1.7 | -0.4 | +1.0 | +2.3 | +3.5 |
| Down 1, ball, 10 s | -16.2 | -14.3 | -12.4 | -10.4 | -8.3 |

Down 2 is where it matters: the best shot changes from a 2 to a 3 somewhere between 10% and 20%. Down 3 or down 1, no zone in this range changes the answer.

## Caveats

- **Finding the shot you want.** The agent's gain depends on how fast a team that hunts for one shot gets it. That rate comes from teams that had to have a 2 or a 3. If hunting were no faster than normal offense, the best policy would gain 3.8 points of win probability over coaches instead of 4.4 (60 games).
- **Selection bias.** Shots at the rim were taken when the rim was open. The model charges time for finding one, but a defense that expects it would give up fewer.
- **The opponent** follows the average coach whatever the lineups, and does not adapt.
- **Not modeled:** who guards whom, play calls and fatigue. Those are the places where lineups could matter more than they do here.
