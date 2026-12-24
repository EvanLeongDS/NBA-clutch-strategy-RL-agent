# Results

> **Corrected in December 2026.** Earlier versions of this page said the optimal policy was worth about 1.2 wins per team per season. An audit found the simulators wrong in several late-game situations: a team that is behind with the shot clock off could "defend" and still do well (the teams that did so in the data mostly got a steal or an early shot before they could foul), and a foul on a team that is not ahead was assumed to always beat that team's shot. Shot timing, shot quality by score, rushed shots, second chances and rebound time were refined too, and the validation now checks every possession and every choice. Both simulators were refit and every agent retrained. All numbers below are from the corrected model.

What should a team do in the last two minutes of a close NBA game, and how far are real coaches from it? This page summarizes the answer from ten seasons of play-by-play (2016-17 to 2025-26). The detailed reports are linked from each section.

## In one paragraph

A possession-level simulator of the last 2:00 (margin within 6) was fit to 12,597 games and passed a calibration gate on a held-out season. Solved exactly, its optimal policy wins 52.3% of games that are close at 2:00 against an opponent who plays like real coaches, about **0.7 extra wins per team per 82 games** (95% CI 0.63 to 0.78). Scoring every real clutch decision against it gives the same 0.67 wins. The largest leaks are shooting 3s when down 1 late, not fouling when up 3 in the last 10 seconds, and holding for the last shot when tied. All of this is measured inside the simulator, so it is an upper bound.

Phase 2 put the ten real players into a more detailed simulator. There the Phase 1 policy is worth 0.8 wins and the best policy 1.3, but almost none of the difference comes from knowing who is on the floor (section 6). Sections 1 to 5 are Phase 1.

## 1. The simulator passes its validation gate

The first possession inside 2:00 of every held-out 2025-26 game was replayed with both teams following the coach policy ([VALIDATION.md](VALIDATION.md)).

| 432 held-out games | |
|---|---|
| Actual win rate, team with the ball | 50.2% |
| Simulator | 48.6% (−1.6 pp; gate: within 2) |
| Brier score: simulator / historical lookup | 0.1570 / 0.1572 |
| Margin rows inside the 95% interval | 12 of 13 |
| Every possession of the last 2:00 (4,819): mean gap / log loss against a lookup | −0.1 pp / 0.341 vs 0.345 |
| Situations (score × clock) inside the 95% interval | 29 of 30 |
| Choices whose value is inside the real win rate's 95% interval (all seasons) | 46 of 53 |

![calibration](figures/validation_calibration.png)

## 2. The optimal policy

Backward induction gives the win probability of every action in every state ([POLICY.md](POLICY.md)). Adding the held-out season to the fit changes none of the 4,012 clear decisions.

![optimal policy](figures/optimal_policy.png)

## 3. Q-learning recovers it

A tabular Q-learning agent that only sees simulated games, never the model's equations, matches the exact policy on 91.2% of clear decisions after 30 million episodes, and its choices give up 0.11 pp of win probability per decision on average ([QLEARNING.md](QLEARNING.md)). Most of the remaining errors are close calls in close games. The exact solver takes under a second, so it is the reference policy for Phase 1.

![Q-learning convergence](figures/qlearning_convergence.png)

## 4. Against real coaches

One team switches policy at the first close state inside 2:00; its opponent keeps playing like real coaches ([EVALUATION.md](EVALUATION.md); 95% intervals from 100 bootstrap refits over games).

| Policy | Win % in games close at 2:00 | Wins per team per 82 games, vs real coaches |
|---|---|---|
| Optimal | 52.3% | +0.67 (0.63 to 0.78) |
| Real coaches | 50.0% | reference |
| Always shoot 2 right away | 51.0% | +0.28 (0.16 to 0.41) |
| Never foul | 48.9% | −0.31 (−0.34 to −0.27) |
| Always shoot 3 right away | 47.8% | −0.62 (−0.79 to −0.42) |
| Always foul when trailing | 47.7% | −0.67 (−0.76 to −0.55) |
| Random | 39.2% | −3.11 (−3.32 to −2.96) |

![policy comparison](figures/policy_comparison.png)

The gain is largest for games within a point at 2:00 (3.4 to 3.7 pp of win probability) and falls to about 1 pp at a 6-point margin either way.

### Where the wins go

Real decisions cost 0.67 wins per team per season (0.62 to 0.79): 0.57 with the ball, 0.10 on defense. On clear decisions coaches differ from the optimal policy 50% of the time with the ball and 3% on defense.

![where wins are lost](figures/regret_map.png)

| Classic decision | Coaches | Optimal | Wins lost per team per 82 |
|---|---|---|---|
| Down 1, ball, 24 s or less: go for 3? | 3 on 29% | 3 in 0% | 0.085 (0.063 to 0.109) |
| Up 3, defending, 10 s or less: foul? | foul 24% | foul in 94% of these states | 0.050 (0.040 to 0.065) |
| Tied, ball, 25-40 s: hold for the last shot? | hold 49% | hold in 0% | 0.028 (0.019 to 0.051) |
| Down 3, ball, 20-30 s: 3 now? | 3 on 57% | 3 in 100% | 0.008 (0.004 to 0.011) |
| Down 2, ball, 12 s or less: go for 3? | 3 on 56% | 3 in 79% (a near-tie) | 0.006 (0.005 to 0.025) |

Down 2 at the end, the 2 and the 3 are within about half a percentage point, so the long-running "go for the tie or the win" debate barely matters in this model. Up 3 late it matters more: fouling is best in every state with 9 seconds or less, by up to 5 points, even though the foul beats the shot only 70 to 90% of the time.

## 5. Warriors case study

With 2023-24 to 2025-26 rates (all minutes, shrunk toward the league), the Warriors were close to average except on the offensive glass (31.3% against 29.9%). Their optimal policy differs from the league's in 1.6% of the states they faced, and it leans only slightly toward 3s: 33% of their clutch shot decisions, against 30% with league rates. In those same states the Warriors actually shot 3s 48% of the time, more than the rest of the league (43%). Their decisions cost 0.78 wins per 82 games (0.60 to 1.10), against 0.64 for the league; the intervals overlap.

![Warriors policy shift](figures/gsw_policy_shift.png)

## 6. Phase 2: does it matter who is on the floor?

Phase 2 adds the ten real players, shot locations, timeouts and a choice of whom to foul, and a Deep Q-Network that takes both lineups. Details: [OUTCOME_MODELS.md](OUTCOME_MODELS.md), [VALIDATION_V2.md](VALIDATION_V2.md), [DQN.md](DQN.md), [EVALUATION_V2.md](EVALUATION_V2.md).

| Policy | Win % in games close at 2:00 | Wins per team per 82 games, vs real coaches |
|---|---|---|
| Real coaches | 50.0% | reference |
| Phase 1 policy (tabular, v1 simulator) | 52.7% | +0.77 (0.74 to 0.81) |
| Also calls its own timeouts | 53.2% | +0.92 (0.89 to 0.96) |
| Also picks the spot, the star, and whom to foul | 54.4% | +1.25 (1.20 to 1.30) |
| DQN (sees both lineups) | 54.0% | +1.16 (1.11 to 1.22) |
| Exact optimum for each pair of lineups | 54.4% | +1.27 (1.21 to 1.32) |

**More choices help; knowing the lineups barely does.** The richer menu is worth 0.48 wins per team per season on top of the Phase 1 policy. In this simulator the Phase 1 policy itself is worth 0.77, not the 1.2 of section 4: a team now has to spend time finding the shot it asks for, which is the likely reason. Reacting to the ten players on the floor adds 0.02. The DQN ends 0.09 below the best policy that ignores the lineups.

**Foul up 3? Late, always; with a shot clock left, it depends on who goes to the line.** With 15 seconds or less, fouling beat defending for all 600 real lineup pairs tested. With 24 seconds left it did for 253, from 76% of them when the opponent's weakest free-throw shooter is under 55% down to 16% when that player makes 70% or more.

![foul up 3](figures/foul_up3_by_shooter.png)

**The DQN passes two of four checks fully and two in part.** It matches the exact solution with average players, and is less accurate on the unusual lineups it flags. When it fouls up 3 it always fouls the weakest free-throw shooter, but with 14 to 20 seconds left it sometimes defends where a foul is better by about 0.2 points. Down 3, it values the 3 more when the shooter is better, but too little (0.01 to 0.45 points, against 0.74 for the exact answer).

**Against a zone, shoot the 3 when down 2.** This is a scenario, since public data does not label zone defense: the best shot changes from a 2 to a 3 once the defense gives up roughly 10 to 20% more looks from three.

## Caveats

- **Inside the simulator.** The policy is optimal for the model. The bootstrap intervals cover sampling noise, not model error, so they are narrower than the real uncertainty.
- **Selection bias.** Make rates come from the shots teams chose to take, which flatters quick shots and 3s where the model recommends them; held possessions end in contested late shots.
- **Shrinkage** makes team-specific policies conservative.
- **Not modeled:** Phase 1 leaves out the shooter, the matchup, play calls, timeouts and court position (a last-second heave is a 3 by necessity). Phase 2 adds shooters, shot locations and timeouts, but not who guards whom, play calls or fatigue.
- **Labels** come from a play-by-play labeler, hand-audited at 97-100% precision by class on 135 possessions.

## Reproduce

See the Quickstart in the [README](../README.md). After the data load, `python -m clutch.sim.params`, `python -m clutch.eval.validate`, `python -m clutch.eval.policy`, `python -m clutch.agents` and `python -m clutch.eval.compare` regenerate every number and figure in sections 1 to 5. The Phase 2 commands in the same Quickstart regenerate section 6.
