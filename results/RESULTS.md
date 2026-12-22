# Phase 1 results

What should a team do in the last two minutes of a close NBA game, and how far are real coaches from it? This page summarizes the answer from ten seasons of play-by-play (2016-17 to 2025-26). The detailed reports are linked from each section.

## In one paragraph

A possession-level simulator of the last 2:00 (margin within 6) was fit to 12,597 games and passed a calibration gate on a held-out season. Solved exactly, its optimal policy wins 54.3% of games that are close at 2:00 against an opponent who plays like real coaches, about **1.2 extra wins per team per 82 games** (95% CI 1.17 to 1.31). Scoring every real clutch decision against it gives a consistent 1.1 wins. The largest leaks are not fouling when up 3 in the last 12 seconds, shooting 3s when down 1 late, and holding for the last shot when tied. All of this is measured inside the simulator, so it is an upper bound.

## 1. The simulator passes its validation gate

The first possession inside 2:00 of every held-out 2025-26 game was replayed with both teams following the coach policy ([VALIDATION.md](VALIDATION.md)).

| 432 held-out games | |
|---|---|
| Actual win rate, team with the ball | 50.2% |
| Simulator | 48.8% (−1.5 pp; gate: within 2) |
| Brier score: simulator / historical lookup | 0.1568 / 0.1572 |
| Margin rows inside the 95% interval | 12 of 13 |

![calibration](figures/validation_calibration.png)

## 2. The optimal policy

Backward induction gives the win probability of every action in every state ([POLICY.md](POLICY.md)). Adding the held-out season to the fit changes none of the 5,253 clear decisions.

![optimal policy](figures/optimal_policy.png)

## 3. Q-learning recovers it

A tabular Q-learning agent that only sees simulated games, never the model's equations, matches the exact policy on 90.4% of clear decisions after 10 million episodes, and its choices give up 0.14 pp of win probability per decision on average ([QLEARNING.md](QLEARNING.md)). Most of the remaining errors are close calls in close games. The exact solver takes under a second, so it is the reference policy for Phase 1.

![Q-learning convergence](figures/qlearning_convergence.png)

## 4. Against real coaches

One team switches policy at the first close state inside 2:00; its opponent keeps playing like real coaches ([EVALUATION.md](EVALUATION.md); 95% intervals from 100 bootstrap refits over games).

| Policy | Win % in games close at 2:00 | Wins per team per 82 games, vs real coaches |
|---|---|---|
| Optimal | 54.3% | +1.23 (1.17 to 1.31) |
| Real coaches | 50.0% | reference |
| Always shoot 2 right away | 51.5% | +0.44 (0.32 to 0.55) |
| Never foul | 50.3% | +0.08 (0.06 to 0.09) |
| Always shoot 3 right away | 46.3% | −1.06 (−1.26 to −0.81) |
| Always foul when trailing | 45.7% | −1.24 (−1.32 to −1.16) |
| Random | 37.6% | −3.55 (−3.77 to −3.40) |

![policy comparison](figures/policy_comparison.png)

The gain is largest for games tied at 2:00 (6.4 pp of win probability) and falls to about 2 pp at a 6-point margin either way.

### Where the wins go

Real decisions cost 1.11 wins per team per season (1.06 to 1.18): 0.73 with the ball, 0.37 on defense. On clear decisions coaches differ from the optimal policy 47% of the time with the ball and 10% on defense.

![where wins are lost](figures/regret_map.png)

| Classic decision | Coaches | Optimal | Wins lost per team per 82 |
|---|---|---|---|
| Up 3, defending, 10 s or less: foul? | foul 24% | foul in 100% of these states | 0.116 (0.102 to 0.131) |
| Down 1, ball, 24 s or less: go for 3? | 3 on 29% | 3 in 0% | 0.109 (0.091 to 0.127) |
| Tied, ball, 25-40 s: hold for the last shot? | hold 49% | hold in 0% | 0.044 (0.036 to 0.055) |
| Down 2, ball, 12 s or less: go for 3? | 3 on 56% | 3 in 0% (a near-tie) | 0.010 (0.005 to 0.024) |
| Down 3, ball, 20-30 s: 3 now? | 3 on 57% | 3 in 99% | 0.004 (0.002 to 0.007) |

Down 2 at the end, the 2 and the 3 are about half a percentage point apart, so the long-running "go for the tie or the win" debate barely matters in this model. Up 3 late, it matters a lot.

## 5. Warriors case study

With 2023-24 to 2025-26 rates (all minutes, shrunk toward the league), the Warriors were close to average except on the offensive glass (31.3% against 29.9%). Their optimal policy differs from the league's in under 1% of the states they faced, and it does not lean toward 3s: 34% of their clutch shot decisions, against 33% with league rates. In those same states the Warriors actually shot 3s 47% of the time, more than the rest of the league (42%). Their decisions cost 1.19 wins per 82 games (0.90 to 1.59), against 1.06 for the league; the intervals overlap.

![Warriors policy shift](figures/gsw_policy_shift.png)

## Caveats

- **Inside the simulator.** The policy is optimal for the model. The bootstrap intervals cover sampling noise, not model error, so they are narrower than the real uncertainty.
- **Selection bias.** Make rates come from the shots teams chose to take, which flatters quick shots and 3s where the model recommends them; held possessions end in contested late shots.
- **Shrinkage** makes team-specific policies conservative.
- **Not modeled:** shooter, matchup, play call, timeouts and court position (a last-second heave is a 3 by necessity).
- **Labels** come from a play-by-play labeler, hand-audited at 97-100% precision by class on 135 possessions.

## Reproduce

See the Quickstart in the [README](../README.md). After the data load, `python -m clutch.sim.params`, `python -m clutch.eval.validate`, `python -m clutch.eval.policy`, `python -m clutch.agents` and `python -m clutch.eval.compare` regenerate every number and figure on this page.
