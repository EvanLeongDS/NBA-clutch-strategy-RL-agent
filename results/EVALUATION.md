# Evaluation: the optimal policy against real coaches

Simulator fit on 2016-17 to 2025-26 (recency-weighted, all games that pass the quality screen). All comparisons use regular-season games: 11,850 games, of which 4,157 (35.1%) reach a close state (margin within 6) at the first possession inside 2:00 of the 4th quarter. Intervals are 95% Poisson-bootstrap intervals over games (100 refits); each refit re-estimates every simulator rate, re-solves every policy and reweights the states and decisions it is evaluated on.

Read every gain as *what the model says* better decisions are worth. The simulator passed the holdout calibration gate (results/VALIDATION.md), but the optimal policy is optimal for the simulator, so these are upper bounds (see Caveats).

## 1. Policy comparison

One team follows the policy from the first close state inside 2:00; the other team plays like real coaches (the empirical coach policy). Every entry state is evaluated from both teams' side, so "Real coaches" is exactly 50%.

| Policy | Win % at 2:00 | vs real coaches, per close game | 95% CI | Wins per team per 82 games | 95% CI |
|---|---|---|---|---|---|
| Optimal | 52.3% | +2.31 pp | +2.20 to +2.70 pp | +0.67 | +0.63 to +0.78 |
| Real coaches | 50.0% | reference | | reference | |
| Always shoot 2 | 51.0% | +0.98 pp | +0.55 to +1.40 pp | +0.28 | +0.16 to +0.41 |
| Always shoot 3 | 47.8% | -2.16 pp | -2.73 to -1.46 pp | -0.62 | -0.79 to -0.42 |
| Never foul | 48.9% | -1.06 pp | -1.17 to -0.94 pp | -0.31 | -0.34 to -0.27 |
| Always foul when trailing | 47.7% | -2.31 pp | -2.67 to -1.91 pp | -0.67 | -0.76 to -0.55 |
| Random | 39.2% | -10.83 pp | -11.40 to -10.33 pp | -3.11 | -3.32 to -2.96 |

![policy comparison](figures/policy_comparison.png)

Wins per team per 82 games = gain per close game × share of games close at 2:00 × 82. "Always shoot 2/3" shoot right away on every possession (no holding, no running out the clock) and foul like real coaches; "Never foul" and "Always foul when trailing" change only the defense; "Random" picks uniformly among legal actions.

**Gain of the optimal policy by the team's margin at entry** (percentage points of win probability per close game):

| Margin | -6 | -5 | -4 | -3 | -2 | -1 | +0 | +1 | +2 | +3 | +4 | +5 | +6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Gain | 0.9 | 1.3 | 1.7 | 2.1 | 2.4 | 3.1 | 3.4 | 3.7 | 3.3 | 2.9 | 2.3 | 1.6 | 1.1 |
| 95% CI | 0.9-1.3 | 1.3-1.6 | 1.7-2.1 | 2.1-2.7 | 2.3-3.1 | 2.8-3.7 | 3.1-4.3 | 3.4-4.4 | 3.1-3.9 | 2.6-3.3 | 2.1-2.6 | 1.4-1.8 | 1.0-1.2 |

## 2. Where coaches leave wins on the table

Every labeled decision in a clutch possession (last 2:00 of the 4th quarter or overtime, margin within 6) is scored against the optimal action in the same state. Its *regret* is Q\*(best) - Q\*(chosen): the win probability that choice gave up if the team plays optimally afterward. Summed, regrets are expected wins lost. A defense that is behind with the shot clock off and goes for the ball counts as fouling, even if a steal or a layup came before the foul. A possession that ended before anyone could tell what the defense wanted is not scored.

| | Wins lost per team per 82 games | 95% CI |
|---|---|---|
| All decisions | 0.67 | 0.62 to 0.79 |
| With the ball | 0.57 | 0.53 to 0.68 |
| On defense | 0.10 | 0.09 to 0.12 |

On clear decisions (the best action beats the next by at least 1%), coaches chose differently from the optimal policy 50% of the time with the ball (n = 7,156) and 3% on defense (n = 22,473).

The two headline numbers measure the same thing in two ways: section 1 simulates the coach policy forward from 2:00, while this section sums regrets over the decisions coaches really made, including possessions in overtime and games that only became close after 2:00. In an exact model the two agree (the performance-difference identity); here they are 0.67 and 0.67 wins.

![where wins are lost](figures/regret_map.png)

### The ten costliest situations

| Side | Margin | Time left | Decisions | Differ from optimal | Main mistake (share of the cell's loss) | Wins lost per team per 82 | 95% CI |
|---|---|---|---|---|---|---|---|
| defense | +3 | 0-5 s | 482 | 85% | defend instead of foul (100%) | 0.038 | 0.031 to 0.049 |
| offense | -1 | 13-24 s | 279 | 41% | hold3 instead of shoot2 (39%) | 0.034 | 0.026 to 0.043 |
| offense | -1 | 0-5 s | 190 | 47% | shoot3 instead of shoot2 (97%) | 0.027 | 0.016 to 0.038 |
| offense | +0 | 37-60 s | 595 | 52% | hold2 instead of shoot2 (50%) | 0.026 | 0.016 to 0.041 |
| offense | +0 | 25-36 s | 379 | 67% | hold2 instead of shoot2 (60%) | 0.024 | 0.016 to 0.042 |
| offense | -1 | 6-12 s | 244 | 50% | shoot3 instead of shoot2 (42%) | 0.024 | 0.016 to 0.035 |
| offense | +0 | 61-90 s | 669 | 55% | hold2 instead of shoot2 (51%) | 0.023 | 0.014 to 0.033 |
| offense | +1 | 61-90 s | 596 | 60% | hold2 instead of shoot2 (39%) | 0.023 | 0.017 to 0.029 |
| offense | +1 | 91-120 s | 652 | 58% | hold2 instead of shoot2 (42%) | 0.022 | 0.017 to 0.027 |
| offense | +1 | 37-60 s | 549 | 65% | shoot3 instead of shoot2 (38%) | 0.022 | 0.016 to 0.030 |

### Classic end-of-game decisions

| Situation | Decisions | Option | Coaches chose it | Optimal in | Avg regret per decision | Wins lost per team per 82 | 95% CI |
|---|---|---|---|---|---|---|---|
| Up 3, defending, 10 s or less | 900 | foul | 24% | 94% | 1.60 pp | 0.050 | 0.040 to 0.065 |
| Down 3, ball, 20-30 s | 284 | 3 | 57% | 100% | 0.79 pp | 0.008 | 0.004 to 0.011 |
| Down 2, ball, 12 s or less | 544 | 3 | 56% | 79% | 0.31 pp | 0.006 | 0.005 to 0.025 |
| Down 1, ball, 24 s or less | 713 | 3 | 29% | 0% | 3.46 pp | 0.085 | 0.063 to 0.109 |
| Tied, ball, 25-40 s | 473 | hold | 49% | 0% | 1.73 pp | 0.028 | 0.019 to 0.051 |
| Up 1-3, ball, 25-40 s | 959 | hold | 67% | 66% | 0.64 pp | 0.021 | 0.019 to 0.029 |
| Down 1-3, defending, 25-60 s | 2,874 | foul | 9% | 11% | 0.07 pp | 0.007 | 0.006 to 0.016 |
| Down 4-6, defending, 60 s or less | 5,341 | foul | 63% | 96% | 0.05 pp | 0.010 | 0.006 to 0.015 |

"Optimal in" is the share of those same decisions (same states) where the optimal action is that option. For the ball, "3" counts a quick 3 or holding for a 3, "hold" counts holding for the last shot (shot clock on) against shooting now.

## 3. Case study: Golden State Warriors

Seasons 2023-24 to 2025-26. Clutch samples for one team are small, so the Warriors' shooting, free throws and offensive rebounding are measured over all minutes, shrunk toward the league (pseudo-attempts: fg2 300, fg3 300, ft 200, oreb 300), and applied to the league's clutch rates as a log-odds shift. Timing, turnovers and the opponent's behavior stay league-wide.

| Rate (all minutes) | Warriors | League | Shrunk | Log-odds shift | Attempts |
|---|---|---|---|---|---|
| 2-pt FG% | 54.6% | 54.6% | 54.6% | -0.000 | 12,486 |
| 3-pt FG% | 36.4% | 36.1% | 36.3% | +0.012 | 10,747 |
| FT% | 78.4% | 78.1% | 78.4% | +0.018 | 5,286 |
| Off. rebound % (missed FGs) | 31.3% | 29.9% | 31.3% | +0.066 | 12,468 |

Share of field-goal attempts that are 3s (all minutes): Warriors 46.8%, league 41.1%.

![Warriors policy shift](figures/gsw_policy_shift.png)

| | Warriors | Rest of league |
|---|---|---|
| Clutch shot decisions that were 3s | 48% (n = 333) | 43% (n = 8,884) |
| Held for the last shot when tied or ahead, 24 s or more left | 44% (n = 124) | 48% (n = 3,536) |
| Fouled when trailing on defense, last 60 s | 52% (n = 121) | 58% (n = 3,063) |

| Warriors clutch shot decisions | Value | 95% CI |
|---|---|---|
| Actually took a 3 | 48% | |
| Optimal says 3, league rates | 30% | 24 to 44% |
| Optimal says 3, Warriors rates | 33% | 23 to 49% |

| Warriors | Value | 95% CI |
|---|---|---|
| Win % at 2:00 playing like real coaches (Warriors rates) | 52.4% | 46.1 to 58.2% |
| Win % at 2:00, Warriors-specific optimal policy | 54.7% | 48.4 to 60.7% |
| Wins per 82 from the Warriors-specific policy | +0.72 | +0.62 to +0.93 |
| Decision states where the Warriors' best action differs from the league's | 1.6% | 0.0 to 3.5% |
| Wins per 82 lost by following the league policy instead (one-step) | 0.002 | 0.000 to 0.016 |
| Wins lost per 82 by real Warriors decisions | 0.78 | 0.60 to 1.10 |
| League average over the same seasons | 0.64 | 0.60 to 0.76 |

The Warriors reached a close state at 2:00 in 38% of their regular-season games (94 of 246).

## Caveats

- **Inside the simulator.** The optimal policy is optimal for the fitted model, and each bootstrap refit re-optimizes for its own model, so the gains are upper bounds on what a real team would get. Model error (calibration was within 1.6 pp on the holdout season) is of the same order as many of the per-decision gaps.
- **Selection bias on 3s.** Make rates come from the shots teams chose to take. Teams take a 3 when a decent one is available; a policy that demands more 3s would get worse looks than the measured rate. This biases the model toward 3s where it recommends them.
- **Selection bias on timing.** The same applies to tempo: quick shots are often taken because a good look appeared, and held shots end in late, contested attempts. The simulator measures them separately (a held 2 goes in about 40% of the time against 55% for other clutch 2s), which is why it prefers shooting now to holding when tied. Part of that gap is the look, not the timing.
- **No-shot event.** With a few seconds left, a team that needs to score often can't get a shot off (62% of possessions that start with under 2 s left, 4% with 4-5 s, 2% with 6-8 s). The simulator applies that to every policy alike, so the optimal agent gets no credit for avoiding it; a trailing team's possession that ends without a shot is not scored as a decision.
- **Fouling a team that is not ahead.** The foul has to come before that team's shot. The simulator races the seconds to the foul against the seconds to the shot the team usually takes, both measured, so a defense up 3 that wants to foul gets there first about 70 to 90% of the time. How often teams try is worked back from the fouls that did come first. A try that the shot beat looks like no foul in the play-by-play and is scored that way; by the model's own race that changes the regret above by less than 1%.
- **Shrinkage.** Team rates are pulled toward the league, so team-specific policies are conservative: they shift less than the raw team rates would suggest.
- **What the actions leave out.** Who shoots, the matchup, timeouts, play calls and court position are not modeled; a "shoot 2" in the model is an average clutch 2, and both shot types are always available. With a couple of seconds left that is not true: a 70-foot heave is a 3 by necessity, so the "shoot3 instead of shoot2" losses in the last 5 seconds are partly an artifact. Decisions the labeler cannot identify (turnovers, fouls that end a possession before a choice) are not scored. Neither are shots by a leader who is being chased for a foul with the shot clock off: in the simulator they are part of the chase (results/COACHES.md does judge them).
- **Labels.** Decisions come from the play-by-play labeler (hand-audited: 97-100% precision by class on 135 possessions, audit/label_audit.csv).
