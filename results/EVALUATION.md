# Evaluation: the optimal policy against real coaches

> **Correction (December 2026).** The model is wrong about one situation: a team that is behind with the shot clock off (under 24 seconds) has to foul, but the model prefers defending, because the teams that "defended" in the data mostly got a steal or an early shot before they could foul. Fouls scored as mistakes there make up 11% of the wins lost. Without them, the gain per close game would be about 3.9 points instead of 4.3. The simulators and the network have not been refit yet.

Simulator fit on 2016-17 to 2025-26 (recency-weighted, all games that pass the quality screen). All comparisons use regular-season games: 11,850 games, of which 4,157 (35.1%) reach a close state (margin within 6) at the first possession inside 2:00 of the 4th quarter. Intervals are 95% Poisson-bootstrap intervals over games (100 refits); each refit re-estimates every simulator rate, re-solves every policy and reweights the states and decisions it is evaluated on.

Read every gain as *what the model says* better decisions are worth. The simulator passed the holdout calibration gate (results/VALIDATION.md), but the optimal policy is optimal for the simulator, so these are upper bounds (see Caveats).

## 1. Policy comparison

One team follows the policy from the first close state inside 2:00; the other team plays like real coaches (the empirical coach policy). Every entry state is evaluated from both teams' side, so "Real coaches" is exactly 50%.

| Policy | Win % at 2:00 | vs real coaches, per close game | 95% CI | Wins per team per 82 games | 95% CI |
|---|---|---|---|---|---|
| Optimal | 54.3% | +4.26 pp | +4.11 to +4.50 pp | +1.23 | +1.17 to +1.31 |
| Real coaches | 50.0% | reference | | reference | |
| Always shoot 2 | 51.5% | +1.52 pp | +1.13 to +1.92 pp | +0.44 | +0.32 to +0.55 |
| Always shoot 3 | 46.3% | -3.67 pp | -4.39 to -2.81 pp | -1.06 | -1.26 to -0.81 |
| Never foul | 50.3% | +0.26 pp | +0.20 to +0.32 pp | +0.08 | +0.06 to +0.09 |
| Always foul when trailing | 45.7% | -4.29 pp | -4.57 to -4.07 pp | -1.24 | -1.32 to -1.16 |
| Random | 37.6% | -12.36 pp | -13.01 to -11.89 pp | -3.55 | -3.77 to -3.40 |

![policy comparison](figures/policy_comparison.png)

Wins per team per 82 games = gain per close game × share of games close at 2:00 × 82. "Always shoot 2/3" shoot right away on every possession (no holding, no running out the clock) and foul like real coaches; "Never foul" and "Always foul when trailing" change only the defense; "Random" picks uniformly among legal actions.

**Gain of the optimal policy by the team's margin at entry** (percentage points of win probability per close game):

| Margin | -6 | -5 | -4 | -3 | -2 | -1 | +0 | +1 | +2 | +3 | +4 | +5 | +6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Gain | 2.2 | 2.8 | 3.4 | 4.2 | 5.0 | 5.6 | 6.4 | 6.1 | 5.7 | 4.9 | 3.8 | 2.8 | 1.9 |
| 95% CI | 2.1-2.5 | 2.5-3.2 | 3.2-3.8 | 4.1-4.5 | 4.7-5.3 | 5.3-6.0 | 5.9-6.8 | 5.8-6.6 | 5.3-6.1 | 4.6-5.2 | 3.6-4.0 | 2.7-3.0 | 1.9-2.0 |

## 2. Where coaches leave wins on the table

Every labeled decision in a clutch possession (last 2:00 of the 4th quarter or overtime, margin within 6) is scored against the optimal action in the same state. Its *regret* is Q\*(best) - Q\*(chosen): the win probability that choice gave up if the team plays optimally afterward. Summed, regrets are expected wins lost.

| | Wins lost per team per 82 games | 95% CI |
|---|---|---|
| All decisions | 1.11 | 1.06 to 1.18 |
| With the ball | 0.73 | 0.69 to 0.80 |
| On defense | 0.37 | 0.35 to 0.40 |

On clear decisions (the best action beats the next by at least 1%), coaches chose differently from the optimal policy 47% of the time with the ball (n = 9,151) and 10% on defense (n = 27,836).

The two headline numbers measure the same thing in two ways: section 1 simulates the coach policy forward from 2:00, while this section sums regrets over the decisions coaches really made, including possessions in overtime and games that only became close after 2:00. In an exact model the two agree (the performance-difference identity); here they are 1.23 and 1.11 wins.

![where wins are lost](figures/regret_map.png)

### The ten costliest situations

| Side | Margin | Time left | Decisions | Differ from optimal | Main mistake (share of the cell's loss) | Wins lost per team per 82 | 95% CI |
|---|---|---|---|---|---|---|---|
| defense | +3 | 0-5 s | 482 | 85% | defend instead of foul (100%) | 0.077 | 0.067 to 0.088 |
| defense | +3 | 6-12 s | 561 | 70% | defend instead of foul (100%) | 0.051 | 0.044 to 0.059 |
| offense | -1 | 13-24 s | 279 | 41% | hold3 instead of shoot2 (38%) | 0.046 | 0.037 to 0.056 |
| offense | +0 | 25-36 s | 379 | 67% | hold2 instead of shoot2 (54%) | 0.039 | 0.031 to 0.049 |
| defense | -1 | 13-24 s | 408 | 79% | foul instead of defend (99%) | 0.039 | 0.031 to 0.045 |
| offense | +0 | 13-24 s | 293 | 88% | hold3 instead of shoot2 (62%) | 0.038 | 0.030 to 0.045 |
| offense | -1 | 0-5 s | 190 | 51% | shoot3 instead of shoot2 (96%) | 0.036 | 0.026 to 0.044 |
| offense | +0 | 0-5 s | 318 | 54% | shoot3 instead of shoot2 (94%) | 0.035 | 0.029 to 0.043 |
| offense | +0 | 37-60 s | 595 | 52% | hold2 instead of shoot2 (38%) | 0.031 | 0.026 to 0.038 |
| defense | -2 | 13-24 s | 394 | 81% | foul instead of defend (99%) | 0.031 | 0.026 to 0.036 |

### Classic end-of-game decisions

| Situation | Decisions | Option | Coaches chose it | Optimal in | Avg regret per decision | Wins lost per team per 82 | 95% CI |
|---|---|---|---|---|---|---|---|
| Up 3, defending, 10 s or less | 900 | foul | 24% | 100% | 3.73 pp | 0.116 | 0.102 to 0.131 |
| Down 3, ball, 20-30 s | 284 | 3 | 57% | 99% | 0.42 pp | 0.004 | 0.002 to 0.007 |
| Down 2, ball, 12 s or less | 544 | 3 | 56% | 0% | 0.52 pp | 0.010 | 0.005 to 0.024 |
| Down 1, ball, 24 s or less | 713 | 3 | 29% | 0% | 4.44 pp | 0.109 | 0.091 to 0.127 |
| Tied, ball, 25-40 s | 473 | hold | 49% | 0% | 2.71 pp | 0.044 | 0.036 to 0.055 |
| Up 1-3, ball, 25-40 s | 959 | hold | 67% | 43% | 0.68 pp | 0.022 | 0.018 to 0.029 |
| Down 1-3, defending, 25-60 s | 3,063 | foul | 9% | 1% | 0.14 pp | 0.015 | 0.012 to 0.018 |
| Down 4-6, defending, 60 s or less | 6,354 | foul | 48% | 32% | 0.04 pp | 0.010 | 0.008 to 0.011 |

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
| Clutch shot decisions that were 3s | 47% (n = 336) | 42% (n = 8,989) |
| Held for the last shot when tied or ahead, 24 s or more left | 44% (n = 124) | 48% (n = 3,536) |
| Fouled when trailing on defense, last 60 s | 40% (n = 141) | 43% (n = 3,604) |

| Warriors clutch shot decisions | Value | 95% CI |
|---|---|---|
| Actually took a 3 | 47% | |
| Optimal says 3, league rates | 33% | 25 to 41% |
| Optimal says 3, Warriors rates | 34% | 25 to 43% |

| Warriors | Value | 95% CI |
|---|---|---|
| Win % at 2:00 playing like real coaches (Warriors rates) | 52.4% | 46.1 to 58.2% |
| Win % at 2:00, Warriors-specific optimal policy | 56.6% | 50.2 to 62.4% |
| Wins per 82 from the Warriors-specific policy | +1.31 | +1.08 to +1.60 |
| Decision states where the Warriors' best action differs from the league's | 0.8% | 0.1 to 3.3% |
| Wins per 82 lost by following the league policy instead (one-step) | 0.000 | 0.000 to 0.012 |
| Wins lost per 82 by real Warriors decisions | 1.19 | 0.90 to 1.59 |
| League average over the same seasons | 1.06 | 0.98 to 1.15 |

The Warriors reached a close state at 2:00 in 38% of their regular-season games (94 of 246).

## Caveats

- **Inside the simulator.** The optimal policy is optimal for the fitted model, and each bootstrap refit re-optimizes for its own model, so the gains are upper bounds on what a real team would get. Model error (calibration was within 1.5 pp on the holdout season) is of the same order as many of the per-decision gaps.
- **Selection bias on 3s.** Make rates come from the shots teams chose to take. Teams take a 3 when a decent one is available; a policy that demands more 3s would get worse looks than the measured rate. This biases the model toward 3s where it recommends them.
- **Selection bias on timing.** The same applies to tempo: quick shots are often taken because a good look appeared, and held shots end in late, contested attempts. The simulator measures them separately (a held 2 goes in about 40% of the time against 54% for other clutch 2s), which is why it prefers shooting now to holding when tied. Part of that gap is the look, not the timing.
- **No-shot event.** With a few seconds left, a team that needs to score often can't get a shot off (62% of possessions that start with under 2 s left, 4% with 4-5 s, 2% with 6-8 s). The simulator applies that to every policy alike, so the optimal agent gets no credit for avoiding it; a trailing team's possession that ends without a shot is not scored as a decision.
- **Shrinkage.** Team rates are pulled toward the league, so team-specific policies are conservative: they shift less than the raw team rates would suggest.
- **What the actions leave out.** Who shoots, the matchup, timeouts, play calls and court position are not modeled; a "shoot 2" in the model is an average clutch 2, and both shot types are always available. With a couple of seconds left that is not true: a 70-foot heave is a 3 by necessity, so the "shoot3 instead of shoot2" losses in the last 5 seconds are partly an artifact. Decisions the labeler cannot identify (turnovers, fouls that end a possession before a choice) are not scored.
- **Labels.** Decisions come from the play-by-play labeler (hand-audited: 97-100% precision by class on 135 possessions, audit/label_audit.csv).
