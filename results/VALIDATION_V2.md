# Simulator v2 validation (week 5)

**Result: PASS**

Same test as v1 (results/VALIDATION.md): the first possession inside the last 2:00 of the 4th quarter with the score within 6, both teams following the empirical coach policy, predicted win probability against who won. v2 plays each game with the ten players actually on the floor. 432 held-out games (2025-26; 0.502 won by the team with the ball) and a random 800 of the games it was fit on. Lineups were recovered for 99.8% of held-out games; the rest use league-average players.

| Prediction | Mean | Off by | Brier, held out | Log loss, held out | Brier, fit games |
|---|---|---|---|---|---|
| Simulator v2, real lineups | 0.488 | -1.4 pp | 0.1561 | 0.4740 | 0.1644 |
| Simulator v2, average lineups | 0.488 | -1.5 pp | 0.1568 | 0.4764 | 0.1650 |
| Simulator v1 | 0.488 | -1.5 pp | 0.1568 | 0.4762 | 0.1650 |
| Historical lookup by margin | 0.495 | -0.7 pp | 0.1572 | 0.4783 | 0.1643 |

Checks:

- ✅ Mean win rate within 2 percentage points
- ✅ Brier score no worse than the lookup baseline (+0.005)
- ✅ At least 80% of margin rows inside the 95% interval
- ✅ With average lineups, agrees with v1 within 1 point on average

With average lineups, v2 is +0.00 points from v1 on average over all real entry states (0.21 in absolute value), although it models possessions differently.

Knowing the lineups changes the held-out Brier score by -0.8 thousandths (95% interval -2.1 to +0.6; negative is better).

![calibration](figures/validation2_calibration.png)

## By margin (2025-26)

|   margin |   games |   actual |   ci_lo |   ci_hi |    v2 |    v1 | inside_ci   |
|---------:|--------:|---------:|--------:|--------:|------:|------:|:------------|
|       -6 |      40 |    0.05  |   0.014 |   0.165 | 0.068 | 0.069 | True        |
|       -5 |      38 |    0.158 |   0.074 |   0.304 | 0.11  | 0.11  | True        |
|       -4 |      38 |    0.105 |   0.042 |   0.241 | 0.179 | 0.172 | True        |
|       -3 |      41 |    0.463 |   0.321 |   0.613 | 0.258 | 0.259 | False       |
|       -2 |      38 |    0.368 |   0.234 |   0.527 | 0.352 | 0.35  | True        |
|       -1 |      40 |    0.35  |   0.221 |   0.505 | 0.461 | 0.457 | True        |
|        0 |      28 |    0.464 |   0.295 |   0.642 | 0.563 | 0.561 | True        |
|        1 |      40 |    0.725 |   0.572 |   0.839 | 0.66  | 0.661 | True        |
|        2 |      32 |    0.781 |   0.612 |   0.89  | 0.758 | 0.759 | True        |
|        3 |      18 |    0.889 |   0.672 |   0.969 | 0.834 | 0.836 | True        |
|        4 |      33 |    0.939 |   0.804 |   0.983 | 0.898 | 0.898 | True        |
|        5 |      22 |    0.909 |   0.722 |   0.975 | 0.935 | 0.936 | True        |
|        6 |      24 |    1     |   0.862 |   1     | 0.967 | 0.968 | True        |
