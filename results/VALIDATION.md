# Simulator validation

**Result: PASS**

For every real game, the first possession that starts inside the last 2:00 of the 4th quarter with the score within 6 is replayed in the simulator from its actual clock, margin and fouls to give, with both teams following the empirical coach policy. The predicted win probability for the team with the ball is compared with what actually happened. The 2025-26 season was held out of fitting.

| | Held out | Fit seasons |
|---|---|---|
| Games | 432 | 3,970 |
| Actual win rate (team with the ball) | 0.502 | 0.518 |
| Simulator win rate | 0.487 | 0.508 |
| Difference | -1.5 pp | -1.0 pp |
| Brier score: simulator | 0.1568 | 0.1609 |
| Brier score: historical lookup | 0.1572 | 0.1603 |
| Log loss: simulator / lookup | 0.4763 / 0.4783 | 0.4934 / 0.4909 |

Checks on the held-out season:

- ✅ Mean win rate within 2 percentage points
- ✅ Brier score no worse than the lookup baseline (+0.005)
- ✅ At least 80% of margin rows inside the 95% interval

![calibration](figures/validation_calibration.png)

## By margin (2025-26)

|   margin |   games |   actual |   ci_lo |   ci_hi |   predicted |   baseline | inside_ci   |
|---------:|--------:|---------:|--------:|--------:|------------:|-----------:|:------------|
|       -6 |      40 |    0.05  |   0.014 |   0.165 |       0.067 |      0.082 | True        |
|       -5 |      38 |    0.158 |   0.074 |   0.304 |       0.108 |      0.141 | True        |
|       -4 |      38 |    0.105 |   0.042 |   0.241 |       0.171 |      0.219 | True        |
|       -3 |      41 |    0.463 |   0.321 |   0.613 |       0.257 |      0.265 | False       |
|       -2 |      38 |    0.368 |   0.234 |   0.527 |       0.349 |      0.322 | True        |
|       -1 |      40 |    0.35  |   0.221 |   0.505 |       0.457 |      0.423 | True        |
|        0 |      28 |    0.464 |   0.295 |   0.642 |       0.562 |      0.61  | True        |
|        1 |      40 |    0.725 |   0.572 |   0.839 |       0.662 |      0.716 | True        |
|        2 |      32 |    0.781 |   0.612 |   0.89  |       0.761 |      0.767 | True        |
|        3 |      18 |    0.889 |   0.672 |   0.969 |       0.838 |      0.838 | True        |
|        4 |      33 |    0.939 |   0.804 |   0.983 |       0.899 |      0.867 | True        |
|        5 |      22 |    0.909 |   0.722 |   0.975 |       0.938 |      0.915 | True        |
|        6 |      24 |    1     |   0.862 |   1     |       0.969 |      0.953 | True        |

## Fitting data

Seasons 2016-17 to 2024-25, weighted by recency (half-life 3.0 seasons): 2016-17 0.16, 2017-18 0.20, 2018-19 0.25, 2019-20 0.32, 2020-21 0.40, 2021-22 0.50, 2022-23 0.63, 2023-24 0.79, 2024-25 1.00.

Games screened out before fitting:

| season   |   games |   failed_quality |   bubble |   used |
|:---------|--------:|-----------------:|---------:|-------:|
| 2016-17  |    1309 |                5 |        0 |   1304 |
| 2017-18  |    1312 |               31 |        0 |   1281 |
| 2018-19  |    1312 |                1 |        0 |   1311 |
| 2019-20  |    1142 |                0 |      171 |    971 |
| 2020-21  |    1165 |                2 |        0 |   1163 |
| 2021-22  |    1317 |                1 |        0 |   1316 |
| 2022-23  |    1314 |                2 |        0 |   1312 |
| 2023-24  |    1312 |                1 |        0 |   1311 |
| 2024-25  |    1314 |                1 |        0 |   1313 |
| 2025-26  |    1315 |                0 |        0 |   1315 |
