# Simulator validation

**Result: PASS**

For every real game, the first possession that starts inside the last 2:00 of the 4th quarter with the score within 6 is replayed in the simulator from its actual clock, margin and fouls to give, with both teams following the empirical coach policy. The predicted win probability for the team with the ball is compared with what actually happened. The 2025-26 season was held out of fitting.

| | Held out | Fit seasons |
|---|---|---|
| Games | 432 | 3,970 |
| Actual win rate (team with the ball) | 0.502 | 0.518 |
| Simulator win rate | 0.486 | 0.507 |
| Difference | -1.6 pp | -1.1 pp |
| Brier score: simulator | 0.1570 | 0.1608 |
| Brier score: historical lookup | 0.1572 | 0.1603 |
| Log loss: simulator / lookup | 0.4767 / 0.4783 | 0.4931 / 0.4909 |

Checks (on the held-out season unless stated otherwise):

- ✅ Mean win rate within 2 percentage points
- ✅ Brier score no worse than the lookup baseline (+0.005)
- ✅ At least 80% of margin rows inside the 95% interval
- ✅ Every possession: mean win rate within 2 percentage points
- ✅ Every possession: log loss no worse than a lookup by margin and clock (+0.005)
- ✅ Every possession: at least 90% of situations inside the 95% interval
- ✅ All seasons: no situation with 200+ possessions off by more than 5 points
- ✅ All seasons: the value of at least 80% of choices inside the 95% interval

![calibration](figures/validation_calibration.png)

## By margin (2025-26)

|   margin |   games |   actual |   ci_lo |   ci_hi |   predicted |   baseline | inside_ci   |
|---------:|--------:|---------:|--------:|--------:|------------:|-----------:|:------------|
|       -6 |      40 |    0.05  |   0.014 |   0.165 |       0.069 |      0.082 | True        |
|       -5 |      38 |    0.158 |   0.074 |   0.304 |       0.11  |      0.141 | True        |
|       -4 |      38 |    0.105 |   0.042 |   0.241 |       0.172 |      0.219 | True        |
|       -3 |      41 |    0.463 |   0.321 |   0.613 |       0.251 |      0.265 | False       |
|       -2 |      38 |    0.368 |   0.234 |   0.527 |       0.344 |      0.322 | True        |
|       -1 |      40 |    0.35  |   0.221 |   0.505 |       0.453 |      0.423 | True        |
|        0 |      28 |    0.464 |   0.295 |   0.642 |       0.564 |      0.61  | True        |
|        1 |      40 |    0.725 |   0.572 |   0.839 |       0.663 |      0.716 | True        |
|        2 |      32 |    0.781 |   0.612 |   0.89  |       0.76  |      0.767 | True        |
|        3 |      18 |    0.889 |   0.672 |   0.969 |       0.838 |      0.838 | True        |
|        4 |      33 |    0.939 |   0.804 |   0.983 |       0.898 |      0.867 | True        |
|        5 |      22 |    0.909 |   0.722 |   0.975 |       0.936 |      0.915 | True        |
|        6 |      24 |    1     |   0.862 |   1     |       0.967 |      0.953 | True        |

## At every possession

The same test for every labeled possession of the last 2:00, 4,819 of them in the held-out season. Mean difference -0.1 pp; log loss 0.3414 against 0.3446 for a lookup by margin and clock; 97% of the 30 situations inside the real rate's 95% interval.

All seasons, simulator / real win rate (✱: outside the 95% interval; 2025-26 was not used in the fit):

| team with the ball   | 1-5 s       | 6-12 s      | 13-23 s     | 24-35 s     | 36-60 s     | 61-120 s    |
|:---------------------|:------------|:------------|:------------|:------------|:------------|:------------|
| down 4-6             | 0% / 0%     | 1% / 1%     | 2% / 2%     | 3% / 3%     | 5% / 6% ✱   | 10% / 11% ✱ |
| down 1-3             | 10% / 9%    | 17% / 19%   | 21% / 21%   | 26% / 27%   | 29% / 31%   | 33% / 34%   |
| tied                 | 57% / 58%   | 63% / 64%   | 62% / 62%   | 60% / 61%   | 59% / 58%   | 57% / 56%   |
| up 1-3               | 99% / 98% ✱ | 94% / 94%   | 92% / 92%   | 89% / 86% ✱ | 84% / 82% ✱ | 78% / 77%   |
| up 4-6               | 100% / 100% | 100% / 100% | 100% / 100% | 99% / 99%   | 98% / 97% ✱ | 95% / 95%   |

## For every choice

How often the teams that made a choice went on to win, against the model's value of that choice (for shots: at the second they were taken), with both teams playing like real coaches afterward. All seasons; 87% of the 53 rows are inside the 95% interval.

| Side | Situation | Choice | Possessions | Real win rate (95% interval) | Simulator |
|---|---|---|---|---|---|
| defense | down 1-3, 24-60 s | do not foul | 2,784 | 17.1% (15.8–18.6) | 15.0% ✱ |
| defense | down 1-3, 24-60 s | foul | 333 | 8.7% (6.1–12.2) | 9.7% |
| defense | down 1-3, shot clock off | do not foul | 28 | 0.0% (0.0–12.1) | 0.2% |
| defense | down 1-3, shot clock off | foul | 3,206 | 6.1% (5.4–7.0) | 5.6% |
| defense | down 4-6, 24-60 s | do not foul | 1,611 | 2.2% (1.6–3.0) | 1.8% |
| defense | down 4-6, 24-60 s | foul | 1,196 | 1.3% (0.8–2.2) | 0.9% |
| defense | down 4-6, shot clock off | do not foul | 462 | 0.0% (0.0–0.8) | 0.0% |
| defense | down 4-6, shot clock off | foul | 2,387 | 0.2% (0.1–0.4) | 0.2% |
| defense | up 3, last 12 s | do not foul | 847 | 93.9% (92.0–95.3) | 93.4% |
| defense | up 3, last 12 s | foul | 260 | 94.6% (91.2–96.8) | 93.1% |
| offense | ahead, 24-60 s | hold, then a 2 | 1,293 | 88.9% (87.0–90.5) | 90.7% ✱ |
| offense | ahead, 24-60 s | hold, then a 3 | 726 | 88.6% (86.0–90.7) | 90.2% |
| offense | ahead, 24-60 s | shoot a 2 | 1,181 | 88.9% (87.0–90.6) | 91.1% ✱ |
| offense | ahead, 24-60 s | shoot a 3 | 425 | 85.6% (82.0–88.7) | 87.7% |
| offense | ahead, 61-120 s | hold, then a 2 | 2,188 | 86.6% (85.1–88.0) | 87.3% |
| offense | ahead, 61-120 s | hold, then a 3 | 1,251 | 86.3% (84.3–88.1) | 87.2% |
| offense | ahead, 61-120 s | shoot a 2 | 2,712 | 86.3% (84.9–87.5) | 86.6% |
| offense | ahead, 61-120 s | shoot a 3 | 1,274 | 84.7% (82.6–86.6) | 84.8% |
| offense | down 1-2, 24-60 s | shoot a 2 | 1,354 | 37.0% (34.5–39.6) | 37.4% |
| offense | down 1-2, 24-60 s | shoot a 3 | 566 | 35.7% (31.9–39.7) | 34.6% |
| offense | down 1-2, 61-120 s | shoot a 2 | 1,744 | 42.1% (39.8–44.4) | 40.7% |
| offense | down 1-2, 61-120 s | shoot a 3 | 917 | 37.9% (34.9–41.1) | 39.7% |
| offense | down 1-2, last 23 s | hold, then a 2 | 102 | 27.5% (19.7–36.8) | 31.2% |
| offense | down 1-2, last 23 s | hold, then a 3 | 67 | 29.9% (20.2–41.7) | 22.6% |
| offense | down 1-2, last 23 s | shoot a 2 | 787 | 32.5% (29.3–35.9) | 32.5% |
| offense | down 1-2, last 23 s | shoot a 3 | 363 | 27.0% (22.7–31.8) | 24.3% |
| offense | down 3, 24-60 s | shoot a 2 | 479 | 19.2% (15.9–23.0) | 15.3% ✱ |
| offense | down 3, 24-60 s | shoot a 3 | 441 | 17.7% (14.4–21.5) | 17.2% |
| offense | down 3, 61-120 s | shoot a 2 | 846 | 26.8% (24.0–29.9) | 24.0% |
| offense | down 3, 61-120 s | shoot a 3 | 584 | 23.6% (20.4–27.2) | 23.6% |
| offense | down 3, last 23 s | hold, then a 3 | 61 | 6.6% (2.6–15.7) | 9.8% |
| offense | down 3, last 23 s | shoot a 2 | 197 | 11.2% (7.5–16.3) | 8.6% |
| offense | down 3, last 23 s | shoot a 3 | 617 | 10.0% (7.9–12.7) | 11.4% |
| offense | down 4-6, 24-60 s | shoot a 2 | 1,364 | 6.3% (5.1–7.7) | 4.9% ✱ |
| offense | down 4-6, 24-60 s | shoot a 3 | 1,392 | 4.5% (3.6–5.7) | 4.4% |
| offense | down 4-6, 61-120 s | shoot a 2 | 2,177 | 12.7% (11.4–14.2) | 10.6% ✱ |
| offense | down 4-6, 61-120 s | shoot a 3 | 1,480 | 11.2% (9.7–12.9) | 10.4% |
| offense | down 4-6, last 23 s | hold, then a 2 | 22 | 0.0% (0.0–14.9) | 0.4% |
| offense | down 4-6, last 23 s | hold, then a 3 | 37 | 2.7% (0.5–13.8) | 0.5% |
| offense | down 4-6, last 23 s | shoot a 2 | 861 | 1.4% (0.8–2.4) | 1.6% |
| offense | down 4-6, last 23 s | shoot a 3 | 2,030 | 1.5% (1.0–2.1) | 1.2% |
| offense | tied, 24-60 s | hold, then a 2 | 297 | 61.3% (55.6–66.6) | 60.9% |
| offense | tied, 24-60 s | hold, then a 3 | 158 | 60.8% (53.0–68.0) | 61.6% |
| offense | tied, 24-60 s | shoot a 2 | 434 | 60.6% (55.9–65.1) | 62.9% |
| offense | tied, 24-60 s | shoot a 3 | 163 | 72.4% (65.1–78.7) | 61.3% ✱ |
| offense | tied, 61-120 s | hold, then a 2 | 284 | 55.6% (49.8–61.3) | 56.7% |
| offense | tied, 61-120 s | hold, then a 3 | 177 | 60.5% (53.1–67.4) | 58.8% |
| offense | tied, 61-120 s | shoot a 2 | 652 | 56.6% (52.8–60.3) | 59.4% |
| offense | tied, 61-120 s | shoot a 3 | 334 | 57.8% (52.4–63.0) | 59.4% |
| offense | tied, last 23 s | hold, then a 2 | 196 | 62.8% (55.8–69.2) | 66.2% |
| offense | tied, last 23 s | hold, then a 3 | 99 | 62.6% (52.8–71.5) | 61.1% |
| offense | tied, last 23 s | shoot a 2 | 205 | 71.7% (65.2–77.4) | 66.5% |
| offense | tied, last 23 s | shoot a 3 | 125 | 56.8% (48.0–65.2) | 61.1% |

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
