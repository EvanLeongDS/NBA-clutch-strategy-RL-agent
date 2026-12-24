# Simulator v2 validation (week 5)

**Result: PASS**

Same test as v1 (results/VALIDATION.md): the first possession inside the last 2:00 of the 4th quarter with the score within 6, both teams following the empirical coach policy, predicted win probability against who won. v2 plays each game with the ten players actually on the floor. 432 held-out games (2025-26; 0.502 won by the team with the ball) and a random 800 of the games it was fit on. Lineups were recovered for 99.8% of held-out games; the rest use league-average players.

| Prediction | Mean | Off by | Brier, held out | Log loss, held out | Brier, fit games |
|---|---|---|---|---|---|
| Simulator v2, real lineups | 0.487 | -1.5 pp | 0.1563 | 0.4747 | 0.1645 |
| Simulator v2, average lineups | 0.487 | -1.6 pp | 0.1570 | 0.4769 | 0.1651 |
| Simulator v1 | 0.486 | -1.6 pp | 0.1570 | 0.4767 | 0.1651 |
| Historical lookup by margin | 0.495 | -0.7 pp | 0.1572 | 0.4783 | 0.1643 |

Checks:

- ✅ Mean win rate within 2 percentage points
- ✅ Brier score no worse than the lookup baseline (+0.005)
- ✅ At least 80% of margin rows inside the 95% interval
- ✅ With average lineups, agrees with v1 within 1 point on average
- ✅ Every possession: mean win rate within 2 percentage points
- ✅ Every possession: log loss no worse than a lookup by margin and clock (+0.005)
- ✅ Every possession: at least 90% of situations inside the 95% interval
- ✅ All seasons: no situation with 200+ possessions off by more than 5 points
- ✅ All seasons: the value of at least 80% of choices inside the 95% interval

With average lineups, v2 is +0.00 points from v1 on average over all real entry states (0.50 in absolute value), although it models possessions differently.

Knowing the lineups changes the held-out Brier score by -0.7 thousandths (95% interval -2.0 to +0.5; negative is better).

![calibration](figures/validation2_calibration.png)

## By margin (2025-26)

|   margin |   games |   actual |   ci_lo |   ci_hi |    v2 |    v1 | inside_ci   |
|---------:|--------:|---------:|--------:|--------:|------:|------:|:------------|
|       -6 |      40 |    0.05  |   0.014 |   0.165 | 0.071 | 0.069 | True        |
|       -5 |      38 |    0.158 |   0.074 |   0.304 | 0.114 | 0.11  | True        |
|       -4 |      38 |    0.105 |   0.042 |   0.241 | 0.182 | 0.172 | True        |
|       -3 |      41 |    0.463 |   0.321 |   0.613 | 0.254 | 0.251 | False       |
|       -2 |      38 |    0.368 |   0.234 |   0.527 | 0.349 | 0.344 | True        |
|       -1 |      40 |    0.35  |   0.221 |   0.505 | 0.458 | 0.453 | True        |
|        0 |      28 |    0.464 |   0.295 |   0.642 | 0.562 | 0.564 | True        |
|        1 |      40 |    0.725 |   0.572 |   0.839 | 0.658 | 0.663 | True        |
|        2 |      32 |    0.781 |   0.612 |   0.89  | 0.754 | 0.76  | True        |
|        3 |      18 |    0.889 |   0.672 |   0.969 | 0.832 | 0.838 | True        |
|        4 |      33 |    0.939 |   0.804 |   0.983 | 0.896 | 0.898 | True        |
|        5 |      22 |    0.909 |   0.722 |   0.975 | 0.932 | 0.936 | True        |
|        6 |      24 |    1     |   0.862 |   1     | 0.965 | 0.967 | True        |

## At every possession

The same test for every labeled possession of the last 2:00, 4,819 of them in the held-out season. Mean difference -0.0 pp; log loss 0.3413 against 0.3446 for a lookup by margin and clock; 93% of the 30 situations inside the real rate's 95% interval.

All seasons, simulator / real win rate (✱: outside the 95% interval; 2025-26 was not used in the fit):

| team with the ball   | 1-5 s       | 6-12 s      | 13-23 s     | 24-35 s     | 36-60 s     | 61-120 s    |
|:---------------------|:------------|:------------|:------------|:------------|:------------|:------------|
| down 4-6             | 0% / 0%     | 1% / 1%     | 2% / 2%     | 3% / 3%     | 6% / 6%     | 10% / 11% ✱ |
| down 1-3             | 12% / 9% ✱  | 18% / 19%   | 21% / 21%   | 27% / 27%   | 30% / 31%   | 34% / 34%   |
| tied                 | 59% / 58%   | 64% / 64%   | 62% / 62%   | 59% / 61%   | 59% / 58%   | 57% / 56%   |
| up 1-3               | 99% / 98% ✱ | 94% / 94%   | 92% / 92%   | 88% / 86% ✱ | 83% / 82% ✱ | 77% / 77%   |
| up 4-6               | 100% / 100% | 100% / 100% | 100% / 100% | 99% / 99%   | 98% / 97% ✱ | 95% / 95%   |

## For every choice

How often the teams that made a choice went on to win, against the model's value of that choice (for shots: at the second they were taken), with both teams playing like real coaches afterward. All seasons; 91% of the 53 rows are inside the 95% interval.

| Side | Situation | Choice | Possessions | Real win rate (95% interval) | Simulator |
|---|---|---|---|---|---|
| defense | down 1-3, 24-60 s | do not foul | 2,784 | 17.1% (15.8–18.6) | 15.5% ✱ |
| defense | down 1-3, 24-60 s | foul | 333 | 8.7% (6.1–12.2) | 10.1% |
| defense | down 1-3, shot clock off | do not foul | 28 | 0.0% (0.0–12.1) | 0.7% |
| defense | down 1-3, shot clock off | foul | 3,206 | 6.1% (5.4–7.0) | 5.8% |
| defense | down 4-6, 24-60 s | do not foul | 1,611 | 2.2% (1.6–3.0) | 1.9% |
| defense | down 4-6, 24-60 s | foul | 1,196 | 1.3% (0.8–2.2) | 1.0% |
| defense | down 4-6, shot clock off | do not foul | 462 | 0.0% (0.0–0.8) | 0.0% |
| defense | down 4-6, shot clock off | foul | 2,387 | 0.2% (0.1–0.4) | 0.2% |
| defense | up 3, last 12 s | do not foul | 847 | 93.9% (92.0–95.3) | 93.8% |
| defense | up 3, last 12 s | foul | 260 | 94.6% (91.2–96.8) | 93.3% |
| offense | ahead, 24-60 s | hold, then a 2 | 1,293 | 88.9% (87.0–90.5) | 90.4% |
| offense | ahead, 24-60 s | hold, then a 3 | 726 | 88.6% (86.0–90.7) | 89.9% |
| offense | ahead, 24-60 s | shoot a 2 | 1,181 | 88.9% (87.0–90.6) | 90.5% |
| offense | ahead, 24-60 s | shoot a 3 | 425 | 85.6% (82.0–88.7) | 87.3% |
| offense | ahead, 61-120 s | hold, then a 2 | 2,188 | 86.6% (85.1–88.0) | 86.8% |
| offense | ahead, 61-120 s | hold, then a 3 | 1,251 | 86.3% (84.3–88.1) | 86.9% |
| offense | ahead, 61-120 s | shoot a 2 | 2,712 | 86.3% (84.9–87.5) | 85.9% |
| offense | ahead, 61-120 s | shoot a 3 | 1,274 | 84.7% (82.6–86.6) | 84.3% |
| offense | down 1-2, 24-60 s | shoot a 2 | 1,354 | 37.0% (34.5–39.6) | 37.7% |
| offense | down 1-2, 24-60 s | shoot a 3 | 566 | 35.7% (31.9–39.7) | 35.2% |
| offense | down 1-2, 61-120 s | shoot a 2 | 1,744 | 42.1% (39.8–44.4) | 41.0% |
| offense | down 1-2, 61-120 s | shoot a 3 | 917 | 37.9% (34.9–41.1) | 40.2% |
| offense | down 1-2, last 23 s | hold, then a 2 | 102 | 27.5% (19.7–36.8) | 30.5% |
| offense | down 1-2, last 23 s | hold, then a 3 | 67 | 29.9% (20.2–41.7) | 24.8% |
| offense | down 1-2, last 23 s | shoot a 2 | 787 | 32.5% (29.3–35.9) | 34.0% |
| offense | down 1-2, last 23 s | shoot a 3 | 363 | 27.0% (22.7–31.8) | 26.4% |
| offense | down 3, 24-60 s | shoot a 2 | 479 | 19.2% (15.9–23.0) | 15.8% ✱ |
| offense | down 3, 24-60 s | shoot a 3 | 441 | 17.7% (14.4–21.5) | 17.2% |
| offense | down 3, 61-120 s | shoot a 2 | 846 | 26.8% (24.0–29.9) | 24.6% |
| offense | down 3, 61-120 s | shoot a 3 | 584 | 23.6% (20.4–27.2) | 24.2% |
| offense | down 3, last 23 s | hold, then a 3 | 61 | 6.6% (2.6–15.7) | 9.4% |
| offense | down 3, last 23 s | shoot a 2 | 197 | 11.2% (7.5–16.3) | 8.9% |
| offense | down 3, last 23 s | shoot a 3 | 617 | 10.0% (7.9–12.7) | 10.7% |
| offense | down 4-6, 24-60 s | shoot a 2 | 1,364 | 6.3% (5.1–7.7) | 5.0% ✱ |
| offense | down 4-6, 24-60 s | shoot a 3 | 1,392 | 4.5% (3.6–5.7) | 4.6% |
| offense | down 4-6, 61-120 s | shoot a 2 | 2,177 | 12.7% (11.4–14.2) | 11.0% ✱ |
| offense | down 4-6, 61-120 s | shoot a 3 | 1,480 | 11.2% (9.7–12.9) | 10.8% |
| offense | down 4-6, last 23 s | hold, then a 2 | 22 | 0.0% (0.0–14.9) | 0.5% |
| offense | down 4-6, last 23 s | hold, then a 3 | 37 | 2.7% (0.5–13.8) | 0.6% |
| offense | down 4-6, last 23 s | shoot a 2 | 861 | 1.4% (0.8–2.4) | 1.6% |
| offense | down 4-6, last 23 s | shoot a 3 | 2,030 | 1.5% (1.0–2.1) | 1.3% |
| offense | tied, 24-60 s | hold, then a 2 | 297 | 61.3% (55.6–66.6) | 60.2% |
| offense | tied, 24-60 s | hold, then a 3 | 158 | 60.8% (53.0–68.0) | 61.4% |
| offense | tied, 24-60 s | shoot a 2 | 434 | 60.6% (55.9–65.1) | 61.8% |
| offense | tied, 24-60 s | shoot a 3 | 163 | 72.4% (65.1–78.7) | 61.1% ✱ |
| offense | tied, 61-120 s | hold, then a 2 | 284 | 55.6% (49.8–61.3) | 56.1% |
| offense | tied, 61-120 s | hold, then a 3 | 177 | 60.5% (53.1–67.4) | 58.8% |
| offense | tied, 61-120 s | shoot a 2 | 652 | 56.6% (52.8–60.3) | 58.5% |
| offense | tied, 61-120 s | shoot a 3 | 334 | 57.8% (52.4–63.0) | 59.0% |
| offense | tied, last 23 s | hold, then a 2 | 196 | 62.8% (55.8–69.2) | 66.5% |
| offense | tied, last 23 s | hold, then a 3 | 99 | 62.6% (52.8–71.5) | 61.1% |
| offense | tied, last 23 s | shoot a 2 | 205 | 71.7% (65.2–77.4) | 70.7% |
| offense | tied, last 23 s | shoot a 3 | 125 | 56.8% (48.0–65.2) | 61.2% |
