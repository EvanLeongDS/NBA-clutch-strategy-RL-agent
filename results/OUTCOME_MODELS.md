# Outcome models (week 4)

**7 of 7 models beat the league average on held-out log loss; for 5 of them the 95% interval excludes zero.**

Fit on 2016-17 to 2024-25, scored on 2025-26: last 2:00 of the 4th quarter and overtime, score within 6. Lower log loss is better. Every rating uses only games played before the one being predicted. "League average" is the lookup simulator v1 uses (for the last two rows, each of the five players equally likely). Intervals resample whole games.

| Model | Held-out rows | League average | Model | Gain (95% interval) | LightGBM |
|---|---|---|---|---|---|
| Shot goes in | 3,491 | 0.6459 | 0.6271 | +0.0188 (+0.0121 to +0.0254) | 0.6205 |
| Shooting foul | 3,831 | 0.2781 | 0.2741 | +0.0040 (+0.0006 to +0.0071) | 0.2752 |
| Offensive rebound | 1,776 | 0.6459 | 0.6421 | +0.0038 (-0.0006 to +0.0079) | 0.6412 |
| Turnover | 4,402 | 0.3742 | 0.3735 | +0.0006 (-0.0014 to +0.0027) | 0.3690 |
| Free throw | 2,991 | 0.5387 | 0.5240 | +0.0147 (+0.0086 to +0.0209) |  |
| Who shoots, from where | 3,144 | 2.2490 | 2.0165 | +0.2325 (+0.2104 to +0.2531) |  |
| Who gets fouled on purpose | 612 | 1.6094 | 1.5219 | +0.0875 (+0.0497 to +0.1234) |  |

LightGBM gets the same inputs plus the exact clock, seconds elapsed and margin. It is the check on whether the small models miss something. The simulator uses the small models because every effect can be read, and carries over to lineups that never played together.

Rebounds are fit without the final 3 seconds: a miss at the buzzer is logged as a default "team rebound" for the offense (83% in the last second, against about 33% earlier). Simulator v1 did not exclude these, so its offensive-rebound rates are a little high (38% after a 2, 35% after a 3).

## What the shot model learned

| Effect (log-odds) | |
|---|---|
| Shooter's own rating, 2s / 3s (1 = taken at face value) | 1.01 / 0.75 |
| Opponent's defense, 2s / 3s | 0.49 / 0.19 |
| Home rather than away | +0.022 |
| After a timeout, 2s / 3s | -0.052 / -0.111 |
| Down exactly 3 late (the defense knows a 3 is coming) | -0.280 |

Lineups are rebuilt from substitutions (`python -m clutch.features.lineups check` compares them with the official rotations for 150 random games: all five players match in 98.0% of team-possessions).
