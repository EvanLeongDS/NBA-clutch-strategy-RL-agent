# The optimal policy

Exact backward induction over every state in the last two minutes (time, margin, possession, fouls to give). The agent picks the action with the highest win probability; the opponent follows the coach policy estimated from 2016-17 to 2025-26.

![optimal policy](figures/optimal_policy.png)

Panels (a) and (b) show the agent's choice when it has the ball and the defense doesn't foul; (c) and (d) show whether it should foul when the opponent has the ball. Faded cells are near-ties, where the choice matters little.

## Key situations

Win probability for the agent if it plays optimally from here, against the same team following the coach policy from here.

| Situation | Optimal | Win % (optimal) | Win % (coach) | Gain | Action values | Coaches did |
|---|---|---|---|---|---|---|
| Tied, ball, 20 s | **shoot2** | 67.2% | 61.7% | +5.6 pp | shoot2 0.672, hold2 0.654, shoot3 0.604, hold3 0.591, run_out 0.506 | hold2 49%, hold3 35%, shoot3 8%, shoot2 7% |
| Tied, ball, 40 s | **shoot2** | 65.5% | 59.9% | +5.6 pp | shoot2 0.655, shoot3 0.622, hold3 0.619, hold2 0.614 | shoot2 49%, shoot3 26%, hold2 13%, hold3 13% |
| Up 1, ball, 40 s | **shoot2** | 81.5% | 76.4% | +5.1 pp | shoot2 0.814, hold2 0.809, hold3 0.801, shoot3 0.784 | shoot2 36%, hold2 28%, hold3 21%, shoot3 15% |
| Up 3, ball, 30 s | **hold2** | 98.6% | 96.6% | +2.0 pp | hold2 0.985, hold3 0.984, shoot2 0.980, shoot3 0.970 | hold2 38%, hold3 29%, shoot2 27%, shoot3 6% |
| Down 1, ball, 15 s | **shoot2** | 45.4% | 37.6% | +7.9 pp | shoot2 0.454, hold2 0.367, shoot3 0.355, hold3 0.239, run_out 0.024 | shoot2 51%, hold2 24%, shoot3 13%, hold3 12% |
| Down 2, ball, 30 s | **shoot2** | 28.7% | 25.6% | +3.2 pp | shoot2 0.287, shoot3 0.273, hold3 0.265, hold2 0.217 | shoot2 73%, shoot3 27% |
| Down 2, ball, 8 s | **shoot2** | 20.0% | 19.5% | +0.6 pp | shoot2 0.200, shoot3 0.198, hold2 0.187, hold3 0.184, run_out 0.011 | shoot2 54%, shoot3 40% |
| Down 3, ball, 30 s | **shoot3** | 15.3% | 12.1% | +3.2 pp | shoot3 0.153, shoot2 0.145, hold3 0.141, hold2 0.080 | shoot2 51%, shoot3 49% |
| Down 3, ball, 8 s | **shoot3** | 7.4% | 6.5% | +1.0 pp | shoot3 0.088, hold3 0.082, shoot2 0.034, hold2 0.023, run_out 0.001 | shoot3 81%, shoot2 15% |
| Down 5, ball, 40 s | **shoot3** | 4.5% | 2.8% | +1.7 pp | shoot3 0.045, hold3 0.037, shoot2 0.036, hold2 0.024 | shoot3 51%, shoot2 49% |
| Up 3, defense, 10 s | **foul** | 96.6% | 92.5% | +4.1 pp | foul 0.966, defend 0.934 | defend 65%, foul 35% |
| Up 3, defense, 5 s | **foul** | 99.1% | 94.3% | +4.8 pp | foul 0.991, defend 0.932 | defend 66%, foul 34% |
| Up 2, defense, 10 s | **defend** | 80.9% | 79.0% | +1.9 pp | defend 0.809, foul 0.768 | defend 100%, foul 0% |
| Down 1, defense, 30 s | **defend** | 23.4% | 19.4% | +4.0 pp | defend 0.234, foul 0.196 | defend 82%, foul 18% |
| Down 2, defense, 30 s | **defend** | 11.7% | 9.6% | +2.1 pp | defend 0.117, foul 0.092 | defend 81%, foul 19% |
| Down 3, defense, 40 s | **defend** | 7.5% | 5.4% | +2.1 pp | defend 0.075, foul 0.058 | defend 95%, foul 5% |
| Down 4, defense, 40 s | **defend** | 3.0% | 1.9% | +1.2 pp | defend 0.030, foul 0.025 | defend 82%, foul 18% |
| Down 6, defense, 60 s | **defend** | 1.3% | 0.6% | +0.6 pp | defend 0.013, foul 0.010 | defend 86%, foul 14% |
| Tied, defense, 12 s, foul to give | **defend** | 41.3% | 37.7% | +3.6 pp | defend 0.413, foul 0.381 | defend 98%, foul 2% |

Action values are win probabilities if the agent takes that action now and plays optimally afterward. Offensive actions are shoot2, shoot3, hold2, hold3, run_out; defensive actions are defend, foul. "Coaches did" is the smoothed empirical mix at that time and margin (actions under 5% omitted).
