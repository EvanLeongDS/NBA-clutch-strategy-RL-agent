# The optimal policy

Exact backward induction over every state in the last two minutes (time, margin, possession, fouls to give). The agent picks the action with the highest win probability; the opponent follows the coach policy estimated from 2016-17 to 2024-25.

![optimal policy](figures/optimal_policy.png)

Panels (a) and (b) show the agent's choice when it has the ball and the defense doesn't foul; (c) and (d) show whether it should foul when the opponent has the ball. Faded cells are near-ties, where the choice matters little.

## Key situations

Win probability for the agent if it plays optimally from here, against the same team following the coach policy from here.

| Situation | Optimal | Win % (optimal) | Win % (coach) | Gain | Action values | Coaches did |
|---|---|---|---|---|---|---|
| Tied, ball, 20 s | **shoot2** | 64.2% | 61.7% | +2.5 pp | shoot2 0.641, hold2 0.636, hold3 0.602, shoot3 0.599, run_out 0.509 | hold2 48%, hold3 35%, shoot3 9%, shoot2 8% |
| Tied, ball, 40 s | **shoot2** | 62.7% | 60.1% | +2.6 pp | shoot2 0.627, shoot3 0.611, hold3 0.611, hold2 0.596 | shoot2 53%, shoot3 22%, hold2 16%, hold3 9% |
| Up 1, ball, 40 s | **shoot2** | 78.9% | 76.3% | +2.7 pp | shoot2 0.788, hold2 0.777, hold3 0.775, shoot3 0.755 | shoot2 34%, hold2 30%, hold3 23%, shoot3 13% |
| Up 3, ball, 30 s | **hold2** | 96.9% | 95.8% | +1.0 pp | hold2 0.970, hold3 0.968, shoot2 0.962, shoot3 0.953 | hold2 38%, hold3 29%, shoot2 27%, shoot3 7% |
| Down 1, ball, 15 s | **shoot2** | 42.3% | 37.2% | +5.2 pp | shoot2 0.423, hold2 0.370, shoot3 0.344, hold3 0.254, run_out 0.031 | shoot2 52%, hold2 22%, shoot3 15%, hold3 12% |
| Down 2, ball, 30 s | **hold3** | 27.2% | 25.2% | +2.1 pp | hold3 0.272, shoot2 0.263, shoot3 0.262, hold2 0.207 | shoot2 66%, shoot3 33% |
| Down 2, ball, 8 s | **shoot3** | 20.1% | 19.4% | +0.7 pp | shoot3 0.200, hold3 0.193, shoot2 0.190, hold2 0.185, run_out 0.006 | shoot2 54%, shoot3 46% |
| Down 3, ball, 30 s | **shoot3** | 14.5% | 12.6% | +1.9 pp | shoot3 0.145, hold3 0.138, shoot2 0.125, hold2 0.081 | shoot3 59%, shoot2 40% |
| Down 3, ball, 8 s | **shoot3** | 8.8% | 8.2% | +0.7 pp | shoot3 0.090, hold3 0.086, shoot2 0.026, hold2 0.021, run_out 0.000 | shoot3 89%, shoot2 11% |
| Down 5, ball, 40 s | **shoot3** | 4.6% | 3.6% | +0.9 pp | shoot3 0.046, shoot2 0.039, hold3 0.028, hold2 0.021 | shoot2 58%, shoot3 42% |
| Up 3, defense, 10 s | **defend** | 92.8% | 91.6% | +1.2 pp | defend 0.928, foul 0.920 | defend 55%, foul 45% |
| Up 3, defense, 5 s | **foul** | 95.8% | 93.4% | +2.4 pp | foul 0.958, defend 0.921 | defend 52%, foul 48% |
| Up 2, defense, 10 s | **defend** | 80.7% | 79.5% | +1.2 pp | defend 0.807, foul 0.753 | defend 99%, foul 1% |
| Down 1, defense, 30 s | **defend** | 22.3% | 19.8% | +2.5 pp | defend 0.223, foul 0.203 | defend 91%, foul 9% |
| Down 2, defense, 30 s | **defend** | 11.2% | 10.3% | +0.8 pp | defend 0.112, foul 0.103 | defend 84%, foul 16% |
| Down 3, defense, 40 s | **defend** | 6.9% | 5.8% | +1.1 pp | defend 0.069, foul 0.066 | defend 85%, foul 15% |
| Down 4, defense, 40 s | **foul** | 3.2% | 2.4% | +0.8 pp | foul 0.032, defend 0.028 | defend 63%, foul 37% |
| Down 6, defense, 60 s | **foul** | 1.3% | 0.9% | +0.4 pp | foul 0.013, defend 0.012 | defend 80%, foul 20% |
| Tied, defense, 12 s, foul to give | **defend** | 39.8% | 38.7% | +1.1 pp | defend 0.398, foul 0.379 | defend 96%, foul 4% |

Action values are win probabilities if the agent takes that action now and plays optimally afterward. Offensive actions are shoot2, shoot3, hold2, hold3, run_out; defensive actions are defend, foul. "Coaches did" is the smoothed empirical mix at that time and margin (actions under 5% omitted).
