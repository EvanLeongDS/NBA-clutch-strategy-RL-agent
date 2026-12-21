# The optimal policy

Exact backward induction over every state in the last two minutes (time, margin, possession, fouls to give). The agent picks the action with the highest win probability; the opponent follows the coach policy estimated from 2016-17 to 2024-25.

![optimal policy](figures/optimal_policy.png)

Panels (a) and (b) show the agent's choice when it has the ball and the defense doesn't foul; (c) and (d) show whether it should foul when the opponent has the ball. Faded cells are near-ties, where the choice matters little.

## Key situations

Win probability for the agent if it plays optimally from here, against the same team following the coach policy from here.

| Situation | Optimal | Win % (optimal) | Win % (coach) | Gain | Action values | Coaches did |
|---|---|---|---|---|---|---|
| Tied, ball, 20 s | **shoot2** | 68.8% | 62.8% | +6.0 pp | shoot2 0.687, hold2 0.682, shoot3 0.618, hold3 0.603, run_out 0.507 | hold2 48%, hold3 34%, shoot3 9%, shoot2 8% |
| Tied, ball, 40 s | **shoot2** | 66.6% | 59.9% | +6.7 pp | shoot2 0.666, shoot3 0.633, hold2 0.628, hold3 0.626 | shoot2 51%, shoot3 23%, hold3 13%, hold2 13% |
| Up 1, ball, 40 s | **shoot2** | 82.4% | 76.9% | +5.5 pp | shoot2 0.824, hold2 0.822, hold3 0.814, shoot3 0.796 | shoot2 38%, hold2 30%, hold3 17%, shoot3 15% |
| Up 3, ball, 30 s | **hold2** | 98.7% | 96.9% | +1.8 pp | hold2 0.986, hold3 0.985, shoot2 0.982, shoot3 0.974 | hold2 39%, hold3 28%, shoot2 26%, shoot3 6% |
| Down 1, ball, 15 s | **shoot2** | 48.4% | 37.6% | +10.7 pp | shoot2 0.484, hold2 0.397, shoot3 0.379, hold3 0.246, run_out 0.030 | shoot2 51%, hold2 22%, shoot3 14%, hold3 11% |
| Down 2, ball, 30 s | **shoot2** | 29.0% | 24.8% | +4.2 pp | shoot2 0.290, hold3 0.276, shoot3 0.276, hold2 0.226 | shoot2 71%, shoot3 29% |
| Down 2, ball, 8 s | **shoot2** | 21.7% | 18.7% | +3.0 pp | shoot2 0.217, shoot3 0.208, hold2 0.203, hold3 0.193, run_out 0.011 | hold2 41%, hold3 33%, shoot2 14%, shoot3 12% |
| Down 3, ball, 30 s | **shoot3** | 15.4% | 11.4% | +3.9 pp | shoot3 0.153, hold3 0.142, shoot2 0.137, hold2 0.085 | shoot3 52%, shoot2 48% |
| Down 3, ball, 8 s | **shoot3** | 8.9% | 6.5% | +2.4 pp | shoot3 0.095, hold3 0.087, shoot2 0.044, hold2 0.024, run_out 0.000 | hold3 44%, shoot3 39%, shoot2 11%, hold2 5% |
| Down 5, ball, 40 s | **shoot3** | 4.3% | 2.6% | +1.8 pp | shoot3 0.043, shoot2 0.034, hold3 0.029, hold2 0.019 | shoot2 51%, shoot3 49% |
| Up 3, defense, 10 s | **foul** | 96.4% | 92.7% | +3.8 pp | foul 0.965, defend 0.942 | defend 68%, foul 32% |
| Up 3, defense, 5 s | **foul** | 99.2% | 94.3% | +4.9 pp | foul 0.992, defend 0.938 | defend 67%, foul 33% |
| Up 2, defense, 10 s | **defend** | 83.7% | 80.9% | +2.8 pp | defend 0.838, foul 0.781 | defend 100%, foul 0% |
| Down 1, defense, 30 s | **defend** | 24.8% | 18.7% | +6.1 pp | defend 0.247, foul 0.196 | defend 89%, foul 11% |
| Down 2, defense, 30 s | **defend** | 11.9% | 9.0% | +2.8 pp | defend 0.119, foul 0.090 | defend 91%, foul 9% |
| Down 3, defense, 40 s | **defend** | 7.4% | 5.0% | +2.3 pp | defend 0.073, foul 0.057 | defend 94%, foul 6% |
| Down 4, defense, 40 s | **defend** | 2.9% | 1.7% | +1.2 pp | defend 0.029, foul 0.024 | defend 87%, foul 13% |
| Down 6, defense, 60 s | **defend** | 1.1% | 0.5% | +0.6 pp | defend 0.011, foul 0.009 | defend 87%, foul 13% |
| Tied, defense, 12 s, foul to give | **defend** | 41.1% | 37.1% | +4.0 pp | defend 0.411, foul 0.398 | defend 98%, foul 2% |

Action values are win probabilities if the agent takes that action now and plays optimally afterward. Offensive actions are shoot2, shoot3, hold2, hold3, run_out; defensive actions are defend, foul. "Coaches did" is the smoothed empirical mix at that time and margin (actions under 5% omitted).
