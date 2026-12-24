# Which coaches decide best in the last two minutes?

**The ranking runs from Taylor Jenkins to Jason Kidd, but the gap between them is only 0.1 wins per season.** All coaches leave far more on the table together (about 0.6 wins per team per season against always making the best choice) than they differ from each other.

81,777 decisions from 2016-17 through 2026-12-22, playoffs included, all from the last 2:00 of the 4th quarter or overtime with the score within 6. 84% were right, meaning within a quarter point of win probability of the best action. The dashboard's *Team report* and *Coach rankings* pages show the same numbers for any range of seasons.

## How the score works

1. Each decision costs the win probability it gave up against the best action, in the exact Phase 1 model.
2. That is compared with what the average coach of the same season gives up in the same situations. Nobody is marked down for hard situations, or for coaching when the league shot fewer 3s.
3. The result is pulled toward 0, the more so the fewer close games a coach has, and scaled to 82 games. +0.10 means a tenth of a win per season better than average.

## How far to trust it

- **Over a career there is a real difference between coaches, but a modest one.** Splitting every coach's games into two random halves, the halves correlate 0.35 (47 coaches with at least 40 close games in each half). Pure luck would give 0.
- **Only 12 of 63 stand out** with at least 90% confidence. Better than average: Taylor Jenkins, Dave Joerger, Scott Brooks, Kenny Atkinson, Quin Snyder, Michael Malone. Worse: Steve Kerr, Tyronn Lue, Luke Walton, Chris Finch, Mike D'Antoni, Jason Kidd.
- **One season says almost nothing.** For 2025-26 alone, 2 of 30 coaches stand out.
- **A second model broadly agrees.** Scored in simulator v2, the ranks correlate 0.91, and 6 of the top 10 are the same.

## Ranking

Coaches with at least 40 close games.

| Rank | Coach | Teams | Score | 95% range | Right choices | Close games | Rank in model v2 |
|---|---|---|---|---|---|---|---|
| 1 | Taylor Jenkins | MEM, MIL | +0.08 | +0.01 to +0.14 | 85% | 198 | 1 |
| 2 | Dave Joerger | SAC | +0.06 | -0.01 to +0.14 | 87% | 130 | 2 |
| 3 | Scott Brooks | WAS | +0.05 | -0.02 to +0.11 | 85% | 197 | 4 |
| 4 | Kenny Atkinson | BKN, CLE | +0.04 | -0.02 to +0.11 | 85% | 247 | 3 |
| 5 | Mike Brown | SAC, NYK | +0.04 | -0.03 to +0.11 | 84% | 159 | 14 |
| 6 | Willie Green | NOP | +0.04 | -0.03 to +0.11 | 85% | 137 | 5 |
| 7 | Quin Snyder | UTA, ATL | +0.04 | -0.02 to +0.09 | 84% | 358 | 13 |
| 8 | Terry Stotts | POR | +0.04 | -0.03 to +0.10 | 84% | 198 | 18 |
| 9 | Michael Malone | DEN | +0.04 | -0.02 to +0.09 | 84% | 352 | 10 |
| 10 | Jeff Hornacek | NYK | +0.03 | -0.05 to +0.11 | 83% | 73 | 20 |
| 11 | Doc Rivers | LAC, PHI, MIL | +0.03 | -0.02 to +0.09 | 85% | 351 | 6 |
| 12 | Billy Donovan | OKC, CHI | +0.03 | -0.03 to +0.08 | 84% | 386 | 22 |
| 13 | Darvin Ham | LAL | +0.03 | -0.05 to +0.10 | 83% | 80 | 7 |
| 14 | Alvin Gentry | NOP, SAC | +0.02 | -0.04 to +0.09 | 85% | 194 | 17 |
| 15 | Fred Hoiberg | CHI | +0.02 | -0.06 to +0.09 | 86% | 94 | 12 |
| 16 | Mitch Johnson | SAS | +0.02 | -0.06 to +0.10 | 84% | 86 | 11 |
| 17 | Doug Christie | SAC | +0.02 | -0.06 to +0.10 | 85% | 60 | 9 |
| 18 | Ime Udoka | BOS, HOU | +0.02 | -0.05 to +0.08 | 84% | 179 | 39 |
| 19 | Jim Boylen | CHI | +0.02 | -0.06 to +0.10 | 87% | 59 | 15 |
| 20 | Gregg Popovich | SAS | +0.01 | -0.05 to +0.07 | 84% | 287 | 24 |
| 21 | Charles Lee | CHA | +0.01 | -0.07 to +0.09 | 83% | 77 | 32 |
| 22 | Erik Spoelstra | MIA | +0.01 | -0.04 to +0.06 | 83% | 422 | 8 |
| 23 | Darko Rajakovic | TOR | +0.01 | -0.06 to +0.08 | 84% | 116 | 31 |
| 24 | Earl Watson | PHX | +0.01 | -0.07 to +0.09 | 82% | 41 | 41 |
| 25 | Dwane Casey | TOR, DET | +0.01 | -0.05 to +0.07 | 84% | 253 | 34 |
| 26 | Tom Thibodeau | MIN, NYK | +0.01 | -0.05 to +0.06 | 84% | 294 | 21 |
| 27 | Steve Clifford | CHA, ORL | +0.01 | -0.05 to +0.07 | 84% | 249 | 25 |
| 28 | Stephen Silas | HOU | +0.01 | -0.07 to +0.08 | 86% | 88 | 26 |
| 29 | Tiago Splitter | POR, CHI | +0.00 | -0.08 to +0.09 | 85% | 53 | 35 |
| 30 | Will Hardy | UTA | +0.00 | -0.06 to +0.07 | 84% | 156 | 19 |
| 31 | Stan Van Gundy | DET, NOP | +0.00 | -0.07 to +0.08 | 85% | 109 | 30 |
| 32 | Mike Budenholzer | ATL, MIL, PHX | -0.00 | -0.06 to +0.06 | 83% | 275 | 16 |
| 33 | Nick Nurse | TOR, PHI | -0.00 | -0.06 to +0.05 | 83% | 332 | 42 |
| 34 | Jamahl Mosley | ORL, NOP | -0.00 | -0.07 to +0.06 | 84% | 199 | 37 |
| 35 | Monty Williams | PHX, DET | -0.00 | -0.07 to +0.06 | 85% | 183 | 36 |
| 36 | Brett Brown | PHI | -0.00 | -0.07 to +0.07 | 86% | 160 | 33 |
| 37 | Brian Keefe | WAS | -0.00 | -0.08 to +0.07 | 84% | 72 | 43 |
| 38 | Tuomas Iisalo | MEM | -0.00 | -0.09 to +0.08 | 81% | 55 | 29 |
| 39 | Joe Mazzulla | BOS | -0.00 | -0.07 to +0.06 | 80% | 161 | 23 |
| 40 | Steve Nash | BKN | -0.01 | -0.08 to +0.07 | 80% | 85 | 38 |
| 41 | J.B. Bickerstaff | MEM, CLE, DET | -0.01 | -0.07 to +0.05 | 84% | 325 | 46 |
| 42 | Chauncey Billups | POR | -0.01 | -0.08 to +0.06 | 83% | 132 | 47 |
| 43 | Mark Daigneault | OKC | -0.01 | -0.08 to +0.05 | 82% | 226 | 40 |
| 44 | Nate McMillan | IND, ATL | -0.01 | -0.08 to +0.05 | 85% | 252 | 28 |
| 45 | James Borrego | CHA, NOP | -0.02 | -0.09 to +0.05 | 83% | 164 | 27 |
| 46 | JJ Redick | LAL | -0.02 | -0.10 to +0.06 | 83% | 83 | 48 |
| 47 | Jacque Vaughn | BKN | -0.02 | -0.10 to +0.06 | 81% | 62 | 54 |
| 48 | Jordi Fernandez | BKN | -0.03 | -0.10 to +0.05 | 81% | 76 | 45 |
| 49 | Wes Unseld Jr. | WAS | -0.03 | -0.10 to +0.05 | 82% | 93 | 49 |
| 50 | Rick Carlisle | DAL, IND | -0.03 | -0.08 to +0.02 | 84% | 412 | 53 |
| 51 | Lloyd Pierce | ATL | -0.03 | -0.11 to +0.05 | 81% | 88 | 50 |
| 52 | Ryan Saunders | MIN | -0.03 | -0.11 to +0.05 | 83% | 69 | 52 |
| 53 | Frank Vogel | ORL, LAL, PHX | -0.03 | -0.10 to +0.03 | 83% | 208 | 44 |
| 54 | David Fizdale | MEM, NYK | -0.04 | -0.11 to +0.04 | 85% | 95 | 60 |
| 55 | Steve Kerr | GSW | -0.04 | -0.09 to +0.01 | 83% | 379 | 56 |
| 56 | Jordan Ott | PHX | -0.04 | -0.12 to +0.04 | 80% | 47 | 51 |
| 57 | David Adelman | DEN | -0.04 | -0.12 to +0.04 | 83% | 64 | 57 |
| 58 | Brad Stevens | BOS | -0.04 | -0.10 to +0.02 | 83% | 218 | 59 |
| 59 | Tyronn Lue | CLE, LAC | -0.05 | -0.10 to +0.01 | 84% | 328 | 62 |
| 60 | Luke Walton | LAL, SAC | -0.05 | -0.12 to +0.01 | 82% | 191 | 61 |
| 61 | Chris Finch | MIN | -0.06 | -0.12 to +0.00 | 83% | 241 | 63 |
| 62 | Mike D'Antoni | HOU | -0.06 | -0.13 to +0.01 | 83% | 154 | 55 |
| 63 | Jason Kidd | MIL, DAL | -0.06 | -0.12 to -0.00 | 84% | 274 | 58 |

## Caveats

- The coach gets the credit or the blame for whatever the team did, including players who did not follow the play. Who was on the floor is not taken into account.
- Decisions are judged by the model's averages. A coach who left the script for a good reason, such as a hot hand or a mismatch, still loses points.
- Possessions that start with under 4 seconds left are not scored, on either side. There is no time to choose.
- A team that is ahead with the shot clock off and shoots is compared with keeping the ball from that second on, which usually means being fouled, and not with running out the clock untouched. Its shot is priced by kind, as such shots went from 2016-17 to 2025-26: nearly every dunk goes in, while about a third of layups draw a foul and two thirds of the rest go in when the lead is 1 or 2.
- A team that is behind with the shot clock off counts as fouling unless it let the clock run for 8 seconds (4 in the last 10) without a foul. A steal or an early shot before the foul came is part of going after the ball, and the models count it that way too.
- Holding for the last shot is judged by how held possessions went. Some of those are teams that looked for a shot early and found nothing, so holding may look a little worse than it is.
- The cost of a decision ignores how the play ended and how much the game mattered.
- Head coaches come from the coaching changes on Wikipedia's season pages, dated to the first game ([coaches.csv](../src/clutch/features/coaches.csv)), and were checked against the technical fouls called on coaches in the play-by-play. A head coach who misses games through illness keeps them.
