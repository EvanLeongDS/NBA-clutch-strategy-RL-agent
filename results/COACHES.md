# Which coaches decide best in the last two minutes?

**The ranking runs from Taylor Jenkins to Luke Walton, but the gap between them is only 0.2 wins per season.** All coaches leave far more on the table together (about 0.9 wins per team per season against always making the best choice) than they differ from each other.

81,590 decisions from 2016-17 through 2026-12-22, playoffs included, all from the last 2:00 of the 4th quarter or overtime with the score within 6. 80% were right, meaning within a quarter point of win probability of the best action. The dashboard's *Team report* and *Coach rankings* pages show the same numbers for any range of seasons.

## How the score works

1. Each decision costs the win probability it gave up against the best action, in the exact Phase 1 model.
2. That is compared with what the average coach of the same season gives up in the same situations. Nobody is marked down for hard situations, or for coaching when the league shot fewer 3s.
3. The result is pulled toward 0, the more so the fewer close games a coach has, and scaled to 82 games. +0.10 means a tenth of a win per season better than average.

## How far to trust it

- **Over a career there is a real difference between coaches, but a modest one.** Splitting every coach's games into two random halves, the halves correlate 0.34 (46 coaches with at least 40 close games in each half). Pure luck would give 0.
- **Only 11 of 63 stand out** with at least 90% confidence. Better than average: Taylor Jenkins, Dave Joerger, Kenny Atkinson, Scott Brooks. Worse: Steve Kerr, Tyronn Lue, Jason Kidd, Brad Stevens, Chris Finch, Mike D'Antoni, Luke Walton.
- **One season says almost nothing.** For 2025-26 alone, 1 of 30 coaches stand out.
- **A second model broadly agrees.** Scored in simulator v2, the ranks correlate 0.93, and 7 of the top 10 are the same.

## Ranking

Coaches with at least 40 close games.

| Rank | Coach | Teams | Score | 95% range | Right choices | Close games | Rank in model v2 |
|---|---|---|---|---|---|---|---|
| 1 | Taylor Jenkins | MEM, MIL | +0.09 | +0.00 to +0.17 | 83% | 198 | 1 |
| 2 | Dave Joerger | SAC | +0.08 | -0.01 to +0.18 | 84% | 130 | 2 |
| 3 | Kenny Atkinson | BKN, CLE | +0.07 | -0.01 to +0.16 | 82% | 247 | 4 |
| 4 | Scott Brooks | WAS | +0.07 | -0.01 to +0.16 | 81% | 197 | 3 |
| 5 | Jeff Hornacek | NYK | +0.05 | -0.05 to +0.15 | 81% | 73 | 10 |
| 6 | Mitch Johnson | SAS | +0.05 | -0.05 to +0.15 | 81% | 86 | 7 |
| 7 | Ime Udoka | BOS, HOU | +0.05 | -0.04 to +0.13 | 80% | 179 | 19 |
| 8 | Dwane Casey | TOR, DET | +0.04 | -0.04 to +0.12 | 82% | 253 | 13 |
| 9 | Quin Snyder | UTA, ATL | +0.04 | -0.03 to +0.11 | 81% | 358 | 14 |
| 10 | Fred Hoiberg | CHI | +0.04 | -0.06 to +0.14 | 83% | 94 | 6 |
| 11 | Doc Rivers | LAC, PHI, MIL | +0.04 | -0.04 to +0.11 | 81% | 350 | 12 |
| 12 | Willie Green | NOP | +0.04 | -0.06 to +0.13 | 81% | 137 | 9 |
| 13 | Terry Stotts | POR | +0.04 | -0.05 to +0.12 | 82% | 198 | 18 |
| 14 | Tiago Splitter | POR, CHI | +0.03 | -0.08 to +0.14 | 82% | 53 | 26 |
| 15 | Michael Malone | DEN | +0.03 | -0.04 to +0.10 | 81% | 352 | 15 |
| 16 | Jim Boylen | CHI | +0.03 | -0.08 to +0.13 | 82% | 59 | 11 |
| 17 | Joe Mazzulla | BOS | +0.03 | -0.06 to +0.12 | 80% | 161 | 29 |
| 18 | Darvin Ham | LAL | +0.02 | -0.08 to +0.12 | 81% | 80 | 5 |
| 19 | Doug Christie | SAC | +0.02 | -0.08 to +0.13 | 79% | 60 | 8 |
| 20 | Darko Rajakovic | TOR | +0.02 | -0.08 to +0.12 | 80% | 116 | 16 |
| 21 | Tom Thibodeau | MIN, NYK | +0.02 | -0.06 to +0.10 | 81% | 294 | 23 |
| 22 | Charles Lee | CHA | +0.02 | -0.08 to +0.12 | 80% | 77 | 37 |
| 23 | Earl Watson | PHX | +0.02 | -0.09 to +0.13 | 82% | 41 | 34 |
| 24 | Steve Nash | BKN | +0.02 | -0.09 to +0.12 | 78% | 85 | 45 |
| 25 | Mike Brown | SAC, NYK | +0.02 | -0.07 to +0.10 | 80% | 160 | 22 |
| 26 | Alvin Gentry | NOP, SAC | +0.01 | -0.07 to +0.10 | 81% | 194 | 17 |
| 27 | Billy Donovan | OKC, CHI | +0.01 | -0.06 to +0.08 | 80% | 386 | 24 |
| 28 | Monty Williams | PHX, DET | +0.01 | -0.08 to +0.10 | 82% | 183 | 44 |
| 29 | Gregg Popovich | SAS | +0.01 | -0.07 to +0.09 | 81% | 286 | 20 |
| 30 | Erik Spoelstra | MIA | +0.01 | -0.06 to +0.08 | 81% | 421 | 25 |
| 31 | Brett Brown | PHI | +0.01 | -0.08 to +0.10 | 83% | 160 | 36 |
| 32 | Stephen Silas | HOU | +0.00 | -0.10 to +0.10 | 81% | 88 | 28 |
| 33 | Mike Budenholzer | ATL, MIL, PHX | +0.00 | -0.08 to +0.08 | 81% | 275 | 21 |
| 34 | Will Hardy | UTA | +0.00 | -0.09 to +0.09 | 80% | 156 | 27 |
| 35 | Tuomas Iisalo | MEM | -0.00 | -0.11 to +0.10 | 81% | 55 | 32 |
| 36 | Chauncey Billups | POR | -0.00 | -0.10 to +0.09 | 78% | 132 | 31 |
| 37 | Nick Nurse | TOR, PHI | -0.00 | -0.08 to +0.07 | 79% | 332 | 38 |
| 38 | Steve Clifford | CHA, ORL | -0.00 | -0.08 to +0.08 | 80% | 249 | 30 |
| 39 | Brian Keefe | WAS | -0.01 | -0.11 to +0.10 | 79% | 72 | 46 |
| 40 | Stan Van Gundy | DET, NOP | -0.01 | -0.11 to +0.08 | 82% | 109 | 33 |
| 41 | Jamahl Mosley | ORL, NOP | -0.01 | -0.10 to +0.07 | 79% | 199 | 39 |
| 42 | Jacque Vaughn | BKN | -0.01 | -0.12 to +0.09 | 81% | 62 | 51 |
| 43 | Mark Daigneault | OKC | -0.03 | -0.11 to +0.06 | 77% | 226 | 40 |
| 44 | J.B. Bickerstaff | MEM, CLE, DET | -0.03 | -0.10 to +0.05 | 80% | 326 | 43 |
| 45 | JJ Redick | LAL | -0.03 | -0.13 to +0.07 | 81% | 83 | 42 |
| 46 | Rick Carlisle | DAL, IND | -0.03 | -0.10 to +0.04 | 80% | 413 | 50 |
| 47 | Ryan Saunders | MIN | -0.03 | -0.13 to +0.07 | 80% | 69 | 49 |
| 48 | Frank Vogel | ORL, LAL, PHX | -0.03 | -0.12 to +0.05 | 80% | 208 | 41 |
| 49 | James Borrego | CHA, NOP | -0.03 | -0.12 to +0.06 | 79% | 163 | 35 |
| 50 | David Fizdale | MEM, NYK | -0.04 | -0.14 to +0.06 | 80% | 95 | 53 |
| 51 | Lloyd Pierce | ATL | -0.04 | -0.14 to +0.06 | 78% | 88 | 47 |
| 52 | Wes Unseld Jr. | WAS | -0.04 | -0.14 to +0.06 | 79% | 93 | 52 |
| 53 | Nate McMillan | IND, ATL | -0.05 | -0.13 to +0.03 | 80% | 252 | 48 |
| 54 | David Adelman | DEN | -0.05 | -0.15 to +0.06 | 78% | 64 | 58 |
| 55 | Jordi Fernandez | BKN | -0.05 | -0.15 to +0.06 | 76% | 76 | 54 |
| 56 | Steve Kerr | GSW | -0.05 | -0.12 to +0.02 | 80% | 379 | 59 |
| 57 | Jordan Ott | PHX | -0.05 | -0.16 to +0.06 | 78% | 47 | 57 |
| 58 | Tyronn Lue | CLE, LAC | -0.05 | -0.13 to +0.02 | 80% | 328 | 56 |
| 59 | Jason Kidd | MIL, DAL | -0.06 | -0.14 to +0.02 | 80% | 274 | 61 |
| 60 | Brad Stevens | BOS | -0.06 | -0.15 to +0.02 | 78% | 218 | 55 |
| 61 | Chris Finch | MIN | -0.07 | -0.15 to +0.01 | 79% | 243 | 62 |
| 62 | Mike D'Antoni | HOU | -0.07 | -0.16 to +0.02 | 80% | 154 | 60 |
| 63 | Luke Walton | LAL, SAC | -0.07 | -0.16 to +0.02 | 79% | 191 | 63 |

## Caveats

- The coach gets the credit or the blame for whatever the team did, including players who did not follow the play. Who was on the floor is not taken into account.
- Decisions are judged by the model's averages. A coach who left the script for a good reason, such as a hot hand or a mismatch, still loses points.
- Possessions that start with 3 seconds or less are not scored, on either side. There is no time to choose.
- A team that is ahead with the shot clock off and shoots is compared with keeping the ball from that second on, which usually means being fouled, and not with running out the clock untouched.
- A team that is behind with the shot clock off is expected to foul, because the leader can run out the clock. The Phase 1 and 2 models rate defending higher there, which is an artifact of the data: the teams that "defended" mostly got a steal or an early shot before they could foul. When neither happened within 8 seconds, teams down 1 to 3 won 0 of 24. The score corrects for this.
- The cost of a decision ignores how the play ended and how much the game mattered.
- Head coaches come from the coaching changes on Wikipedia's season pages, dated to the first game ([coaches.csv](../src/clutch/features/coaches.csv)), and were checked against the technical fouls called on coaches in the play-by-play. A head coach who misses games through illness keeps them.
