# Project Plan: NBA End-of-Game Strategy Agent

An RL agent that learns what to do in the last 2 minutes of close NBA games (shoot a 2 or a 3, foul on purpose, or hold for the last shot), then checks real coaches' decisions against it.

The work comes in two phases:

- **Phase 1 (weeks 1–3):** a tabular model. It uses team-average rates, is solved exactly with value iteration and checked with Q-learning. The data lives in Azure Postgres and the dashboard is hosted on Azure.
- **Phase 2 (weeks 4–7):** a Deep Q-Network (DQN) on a richer simulator that knows who is on the floor, where shots come from, the shot clock, timeouts and defensive scheme. Training runs on Azure ML.

Phase 1 has to work and pass validation before Phase 2 starts. The tabular solution is the answer key for the DQN.

---

## 0. Setup (days 1–2)

**Local environment**
- Python 3.11, `uv` or `poetry` for dependencies, `ruff` + `pytest` + `pre-commit`.
- Postgres 16 in Docker (`docker-compose.yml`) for development, so you aren't paying for the cloud while you iterate. The same schema is deployed to Azure later, and the code switches between them through a `DATABASE_URL` environment variable.

**Azure account**
- Sign up for **Azure for Students** with your BU email. It gives $100 of credit and doesn't need a credit card.
- Create one resource group, `rg-nba-clutch`, so everything can be watched and deleted together.
- **Set a budget alert on day 1** (Cost Management → Budgets, alerts at $25, $50 and $75).
- **Request GPU quota now** (Azure ML, an NC-series T4 VM family, low-priority). Student subscriptions often start with 0 GPU quota and approval can take days. You won't need it until Phase 2.

**Repo layout**
```
nba-clutch-rl/
├── infra/                  # Bicep (or Terraform) for all Azure resources
├── sql/
│   ├── 01_schema.sql       # raw / staging / marts schemas
│   ├── 02_possessions.sql  # PBP → possessions
│   └── 03_rates.sql        # probability tables
├── src/clutch/
│   ├── ingest/             # nba_api pulls → Blob → Postgres
│   ├── parse/              # possession + state reconstruction
│   ├── sim/                # simulator (tabular + feature-rich)
│   ├── agents/             # value iteration, Q-learning, DQN
│   ├── eval/               # baselines, coach replay, case studies
│   └── app/                # Streamlit dashboard
├── tests/
├── notebooks/              # exploration only, nothing imported from here
├── results/                # generated figures + RESULTS.md
├── Dockerfile
└── .github/workflows/      # CI + deploy
```

---

## 1. Data engineering (week 1)

### 1.1 Ingestion

| Endpoint (`nba_api`) | Purpose |
|---|---|
| `LeagueGameFinder` | Game IDs for 10 seasons (2016-17 → 2025-26), regular season + playoffs (flagged by `season_type`) |
| `PlayByPlayV3` | Event-level PBP: clock, score, action type, player, description |
| `ShotChartDetail` | Shot x/y, distance and zone. Not needed for Phase 1, but pull it now while you're already ingesting |
| `GameRotation` | Who was on the floor when. Needed for player-level features in Phase 2 |
| `LeagueDashPlayerStats` / `PlayerDashboard*` | Season 3P%, FT% and usage per player |

**Practical notes**
- stats.nba.com rate-limits aggressively and **often blocks requests from cloud IPs (Azure/AWS/GCP)**. Do the bulk backfill **from your own machine** with a 0.6–1.0s delay, retries with backoff, and browser-like headers.
- Make ingestion **idempotent**: cache each game's raw JSON to disk keyed by `game_id`, and skip it if already there. A 5-season pull (~6,000 games × several endpoints) takes hours and *will* get interrupted.
- Upload raw JSON to **Azure Blob Storage** (`raw/pbp/{season}/{game_id}.json`). This is your "bronze" layer. You can always re-parse without re-hitting the API.

**Expected size:** roughly 35–40% of games are within 6 points at some point in the last 2 minutes, which gives ~2,000–2,500 qualifying games and **~20k–30k end-game possessions**. That is enough for league-wide rates but thin for rare states (e.g. "down 5, 8 seconds left"), so plan for smoothing (§1.4).

### 1.2 Database (Azure Database for PostgreSQL – Flexible Server)

- Tier: **Burstable B1ms**, 32 GB storage. New Azure accounts usually get 750 free hours/month of B1ms for 12 months; check that your student subscription qualifies. **Stop the server when you aren't using it.**
- Networking: allow only your IP plus "Azure services" (for the Container App). Enforce SSL.
- Keep the password in **Azure Key Vault**, not in the repo.

Three schemas (a medallion-style layout reads well on a resume):

```
raw.*      one row per PBP event, minimally cleaned (loaded from Blob)
staging.*  possessions, game states, labeled decisions
marts.*    probability tables the simulator reads
```

Optional: use **dbt-postgres** for the staging/marts layers. You get lineage docs and SQL tests for free, but it adds a learning curve. Skip it if week 1 is tight.

### 1.3 Possession and state reconstruction (the hardest part of week 1)

PBP data has events, not possessions. You have to build:

| Field | How |
|---|---|
| `seconds_left` | Parse the `PT01M23.40S` clock format. Keep tenths: under 24s, tenths matter |
| `margin` | From the offense's perspective: score_offense − score_defense |
| `possession` | Change on made FG (after the last FT), defensive rebound, turnover, or the final FT of a trip. Use `LAG`/`LEAD` window functions in SQL |
| `fouls_to_give` (each team) | Team fouls per period. **Rule:** a team enters the penalty on its 5th team foul of a quarter (4th in OT), *but* in the last 2:00 the 2nd foul inside the last 2 minutes triggers the penalty no matter what. So inside 2:00 this is effectively **0 or 1** for each team, which keeps the state small |
| `shot_clock` | Not in PBP; estimate it as 24 (or 14 after an offensive rebound or certain fouls) minus the time since possession started. It is "off" when `seconds_left < shot_clock` |
| `timeouts_left` | From timeout events. In the last 2:00, a timeout advances the ball to the frontcourt, which matters a lot |

**Labeling coaches' decisions** (the "action" taken in each real possession):

- **Shoot 2 / shoot 3:** from the shot type.
- **Intentional foul:** a defensive personal foul with no shot attempt, committed by the team that is trailing (or up 3 with under ~10s), within a few seconds of the inbound. Also look for the "take foul" designation in newer seasons.
- **Hold for last shot:** the shot is taken with `seconds_left` ≤ ~4 while the shot clock is off, or the offense uses ≥ 18s of the possession while leading.
- **Validate the labeler**: hand-label ~150 random possessions by watching the clips or reading the PBP, and report precision/recall for each action. Put this in the README. It is the kind of rigor reviewers notice.

### 1.4 Probability tables (SQL)

The tables the simulator reads, all in `marts`:

- `shot_make_rate(shot_type, time_bucket, margin_bucket)`: 2PT/3PT FG%. Late-clock and desperation shots are much worse than average, so condition on time.
- `shooting_foul_rate(shot_type)`: share of shots that draw a foul (2 or 3 FTs), plus the and-one rate.
- `ft_rate`: league FT% in the clutch (a team-level version comes in Phase 2).
- `oreb_rate(shot_type)`: offensive rebound rate after a miss. Long 3s carry long rebounds.
- `turnover_rate(time_bucket)`.
- `possession_duration(action, shot_clock_state)`: an **empirical distribution**, not a mean, of seconds used. The simulator samples from it.
- `intentional_foul_outcome`: seconds used to foul, and the FT% of the fouled player (league-average in Phase 1).

**Smoothing:** with sparse cells, shrink each rate toward its parent bucket (empirical Bayes / beta-binomial). Example: `rate_cell = (makes + k·rate_parent) / (attempts + k)`. Store the attempt counts so the simulator can report how confident it is.

**Tests:** row counts per season, no negative clocks, scores never decrease, every possession has exactly one terminal event, and the reconstructed final score equals the box-score final score for 100% of games.

---

## 2. Simulator (weeks 1–2)

### 2.1 Fix the state/action design first

As originally written, all four actions sat in one action set, but **a team only controls some of them at a time**:

- **On offense:** shoot 2, shoot 3, hold (run the clock and then shoot).
- **On defense:** play straight defense, or foul on purpose.

So each step, the agent's choices depend on whether it has the ball. The opponent's choices come from an **opponent policy**:

- **Phase 1 default:** the opponent follows the empirical (historical) policy for that state. This answers "what should a coach do against typical NBA behavior?"
- **Stretch goal:** a two-player zero-sum Markov game solved with **minimax value iteration**. Both teams play optimally, which is more defensible game-theoretically and makes a good README section ("does the advice change if the opponent is smart?").

### 2.2 Tabular state

| Variable | Range | Notes |
|---|---|---|
| `t` | 0–120 s, 1 s steps (0.5 s under 10 s optional) | |
| `margin` | −15 … +15 | Clip; a game can drift past ±6 during simulation |
| `possession` | agent / opponent | |
| `ftg_agent`, `ftg_opp` | {0, 1} | See the foul rule above |
| `shot_clock_off` | {0, 1} | 1 when t < 24 at the start of the possession |
| `timeout_avail` | {0, 1} | Optional in Phase 1 |

About 120 × 31 × 2 × 2 × 2 × 2 × 2 ≈ **120k states**, which is small.

**Key insight for the README:** time only moves forward, so the state graph is a DAG. Value iteration reduces to **backward induction in a single sweep**, from t = 0 up to t = 120. It is exact and runs in under a second. Say this explicitly.

**Overtime:** when the margin is 0 at t = 0, use a fixed win probability (~0.5, or the home team's OT win rate from the data) instead of simulating OT.

### 2.3 Transition model

For an offensive possession with action *a*:
1. Sample the seconds used from `possession_duration(a, …)`.
2. Sample whether there is a turnover.
3. Otherwise a shot: sample shooting foul → FTs, or make/miss → (and-one) → on a miss, sample the offensive rebound.
4. Update the score, flip possession, and update the fouls.

For an intentional foul: use ~2 seconds, then the opponent shoots 2 FTs (league clutch FT%), then possession flips.

### 2.4 Validation gate (no agent work until this passes)

1. **Replay real decisions**: for each real game state, run the simulator forward from that state with the *coach's observed* policy (or the empirical policy), and compare the simulated win probability to actual outcomes.
2. Report:
   - Overall win rate error: **within 2 pp** (your original target).
   - **Calibration by bucket** (time × margin × possession). An overall match can hide large errors in specific buckets. Plot predicted vs. actual with 95% CIs.
   - **Brier score** and log loss against a baseline (e.g. a logistic regression win-probability model on time and margin).
   - Distributions of simulated vs. real points per possession, possession length, and FT trips.
3. **Hold out** the most recent season: build the rates on the 9 earlier seasons (recency-weighted, half-life 3 seasons) and validate on 2025-26. Screen out games whose play-by-play fails quality checks, and the 2020 bubble (no home court), before fitting. Once the gate passes, refit with the holdout included for use on future games.

If it fails, the usual culprits are the possession-length distribution, missing and-ones and 3-point fouls, or the offensive rebound rate on intentional-foul misses.

---

## 3. Agents (week 2)

### 3.1 Value iteration / backward induction
- Output: `V(s)` (win probability) and `Q(s, a)` for every action, plus the optimal policy `π*(s)`.
- Tests: V ∈ [0, 1]; V is monotone in margin (more points ahead never hurts); at t = 0, V is 1, 0, or the OT value; down 4 with 2 seconds left gives V ≈ 0.

### 3.2 Q-learning
- Tabular, ε-greedy with decaying ε and a decaying learning rate, trained on sampled episodes from the simulator.
- **The point is to show convergence to the VI answer:** plot (a) policy agreement % with π* and (b) max |Q − Q*| against the number of episodes.
- States that are rarely visited will converge slowly. Show this with a heatmap of visit counts, which explains why the model-based solution is preferred when you have a model. That sets up Phase 2.

---

## 4. Evaluation (week 3)

### 4.1 Policies compared
| Policy | Description |
|---|---|
| Optimal (VI) | π* |
| Real coaches | Empirical policy: P(action \| state) from labeled data |
| Always 2 | |
| Always 3 | |
| Never foul | |
| Always foul when trailing | |
| Random | Uniform over legal actions |

### 4.2 Main results
1. **Overall gain:** mean win-probability gain of π* over coaches across the real distribution of end-game states, with **bootstrap 95% CIs**. Turn it into **wins per team per season** (e.g. "+0.4 wins/season"), which people find easier to understand.
2. **Where coaches leave wins on the table:** rank states by `visit_frequency × (V*(s) − V_coach(s))` so you highlight situations that are *both* common and costly. Classic candidates:
   - Up 3 with under ~10 seconds: foul or defend?
   - Down 3 with ~20–30 seconds: quick 2 or 3?
   - Down 2 on the last possession: go for the tie or the win?
   - Tied with ~30 seconds: hold for the last shot or push for a two-for-one?
   Show each as a heatmap: x = seconds left, y = margin, color = best action, with a second panel showing the win-probability gap.
3. **Warriors case study:** rerun the pipeline with Warriors-specific rates (3P%, FT%, OREB%) shrunk toward league average. Does the optimal policy shift toward 3s for a high-volume 3-point team? Compare it to what the Warriors actually did in close games.

### 4.3 Caveats to state up front
- The agent is evaluated **inside the simulator it was optimized for**, so its measured gains are an upper bound.
- **Selection bias:** coaches shoot 3s when the defense allows them. League-average rates treat every 3 as equal. A "coaches should shoot more 3s" result may partly be this artifact. Phase 2 addresses it in part with shot-quality features.
- Shrinkage toward the league average makes team-specific policies conservative.

---

## 5. Phase 1 deliverables (end of week 3)

- **GitHub repo:** README (problem, method diagram, key results, how to run), `pytest` suite running in GitHub Actions, and a `RESULTS.md` page with the heatmaps and tables.
- **Streamlit dashboard**:
  - Inputs: seconds left, margin, possession, fouls to give, timeout, and optionally team.
  - Outputs: the recommended action and a bar chart of win probability for each action, with a confidence band from the bootstrap.
  - A "real coaches" panel: what coaches actually did in this state, and how often.
  - Reads precomputed `Q(s, a)` tables (a parquet file or a Postgres table), so it needs no model at runtime and responds instantly.

---

## 6. Azure architecture

```
 your laptop ──(nba_api backfill)──► Azure Blob Storage (raw JSON)
                                           │
                                           ▼
                          Azure Container Apps Job (parse + load, nightly)
                                           │
                                           ▼
                      Azure Database for PostgreSQL (raw / staging / marts)
                         │                                  ▲
                         ▼                                  │
             Azure Machine Learning (Phase 2)          Key Vault (secrets,
             - DQN training on GPU spot cluster         via managed identity)
             - MLflow experiment tracking
             - model registry
                         │
                         ▼
             Azure Container Apps (Streamlit dashboard, scale-to-zero)
                         ▲
             Azure Container Registry ◄── GitHub Actions (CI/CD, OIDC login)
```

| Service | Why | Rough cost* |
|---|---|---|
| **Blob Storage** | Raw data lake (bronze layer) | < $1/mo |
| **PostgreSQL Flexible Server (B1ms)** | Main database | Free for 12 mo if eligible, else ~$15/mo + storage. **Stop it when idle** |
| **Container Apps** | Streamlit dashboard + nightly ingestion job; scales to zero | Within the free monthly grant at hobby traffic |
| **Container Registry (Basic)** | Docker images | ~$5/mo |
| **Key Vault** | DB password, no secrets in code | Pennies |
| **Azure ML** | Phase 2 GPU training, MLflow tracking, model registry | Spot T4 is ~a few tens of cents an hour; a few hours of training in total |
| **Bicep / Terraform** in `infra/` | All of this reproducible from one command | free |

*Check the Azure pricing calculator. Prices vary by region and change.

**Notes**
- **Nightly ingestion from the cloud may be blocked** by stats.nba.com (see §1.1). Build it, but if it fails, document it and keep the backfill local. Don't spend a week fighting it.
- Streamlit needs WebSockets. Container Apps handles this out of the box. On App Service you have to turn WebSockets on.
- Use **GitHub Actions + OIDC federated credentials** to deploy, so no Azure secrets live in GitHub.
- Tear down or stop resources at the end of each work session; Bicep makes rebuilding them cheap.

---

## 7. Phase 2: Deep Q-learning with situational detail (weeks 4–7)

### 7.1 Why a DQN is justified here
In the tabular model, all teams are average and all shots are equal. Real decisions depend on *who* is on the floor and *what* shot is available. Once you add those features, the state space is continuous and high-dimensional, so a table no longer works and function approximation is the natural next step. This gives a principled reason to use deep RL, which is what reviewers look for.

### 7.2 Richer state (feature vector)
| Group | Features |
|---|---|
| Game | seconds left, margin, possession, shot clock, timeouts each team, fouls to give each team, home/away |
| Offense personnel | on-floor players' (shrunk) 3P%, rim FG%, FT%, usage; best shooter's 3P%; whether the star is on the floor |
| Defense personnel | on-floor defenders' FT% (who you would foul), team defensive rating, rim protection proxy, opponent's worst FT shooter on the floor |
| Rebounding | team OREB% / DREB% |
| Defensive scheme | zone vs. man (see the caveat below), switching tendency |

### 7.3 Richer actions
- **Offense:** rim attempt, mid-range, corner 3, above-the-break 3, a choice of *who* shoots (star vs. best available), hold vs. two-for-one, call a timeout to advance the ball.
- **Defense:** straight up, foul a *specific* player (target the worst FT shooter), foul up 3 (timing), switch to zone.

### 7.4 Simulator v2: learned outcome models
Replace lookup tables with **models trained on the data**:
- `P(make | shooter, zone, shot clock, time pressure, defender context)`: logistic regression or LightGBM on `ShotChartDetail` + `GameRotation`, with player effects shrunk toward position averages.
- `P(OREB | shot zone, team OREB%)`, `P(TO | …)`, and FT% for each player (beta-binomial shrinkage, because FT samples are small).
- Possession-duration model conditional on the action.
- **Validation gate again**: simulator v2 must also match real win rates and calibration, *and* match simulator v1 once you average over the player features.

### 7.5 The zone-defense caveat
**Public NBA data does not label defensive schemes.** PBP and shot charts don't say "zone." Options, from best to cheapest:
1. **Synergy Sports** has possession-level play types, including zone. It is paid, but check whether BU's library or athletics department has access.
2. Use **team-level zone frequency** from public reporting as a team feature, rather than labeling each possession.
3. Treat scheme as a **scenario parameter**: model zone as a shift to the shot distribution (more 3 attempts, fewer rim attempts) and run a **sensitivity analysis** ("if the opponent plays zone, the optimal policy shifts like this"). This is honest and still interesting.

State in the README which option you chose and why.

### 7.6 DQN implementation
- Wrap simulator v2 as a **Gymnasium** environment (`ClutchEnv-v1`) with **action masking** for illegal actions (e.g. you can't foul when you have the ball).
- Algorithm: **Double DQN + dueling heads + prioritized replay**, implemented in PyTorch yourself (more educational), with **Stable-Baselines3** DQN as a sanity baseline. Optional comparison: PPO.
- Reward: +1 win / 0 loss at the end. Episodes are short (~5–15 decisions), so sparse reward is manageable.
- Network: an MLP, 2–3 layers of 128–256 units. That is plenty.
- **Training on Azure ML:** submit jobs with the `azure-ai-ml` SDK to a low-priority GPU cluster (min nodes = 0, so you pay nothing when idle). Log to **MLflow** (built into Azure ML): learning curves, hyperparameters, evaluation win rate. Register the best model in the **model registry** and have the dashboard pull it.
- Honestly, an MLP this size trains fine on CPU as well. Use the GPU cluster for **hyperparameter sweeps** (Azure ML sweep jobs), which is where cloud compute actually helps.

### 7.7 The validation ladder
1. **Reduce to tabular:** set every player feature to league average, and check that the DQN policy agrees with the VI policy in ≥ 95% of states and that the win-probability error is < 1 pp. If it doesn't, the DQN code has a bug.
2. **Known edge cases:** with the worst FT shooter on the floor, does the agent learn to foul *him* specifically? With an elite 3-point shooter, does it shift toward 3s when down 3?
3. **Out-of-support warning:** flag states far from the training data (e.g. a lineup that never played together), where the network is extrapolating.

### 7.8 Phase 2 results
- Win-probability gain of the DQN over coaches, compared with the tabular agent's gain. **How much do player-level details add?**
- Personnel-dependent decisions: "Foul up 3? It depends on who you'd send to the line."
- Dashboard v2: pick the two teams and the five players on each side, and the recommendations update.

---

## 8. Timeline

| Week | Focus | Exit criterion | Status |
|---|---|---|---|
| 1 | Setup, ingestion, possession parsing, SQL rates, Azure Postgres + Blob | Reconstructed final scores match the box score for 100% of games; labeler precision ≥ 90% | Done. Label audit: 135 possessions hand-labeled; labeler v2 at 97–100% precision by class |
| 2 | Tabular simulator, validation, value iteration, Q-learning | Win rate within 2 pp overall and calibrated by bucket on the held-out season; Q-learning converges to VI | Done: gate passes on 2025-26 (−1.5 pp); see README |
| 3 | Evaluation, Warriors case study, dashboard on Container Apps, README/RESULTS | Dashboard live on Azure; CI green | Evaluation, case study, dashboard and RESULTS done; tests green locally. Azure deployment ready to run (infra/README.md), not yet live |
| 4 | Feature engineering (shot charts, rotations, player rates), learned outcome models | Outcome models beat league-average baselines on held-out log loss | Done: 7 of 7 models beat the league average on 2025-26, 5 of them clearly (results/OUTCOME_MODELS.md) |
| 5 | Simulator v2 + validation, Gymnasium env | Passes the same validation gate as v1 | Done: passes on 2025-26 (−1.4 pp) and matches v1 with average players (results/VALIDATION_V2.md) |
| 6 | DQN + Azure ML training/sweeps | Passes the validation ladder (§7.7) | Partly: 3 of 4 checks pass with three seeds. Fails "down 3, a better shooter takes more 3s" (results/DQN.md). Trained locally; Azure ML jobs written and checked offline (infra/aml/), not run |
| 7 | Phase 2 results, dashboard v2, write-up | Results page updated | Done: results/EVALUATION_V2.md, RESULTS.md section 6, dashboard pages by lineup and by team. Not deployed to Azure |

**Schedule risk:** possession parsing (§1.3) is where projects like this slip. If week 1 runs over, cut dbt, timeouts and minimax, not validation.

---

## 9. Risks and mitigations

| Risk | Mitigation |
|---|---|
| stats.nba.com blocks or throttles | Local backfill, caching, backoff; raw data stored in Blob so you only pull once |
| PBP possession logic is wrong | Final-score reconciliation test; hand-label audit |
| Sparse states | Empirical-Bayes shrinkage; report sample sizes; grey out low-support cells in the dashboard |
| The simulator flatters the agent | Held-out-season validation; state the "evaluated in its own model" caveat |
| Azure credit runs out | Budget alerts; stop Postgres when idle; scale-to-zero; min-nodes-0 clusters; local Docker for development |
| No zone-defense data | Scenario/sensitivity analysis (§7.5) |
| DQN instability | Tabular answer key; Double DQN; target network; seed and report multiple runs |

---

## 10. What this demonstrates

- **Data engineering:** API ingestion, a bronze/silver/gold layout, Postgres, SQL window functions, data-quality tests.
- **Cloud:** Azure Postgres, Blob, Container Apps, ACR, Key Vault, Azure ML + MLflow, infrastructure as code, CI/CD with OIDC.
- **Modeling:** a validated stochastic simulator, exact dynamic programming, tabular RL, deep RL with a validation ladder, and learned outcome models.
- **Judgment:** validation gates, honest caveats (selection bias, evaluating inside its own simulator, data gaps), uncertainty quantification.
- **Product:** a live, deployed decision tool.
