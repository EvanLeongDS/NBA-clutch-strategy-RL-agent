# NBA Clutch Strategy RL Agent

An RL agent that learns what to do in the last 2 minutes of close NBA games (shoot a 2 or a 3, foul on purpose, or hold for the last shot), then checks real coaches' decisions against it.

A "clutch" situation here is the last 2:00 of the 4th quarter or overtime with the score within 6 points. See [PLAN.md](PLAN.md) for the full roadmap: data, simulator, value iteration and Q-learning, evaluation, a Streamlit dashboard, then a Deep Q-Network on Azure ML.

**Status:** week 1 (data engineering) is done. The simulator is next.

## Data

The five most recent completed seasons (2021-22 to 2025-26), regular season and playoffs, pulled from stats.nba.com with [`nba_api`](https://github.com/swar/nba_api).

| | |
|---|---|
| Games | 6,572 |
| Play-by-play events | 3,236,915 |
| Reconstructed possessions | 1,314,017 |
| Clutch possessions | 25,344, in 2,901 games |
| Games within 6 at 2:00 of the 4th (validation set) | 2,283 |

### Pipeline

```
stats.nba.com ──► data/raw/ (gzipped JSON cache, also copied to Azure Blob)
                     │  python -m clutch.parse
                     ▼
              data/processed/*.parquet   (events, possessions, games)
                     │  python -m clutch.db load
                     ▼
              PostgreSQL:  raw.*  →  staging.*  →  marts.*
```

- **`raw`**: game results and player season stats, as delivered.
- **`staging`**: normalized events, reconstructed possessions, and decision labels (`possession_labels`, `clutch_possessions`, `entry_states`).
- **`marts`**: the probability tables the simulator samples from. These are make rates by shot type and game clock, shooting-foul and and-one rates, clutch FT%, offensive rebound rates, turnover rates, possession-length distributions, intentional-foul outcomes, the empirical coach policy, and real win rates by game state at 2:00. Sparse cells are shrunk toward a parent rate (beta-binomial).

### Possession reconstruction

Play-by-play data records events, not possessions. [`possessions.py`](src/clutch/parse/possessions.py) rebuilds possessions with a state machine that handles:
- and-ones,
- dead-ball team rebounds after a missed first free throw,
- flagrant, clear-path and take fouls, after which the fouled team keeps the ball,
- loose-ball fouls by the offense.

It also tracks each team's **fouls to give**, using the last-2-minutes rule, and **timeouts left**.

### Data-quality checks

All pass on the full dataset ([`tests/test_data_quality.py`](tests/test_data_quality.py)):

| Check | Result |
|---|---|
| Points summed from events = box-score final score | **100%** of games |
| Home/away possession counts within 1, every period | 99.996% of periods |
| Fouls-to-give logic agrees with the scorer's penalty (`PN`) markers | 99.998% of fouls |
| Possession boundaries the parser had to infer (e.g. jump balls) | 0.13 per game (~0.07% of possessions) |
| Possessions per team per game / points per possession | 100.0 / 1.13 (league norm) |

Quirks in the feed that the reconciliation test caught:
- **The feed's own running score is wrong in ~0.06% of games.** Scores are rebuilt from event points instead.
- **Rookie Yves Missi's made free throws read as misses.** They're written `Missi Free Throw 1 of 2 (1 PTS)`, and a case-insensitive `startswith("MISS")` check matches them. That broke the score in 79 games.
- **Neutral-site games** (Paris, Mexico City, NBA Cup knockouts) list both teams as `A @ B`.

### First look at the clutch rates

| | |
|---|---|
| 2-pt FG% (> 24s left / last 5s) | 52.1% / 39.7% |
| 3-pt FG% (> 24s left / last 5s) | 32.6% / 19.9% |
| Clutch FT% | 78.6% |
| Offense keeps the ball after a missed 2 / 3 (incl. team rebounds) | 38.7% / 36.2% |
| Intentional foul: median seconds after the inbound | 1.5 |
| Win rate with the ball, tied at 2:00 | 49.7% (n = 185) |

## Quickstart

```bash
python -m venv .venv && .venv/Scripts/activate      # (source .venv/bin/activate on macOS/Linux)
pip install -e ".[dev]"
docker compose up -d                                 # local Postgres 16

python -m clutch.ingest backfill    # ~80 min; resumable, skips cached games
python -m clutch.parse              # ~2 min
python -m clutch.db load            # ~2 min
python -m clutch.db summary
pytest -q
```

To use **Azure** (Blob Storage plus PostgreSQL Flexible Server, defined in Bicep), see [infra/README.md](infra/README.md).

## Decision labels and the audit

Each clutch possession is labeled with the defense's choice (`foul_trailing`, `foul_up3`, `defend`) and the offense's choice (`shoot2`, `shoot3`, `hold`, `run_out_clock`, `turnover`). The heuristics are documented in [`sql/02_staging.sql`](sql/02_staging.sql). To check them, `python -m clutch.audit sample` draws a stratified sample of 135 possessions with their play-by-play text into [`audit/label_audit.csv`](audit/label_audit.csv). Once it's hand-labeled, `python -m clutch.audit score` reports precision. The target is at least 90%.

## Repo layout

```
src/clutch/ingest/   nba_api download + cache, Azure Blob upload
src/clutch/parse/    event normalization, possession state machine
src/clutch/db.py     Postgres loader (COPY) + SQL runner
src/clutch/audit.py  label audit
sql/                 schema, staging views, marts
infra/               Azure Bicep + setup guide
tests/               unit tests (synthetic games) + data-quality tests
```
