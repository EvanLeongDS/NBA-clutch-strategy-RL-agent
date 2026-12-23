"""results/COACHES.md: the coach ranking and how far to trust it (python -m clutch.eval.coaches report)."""

from __future__ import annotations

import importlib.util
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from clutch import config
from clutch.eval import coaches
from clutch.sim.model import M, T
from clutch.sim.model2 import OFF2, Params2, Solver2

BASIC = ("shoot2", "shoot3", "hold2", "hold3", "run_out")
LEAST = 40


def app_module():
    """app/coaching.py, so the report and the dashboard cannot disagree. The app folder is not a package."""
    spec = importlib.util.spec_from_file_location("coaching", config.REPO_ROOT / "app" / "coaching.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def second_opinion(v1) -> SimpleNamespace:
    """Simulator v2 (average lineups, the same choices, one timeout each) in the shape of the v1 solver."""
    p = Params2.from_dict(json.loads((config.PROCESSED_DIR / "sim2_params_full.json").read_text()))
    p.policy_off = coaches.hold_when_ahead(p.policy_off)
    s = Solver2(p, p.average_side, p.average_side, coach_timeouts=True,
                allowed=(*BASIC, "defend", "foul")).solve()
    share = s.off[0].share[0]                      # of each type of shot, within the 2s and within the 3s
    value = np.stack([np.tensordot(share[i], s.R[:, 0, 0, i][..., 1, 1], axes=(0, 1))
                      for i in (slice(0, 4), slice(4, 8))], 1)
    nan = lambda *shape: np.full((T + 1, *shape, 2 * M + 1, 2, 2, 2), np.nan)               # noqa: E731
    off, defend, foul = nan(len(BASIC)), nan(), nan()
    off[:, :, :, 0] = s.Q_off[:, [OFF2.index(a) for a in BASIC]][:, :, 0, :, :, :, 1, 1]
    defend[:, :, 1], foul[:, :, 1] = (s.Q_def[:, i, 0, :, :, :, 1, 1] for i in (0, 1))
    keep, shot = nan(), nan(2, 2)
    keep[:, :, 0], shot[:, :, :, :, 0] = s.V[:, 0, 0, :, :, :, 1, 1], value[:, None]
    return SimpleNamespace(Q_off=off, Q_defend=defend, Q_foul=foul, V=keep, R=shot, p=v1.p)


def split_half(app, d: pd.DataFrame, reps: int = 200) -> tuple[float, int]:
    """Correlation between coaches' scores in two random halves of their close games."""
    x = app.with_edge(d).groupby(["coach", "game"]).edge.sum().reset_index()
    code, names = pd.factorize(x.coach)
    rng, r, n = np.random.default_rng(0), [], 0
    for _ in range(reps):
        half = rng.integers(0, 2, len(x))
        size = np.stack([np.bincount(code[half == h], minlength=len(names)) for h in (0, 1)])
        total = np.stack([np.bincount(code[half == h], x.edge[half == h], len(names)) for h in (0, 1)])
        ok = (size >= LEAST).all(0)
        r.append(np.corrcoef(total[0, ok] / size[0, ok], total[1, ok] / size[1, ok])[0, 1])
        n = ok.sum()
    return float(np.mean(r)), int(n)


def write() -> None:
    app = app_module()
    d, g, info = app.load()
    per82 = info["close_games_per_82"]
    t = app.ranking(d, g, "coach", per82, LEAST)
    half, n_half = split_half(app, d)
    season = app.ranking(*(app.between(x, "2025-26", "2025-26") for x in (d, g)), "coach", per82, 20)

    best, _ = coaches.solvers()
    d2, g2 = coaches.collect(second_opinion(best))
    d2["game"], g2["game"] = d2.game_id, g2.game_id
    t2 = app.ranking(d2, g2, "coach", per82, LEAST)
    both = t.join(t2[["score", "rank"]], rsuffix="2")
    agree = both.score.corr(both.score2, method="spearman")

    abbr = {r["id"]: k.upper() for k, r in json.loads(
        (app.DATA / "teams.json").read_text(encoding="utf-8"))["teams"].items()}
    jobs = d.drop_duplicates(["coach", "team_id"]).groupby("coach").team_id.agg(
        lambda s: ", ".join(abbr[i] for i in s))
    above, below = (t.index[t.p_above >= 0.9], t.index[t.p_above <= 0.1])
    names = lambda x: ", ".join(x) if len(x) else "nobody"                                  # noqa: E731
    rows = ["| Rank | Coach | Teams | Score | 95% range | Right choices | Close games | Rank in model v2 |",
            "|---|---|---|---|---|---|---|---|"]
    for r in both.itertuples():
        rows.append(f"| {r.rank} | {r.Index} | {jobs[r.Index]} | {r.score:+.2f} | {r.lo:+.2f} to {r.hi:+.2f} "
                    f"| {100 * r.right:.0f}% | {r.games} | {r.rank2} |")
    text = TEMPLATE.format(
        through=info["through"], decisions=f"{len(d):,}", coaches=len(t), least=LEAST, first=t.index[0],
        last=t.index[-1], apart=t.score.iloc[0] - t.score.iloc[-1], above=names(above), below=names(below),
        n_sure=len(above) + len(below), lost=per82 * d.regret.sum() / d.groupby(["team_id", "game"]).ngroups,
        right=100 * (d.regret <= app.CLOSE_CALL).mean(), half=half, n_half=n_half,
        n_season=len(season), sure_season=int(((season.p_above >= 0.9) | (season.p_above <= 0.1)).sum()),
        agree=agree, top=len(set(t.index[:10]) & set(t2.index[:10])), table="\n".join(rows))
    out = config.REPO_ROOT / "results" / "COACHES.md"
    out.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {out}")


TEMPLATE = """# Which coaches decide best in the last two minutes?

**The ranking runs from {first} to {last}, but the gap between them is only {apart:.1f} wins per season.** \
All coaches leave far more on the table together (about {lost:.1f} wins per team per season against always \
making the best choice) than they differ from each other.

{decisions} decisions from 2016-17 through {through}, playoffs included, all from the last 2:00 of the 4th \
quarter or overtime with the score within 6. {right:.0f}% were right, meaning within a quarter point of win \
probability of the best action. The dashboard's *Team report* and *Coach rankings* pages show the \
same numbers for any range of seasons.

## How the score works

1. Each decision costs the win probability it gave up against the best action, in the exact Phase 1 model.
2. That is compared with what the average coach of the same season gives up in the same situations. Nobody \
is marked down for hard situations, or for coaching when the league shot fewer 3s.
3. The result is pulled toward 0, the more so the fewer close games a coach has, and scaled to 82 games. \
+0.10 means a tenth of a win per season better than average.

## How far to trust it

- **Over a career there is a real difference between coaches, but a modest one.** Splitting every coach's \
games into two random halves, the halves correlate {half:.2f} ({n_half} coaches with at least {least} close \
games in each half). Pure luck would give 0.
- **Only {n_sure} of {coaches} stand out** with at least 90% confidence. Better than average: {above}. \
Worse: {below}.
- **One season says almost nothing.** For 2025-26 alone, {sure_season} of {n_season} coaches stand out.
- **A second model broadly agrees.** Scored in simulator v2, the ranks correlate {agree:.2f}, and {top} of \
the top 10 are the same.

## Ranking

Coaches with at least {least} close games.

{table}

## Caveats

- The coach gets the credit or the blame for whatever the team did, including players who did not follow \
the play. Who was on the floor is not taken into account.
- Decisions are judged by the model's averages. A coach who left the script for a good reason, such as a hot \
hand or a mismatch, still loses points.
- Possessions that start with 3 seconds or less are not scored, on either side. There is no time to choose.
- A team that is ahead with the shot clock off and shoots is compared with keeping the ball from that second \
on, which usually means being fouled, and not with running out the clock untouched.
- A team that is behind with the shot clock off is expected to foul, because the leader can run out the \
clock. The Phase 1 and 2 models rate defending higher there, which is an artifact of the data: the teams \
that "defended" mostly got a steal or an early shot before they could foul. When neither happened within 8 \
seconds, teams down 1 to 3 won 0 of 24. The score corrects for this.
- The cost of a decision ignores how the play ended and how much the game mattered.
- Head coaches come from the coaching changes on Wikipedia's season pages, dated to the first game \
([coaches.csv](../src/clutch/features/coaches.csv)), and were checked against the technical fouls called on \
coaches in the play-by-play. A head coach who misses games through illness keeps them.
"""
