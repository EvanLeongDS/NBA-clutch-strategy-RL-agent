"""Player and team ratings as of each game date, from earlier games only.

    python -m clutch.features.players       # -> data/processed/player_asof.parquet, team_asof.parquet

For every player before every game: decayed counts of makes and attempts by zone, free throws, shooting
fouls drawn and possessions used. Old games count less (half-life in days), and the game being predicted
never counts, so a rating can be used to test predictions honestly. `rates` turns counts into shrunk
rates: a player with few attempts is pulled toward players who shoot about as often from there, not
toward the league average (a center who takes one 3 a month is not an average shooter).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from clutch import config
from clutch.features.segments import ZONES, shot_zone

log = logging.getLogger(__name__)
PLAYERS = config.PROCESSED_DIR / "player_asof.parquet"
TEAMS = config.PROCESSED_DIR / "team_asof.parquet"
LOGS = config.PROCESSED_DIR / "player_logs.parquet"
SKILL_HALF_LIFE, ROLE_HALF_LIFE, TEAM_HALF_LIFE = 500.0, 60.0, 90.0    # days
SKILL = [f"{k}_{z}" for z in ZONES for k in ("a", "m")] + ["a_ft", "m_ft", "sf", "fga"]
ROLE = [f"r_{z}" for z in ZONES] + ["r_ft", "r_use", "r_gp"]           # recent volume
TEAM = ["oreb", "oreb_n", "dreb", "dreb_n", "tov", "poss", "d_tov", "d_poss",
        *[f"d_{k}_{z}" for z in ZONES for k in ("a", "m")]]
LATEST = "latest"   # game_id used for ratings after the last game in the data


def _asof(df: pd.DataFrame, key: str, cols: list[str], half_life: float) -> np.ndarray:
    """Decayed sum of each column over the key's earlier rows. df is sorted by key, date."""
    x = df[cols].to_numpy(float)
    k = df[key].to_numpy()
    day = df["game_date"].to_numpy().astype("datetime64[D]").astype(int)
    out = np.zeros_like(x)
    state = np.zeros(x.shape[1])
    for i in range(1, len(x)):
        if k[i] != k[i - 1]:
            state = np.zeros(x.shape[1])
        else:
            state = (state + x[i - 1]) * 0.5 ** ((day[i] - day[i - 1]) / half_life)
        out[i] = state
    return out


def _append_latest(df: pd.DataFrame, key: str) -> pd.DataFrame:
    last = df.sort_values("game_date").drop_duplicates(key, keep="last").copy()
    num = [c for c in df.columns if c not in (key, "game_id", "game_date", "team_id")]
    last[num] = 0
    last["game_id"] = LATEST
    last["game_date"] = df.game_date.max() + pd.Timedelta(days=1)
    return pd.concat([df, last], ignore_index=True).sort_values([key, "game_date", "game_id"],
                                                                ignore_index=True)


def game_logs(games: pd.DataFrame | None = None, events=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-game counts for players and for teams, from every parsed game (or from the given games table and
    events file)."""
    p = config.PROCESSED_DIR
    if games is None:
        games = pd.read_parquet(p / "games.parquet")
    games = games[["game_id", "game_date", "home_team_id", "away_team_id"]]
    ev = pd.read_parquet(events or p / "events.parquet",
                         columns=["game_id", "team_id", "etype", "person_id", "shot_value", "shot_made", "x",
                                  "y",
                                  "ft_num", "ft_of", "ft_kind", "ft_foul_subtype", "rebound_kind",
                                  "rebound_shot_value"],
                         filters=[("etype", "in", ["fg", "ft", "turnover", "rebound"])])
    ev = ev[ev.team_id.notna()]
    ev["team_id"] = ev.team_id.astype("int64")
    ev["person_id"] = ev.person_id.fillna(0).astype("int64")
    fg = ev[ev.etype == "fg"]
    zone = shot_zone(fg.shot_value, fg.x, fg.y)
    made = fg.shot_made.astype(float).to_numpy()
    f = fg[["game_id", "team_id", "person_id"]].copy()
    for z in ZONES:
        f[f"a_{z}"] = (zone == z).astype(float)
        f[f"m_{z}"] = f[f"a_{z}"] * made
    f["fga"] = 1.0
    ft = ev[(ev.etype == "ft") & (ev.ft_kind != "technical")]
    h = ft[["game_id", "team_id", "person_id"]].copy()
    h["a_ft"], h["m_ft"] = 1.0, ft.shot_made.astype(float)
    h["sf"] = ((ft.ft_num == 1) & (ft.ft_foul_subtype == "Shooting") & (ft.ft_of >= 2)).astype(float)
    tv = ev[ev.etype == "turnover"][["game_id", "team_id", "person_id"]].copy()
    tv["tov"] = 1.0
    raw = pd.concat([f, h, tv], ignore_index=True).fillna(0.0)

    pl = raw[(raw.person_id > 0) & (raw.person_id < 1e9)].groupby(
        ["person_id", "game_id", "team_id"], as_index=False).sum()
    pl["use"] = pl.fga + pl.sf + pl.tov
    pl["gp"] = 1.0
    pl = pl.merge(games[["game_id", "game_date"]], on="game_id")

    tm = raw.drop(columns="person_id").groupby(["team_id", "game_id"], as_index=False).sum()
    tm["poss"] = tm.fga + tm.sf + tm.tov
    rb = ev[(ev.etype == "rebound") & ev.rebound_kind.isin(["off", "def"])
            & ev.rebound_shot_value.isin([2, 3])]
    r = rb.assign(off=(rb.rebound_kind == "off").astype(float), dfn=(rb.rebound_kind == "def").astype(float)
                  ).groupby(["team_id", "game_id"], as_index=False)[["off", "dfn"]].sum()
    tm = tm.merge(r, on=["team_id", "game_id"], how="left").fillna(0.0).merge(games, on="game_id")
    tm["opp"] = np.where(tm.team_id == tm.home_team_id, tm.away_team_id, tm.home_team_id)
    o = tm[["game_id", "team_id", "off", "dfn", "tov", "poss", *[f"{k}_{z}" for z in ZONES for k in "am"]]]
    o = o.rename(columns={"team_id": "opp", "off": "o_off", "dfn": "o_dfn", "tov": "d_tov", "poss": "d_poss",
                          **{f"{k}_{z}": f"d_{k}_{z}" for z in ZONES for k in "am"}})
    tm = tm.merge(o, on=["game_id", "opp"])
    tm["oreb"], tm["oreb_n"] = tm.off, tm.off + tm.o_dfn        # own misses: rebounded / available
    tm["dreb"], tm["dreb_n"] = tm.dfn, tm.dfn + tm.o_off
    return pl, tm[["team_id", "game_id", "game_date", *TEAM]]


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    pl, tm = game_logs()
    pl.to_parquet(LOGS, index=False)
    pl = _append_latest(pl.sort_values(["person_id", "game_date", "game_id"], ignore_index=True), "person_id")
    skill = _asof(pl, "person_id", SKILL, SKILL_HALF_LIFE)
    role = _asof(pl, "person_id", [f"a_{z}" for z in ZONES] + ["a_ft", "use", "gp"], ROLE_HALF_LIFE)
    out = pl[["person_id", "game_id", "team_id", "game_date"]].copy()
    out[SKILL], out[ROLE] = skill, role
    tm = _append_latest(tm.sort_values(["team_id", "game_date", "game_id"], ignore_index=True), "team_id")
    t = tm[["team_id", "game_id", "game_date"]].copy()
    t[TEAM] = _asof(tm, "team_id", TEAM, TEAM_HALF_LIFE)
    return out, t


# ------------------------------------------------------------------ counts -> shrunk rates
STATS = (*ZONES, "ft", "sf")
VOLUME_BINS = {"rim": [0.5, 1.5, 3, 5], "mid": [0.5, 1.5, 3, 5], "corner3": [0.2, 0.6, 1.2],
               "above3": [0.3, 1, 2.5, 4.5, 6.5], "ft": [0.3, 1, 2.5, 4.5, 6.5], "sf": [2, 5, 9, 14]}
K_GRID = [10, 20, 40, 80, 120, 160, 240, 320, 480, 640, 1000, 1600]


def _volume(d: pd.DataFrame, stat: str) -> np.ndarray:
    """Recent attempts per game that set the prior. Free throws use 3-point volume: shooting touch."""
    gp = d.r_gp.to_numpy() + 0.5
    if stat == "ft":
        return (d.r_above3 + d.r_corner3).to_numpy() / gp
    if stat == "sf":
        return d.r_use.to_numpy() / gp
    return d[f"r_{stat}"].to_numpy() / gp


def _counts(d: pd.DataFrame, stat: str) -> tuple[np.ndarray, np.ndarray]:
    if stat == "sf":     # shooting fouls drawn per field-goal attempt or foul
        return (d.fga + d.sf).to_numpy(), d.sf.to_numpy()
    return d[f"a_{stat}"].to_numpy(), d[f"m_{stat}"].to_numpy()


def fit_shrinkage(asof: pd.DataFrame, logs: pd.DataFrame, before: str) -> dict:
    """Prior rate per volume bin and pseudo-attempts K for each stat: whatever best predicts each
    player's next game (log loss), using games before `before` only."""
    d = asof[(asof.game_id != LATEST) & (asof.game_date < before) & (asof.game_date >= "2017-10-01")]
    now = logs.rename(columns={c: f"now_{c}" for c in SKILL if c in logs})
    d = d.merge(now[["person_id", "game_id", *[c for c in now if c.startswith("now_")]]],
                on=["person_id", "game_id"])
    out = {}
    for stat in STATS:
        a, m = _counts(d, stat)
        a1, m1 = _counts(d[[c for c in d if c.startswith("now_")]].rename(columns=lambda c: c[4:]), stat)
        b = np.digitize(_volume(d, stat), VOLUME_BINS[stat])
        n = len(VOLUME_BINS[stat]) + 1
        prior = np.bincount(b, m1, n) / np.bincount(b, a1, n)
        loss = []
        for k in K_GRID:
            p = np.clip((m + k * prior[b]) / (a + k), 1e-4, 1 - 1e-4)
            loss.append(-(m1 * np.log(p) + (a1 - m1) * np.log(1 - p)).sum() / a1.sum())
        out[stat] = {"prior": prior.tolist(), "k": K_GRID[int(np.argmin(loss))],
                     "league": float(m1.sum() / a1.sum())}
    return out


def rates(asof: pd.DataFrame, shrink: dict) -> pd.DataFrame:
    """Shrunk rate per stat, plus recent volume per game: one row per input row."""
    out = asof[["person_id", "game_id", "team_id"]].copy()
    for stat in STATS:
        a, m = _counts(asof, stat)
        prior = np.asarray(shrink[stat]["prior"])[np.digitize(_volume(asof, stat), VOLUME_BINS[stat])]
        out[f"p_{stat}"] = (m + shrink[stat]["k"] * prior) / (a + shrink[stat]["k"])
        out[f"n_{stat}"] = a
    gp = asof.r_gp.to_numpy() + 0.5
    for z in ZONES:
        out[f"v_{z}"] = asof[f"r_{z}"].to_numpy() / gp
    out["use"] = asof.r_use.to_numpy() / gp
    return out


TEAM_STATS = {"oreb": ("oreb", "oreb_n"), "dreb": ("dreb", "dreb_n"), "tov": ("tov", "poss"),
              "d_tov": ("d_tov", "d_poss"), **{f"d_{z}": (f"d_m_{z}", f"d_a_{z}") for z in ZONES}}
TEAM_K = {"oreb": 200, "dreb": 200, "tov": 400, "d_tov": 400, "d_rim": 800, "d_mid": 1500,
          "d_corner3": 2500, "d_above3": 4000}


def team_ratings(asof: pd.DataFrame) -> pd.DataFrame:
    """Shrunk log-odds difference from the league at the same time of season, one column per stat."""
    out = asof[["team_id", "game_id"]].copy()
    month = asof.game_date.dt.to_period("M")
    for stat, (num, den) in TEAM_STATS.items():
        lg = asof[num].groupby(month).transform("sum") / asof[den].groupby(month).transform("sum")
        lg = lg.clip(.01, .99)
        p = (asof[num] + TEAM_K[stat] * lg) / (asof[den] + TEAM_K[stat])
        out[f"t_{stat}"] = (np.log(p / (1 - p)) - np.log(lg / (1 - lg))).fillna(0.0)
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    pl, tm = build()
    pl.to_parquet(PLAYERS, index=False)
    tm.to_parquet(TEAMS, index=False)
    log.info("wrote %d player-games (%d players) and %d team-games", len(pl), pl.person_id.nunique(), len(tm))


if __name__ == "__main__":
    main()
