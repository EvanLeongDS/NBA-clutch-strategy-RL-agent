"""Turn five players and their team into the numbers simulator v2 needs (a "side").

A side is a flat vector, SIDE. Shot types are zone x shooter: the star (highest recent usage of the
five) or anyone else. Every entry is either a probability or a log-odds shift from the league average,
so an average lineup is all zeros in the shifts. Pure numpy: the dashboard ships a copy of `side_from`.
"""

from __future__ import annotations

import numpy as np

ZONES = ("rim", "mid", "corner3", "above3")
WHO = ("star", "other")
TYPES = [f"{z}_{w}" for z in ZONES for w in WHO]              # 8 shot types; first four are 2s
SIDE = [*[f"share_{k}" for k in TYPES],                       # P(type | value), normal pace
        *[f"late_{k}" for k in TYPES],                        # the same at the end of the clock
        *[f"own_{k}" for k in TYPES],                         # make: log-odds shift of the shooter
        "sf2_star", "sf2_other", "sf3_star", "sf3_other",     # shooting fouls drawn: log-odds shift
        "ft_star", "ft_other", "ft_fouled", "ft_worst", "touch_worst",
        "oreb", "dreb", "tov", "d_tov", "d_rim", "d_mid", "d_corner3", "d_above3", "home"]
IX = {n: i for i, n in enumerate(SIDE)}
PLAYER_COLS = [f"p_{z}" for z in ZONES] + ["p_ft", "p_sf"] + [f"v_{z}" for z in ZONES] + ["use"]
TEAM_COLS = ["t_oreb", "t_dreb", "t_tov", "t_d_tov", *[f"t_d_{z}" for z in ZONES]]


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _expit(x):
    return 1 / (1 + np.exp(-x))


def _softmax(s):
    s = np.exp(s - s.max(axis=1, keepdims=True))
    return s / s.sum(axis=1, keepdims=True)


def fit_support(sides: np.ndarray, q: float = 0.99) -> dict:
    """What "like the lineups we trained on" means: distance from their mean in units of their spread
    (Mahalanobis), and the distance only 1 - q of them exceed. Home court is left out."""
    x = np.delete(sides, IX["home"], 1)
    mean, sd = x.mean(0), x.std(0) + 1e-9
    z = (x - mean) / sd
    inv = np.linalg.inv(np.cov(z.T) + 0.05 * np.eye(z.shape[1]))
    s = {"mean": mean, "sd": sd, "inv": inv}
    return {**s, "limit": float(np.quantile(support_distance(sides, s), q))}


def support_distance(sides: np.ndarray, s: dict) -> np.ndarray:
    z = (np.delete(np.atleast_2d(sides), IX["home"], 1) - s["mean"]) / s["sd"]
    return np.sqrt(np.einsum("ni,ij,nj->n", z, s["inv"], z))


def side_from(players: np.ndarray, team: np.ndarray, home: np.ndarray, m: dict) -> np.ndarray:
    """players [n, 5, PLAYER_COLS], team [n, TEAM_COLS], home [n] (+0.5 home, -0.5 away, 0 neutral),
    m = fitted outcome models (outcomes.to_dict). Returns [n, len(SIDE)]."""
    n = len(players)
    c = {k: players[:, :, i] for i, k in enumerate(PLAYER_COLS)}
    lg = {k: m["shrink"][k]["league"] for k in (*ZONES, "ft", "sf")}
    mk, fl = m["glm"]["make"], m["glm"]["foul"]
    use = c["use"]
    star = np.zeros((n, 5))
    star[np.arange(n), use.argmax(1)] = 1.0
    out = np.zeros((n, len(SIDE)))
    shooters = {}
    for v, zs in ((2, (0, 1)), (3, (2, 3))):
        b = m["choice"][str(v)]
        for late, pre in ((0.0, "share"), (1.0, "late")):
            s = np.concatenate([
                zi * b["zone2"] + b["volume"] * np.log(c[f"v_{ZONES[z]}"] + 0.1) + b["use"] * np.log(use + 1)
                + b["star"] * star + late * b["star_late"] * star + zi * b["zone2_star"] * star
                + zi * late * b["zone2_late"] for zi, z in enumerate(zs)], 1)
            p = _softmax(s).reshape(n, 2, 5)                    # [n, zone within value, player]
            for zi, z in enumerate(zs):
                out[:, IX[f"{pre}_{ZONES[z]}_star"]] = (p[:, zi] * star).sum(1)
                out[:, IX[f"{pre}_{ZONES[z]}_other"]] = (p[:, zi] * (1 - star)).sum(1)
            if not late:
                shooters[v] = p
        for zi, z in enumerate(zs):
            shift = mk[f"own{v}"] * (_logit(c[f"p_{ZONES[z]}"]) - _logit(lg[ZONES[z]]))
            w = shooters[v][:, zi] * (1 - star) + 1e-9
            out[:, IX[f"own_{ZONES[z]}_star"]] = (shift * star).sum(1)
            out[:, IX[f"own_{ZONES[z]}_other"]] = (shift * w).sum(1) / w.sum(1)
        draw = fl[f"own{v}"] * (_logit(c["p_sf"]) - _logit(lg["sf"]))
        w = shooters[v].sum(1) * (1 - star) + 1e-9
        out[:, IX[f"sf{v}_star"]] = (draw * star).sum(1)
        out[:, IX[f"sf{v}_other"]] = (draw * w).sum(1) / w.sum(1)
    f = m["glm"]["ft"]
    ft = _expit(f["intercept"] + f["own"] * (_logit(c["p_ft"]) - _logit(lg["ft"])))
    ft_take = _expit(f["intercept"] + f["take"] + f["own"] * (_logit(c["p_ft"]) - _logit(lg["ft"])))
    w = shooters[2].sum(1) * (1 - star) + 1e-9
    out[:, IX["ft_star"]] = (ft * star).sum(1)
    out[:, IX["ft_other"]] = (ft * w).sum(1) / w.sum(1)
    g = m["fouled"]
    p = _softmax(g["use"] * np.log(use + 1) + g["ft"] * (_logit(c["p_ft"]) - 1.25) + g["star"] * star)
    worst = ft_take.argmin(1)
    out[:, IX["ft_fouled"]] = (p * ft_take).sum(1)
    out[:, IX["ft_worst"]] = ft_take[np.arange(n), worst]
    out[:, IX["touch_worst"]] = p[np.arange(n), worst]
    t = {k: team[:, i] for i, k in enumerate(TEAM_COLS)}
    o, tv = m["glm"]["oreb"], m["glm"]["turnover"]
    out[:, IX["oreb"]], out[:, IX["dreb"]] = o["off"] * t["t_oreb"], o["def"] * t["t_dreb"]
    out[:, IX["tov"]], out[:, IX["d_tov"]] = tv["off"] * t["t_tov"], tv["def"] * t["t_d_tov"]
    for z, v in zip(ZONES, (2, 2, 3, 3), strict=True):
        out[:, IX[f"d_{z}"]] = mk[f"def{v}"] * t[f"t_d_{z}"]
    out[:, IX["home"]] = home
    return out
