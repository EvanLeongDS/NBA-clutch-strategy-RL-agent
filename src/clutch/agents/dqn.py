"""Deep Q-learning on simulator v2: one network for every matchup.

    python -m clutch.agents.dqn key                      # exact answers for unseen matchups (~1 min)
    python -m clutch.agents.dqn train                    # ~1 hour on a laptop CPU (40M decisions)
    python -m clutch.agents.dqn sweep --steps 10e6       # settings, one change at a time (~15 min)

Double DQN with a dueling head, prioritized replay and action masking, in plain PyTorch. The state holds
the game situation and both lineups (143 numbers). The network's output passes through a sigmoid, so Q is
a win probability, and is fit with cross-entropy: its minimum is the mean outcome, as with squared error,
but it is sharper near 0 and 1.

The agent learns from sampled games only. Exact solutions (sim/model2.py) are used to grade it, on
matchups from games it never trains on, and never to train it. There are two such answer keys: one to
choose settings with, and one that is only for reporting.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from clutch import config
from clutch.perf import full_speed, pool
from clutch.sim.gym_env import N_OBS, T_BUMPS, load_matchups, observe, side_scale
from clutch.sim.matchup import IX
from clutch.sim.model2 import NM, OFF2, SHAPE, M, Params2, Solver2, T
from clutch.sim.vec_env import N_ACTIONS, States, VecGame, action_mask

log = logging.getLogger(__name__)
KEY, FINAL_KEY = config.PROCESSED_DIR / "dqn_key.npz", config.PROCESSED_DIR / "dqn_key_final.npz"
RUNS = config.PROCESSED_DIR / "dqn"
FIELDS = list(States.__dataclass_fields__)
NEAR, CLEAR = 0.0025, 0.01        # win probability: a tie for practical purposes / a clear decision
N_KEY = 24                        # unseen matchups in each answer key, after the league-average one
N_CLOCK = 3 + len(T_BUMPS) + 2    # the first inputs describe the clock, the next NM the margin


@dataclass
class Config:
    steps: float = 40e6           # decisions played
    envs: int = 4096
    batch: int = 4096
    updates: int = 1              # gradient steps per round of `envs` decisions
    hidden: int = 256
    layers: int = 3
    lr: float = 3e-3
    lr_end: float = 1e-5
    tau: float = 0.15             # target network: moving average rate
    eps_end: float = 0.10
    eps_frac: float = 0.4         # share of training over which exploration falls to eps_end
    buffer: int = 2 ** 20
    per_alpha: float = 0.5
    per_beta: float = 0.5         # rises to 1 by the end
    double: bool = True
    dueling: bool = True
    cross: bool = True            # also feed the network clock x margin x possession
    seed: int = 0
    threads: int = 4              # more is slower: the network is small


# one change at a time from BASE; the defaults above are what came out of it
BASE = {"tau": 0.05, "lr": 1e-3, "cross": False}
SWEEP = {"base": {}, "tau 0.01": {"tau": 0.01}, "tau 0.15": {"tau": 0.15}, "lr 3e-4": {"lr": 3e-4},
         "lr 3e-3": {"lr": 3e-3}, "uniform replay": {"per_alpha": 0.0}, "no double": {"double": False},
         "no dueling": {"dueling": False}, "hidden 128": {"hidden": 128}}


# ------------------------------------------------------------------------------- network
class QNet(nn.Module):
    """With `cross`, the first layer also sees every clock input separately for each margin and side of the
    ball. The best action changes sharply from one second and one point to the next; without these inputs
    the network blurs neighboring situations together (3 or 2 when down 3 was its worst decision)."""

    def __init__(self, hidden: int, layers: int, dueling: bool = True, cross: bool = True):
        super().__init__()
        self.cross = cross
        mods, n = [], N_OBS + cross * 2 * NM * N_CLOCK
        for _ in range(layers):
            mods += [nn.Linear(n, hidden), nn.ReLU()]
            n = hidden
        self.body = nn.Sequential(*mods)
        self.dueling = dueling
        self.value = nn.Linear(n, 1)
        self.adv = nn.Linear(n, N_ACTIONS)

    def forward(self, x, mask):
        """Log-odds of winning per action; illegal actions are -inf."""
        h = self.body[1:](self._first(x)) if self.cross else self.body(x)
        a = self.adv(h)
        if self.dueling:
            legal = mask.float()
            a = self.value(h) + a - (a * legal).sum(1, keepdim=True) / legal.sum(1, keepdim=True)
        return a.masked_fill(~mask, -torch.inf)

    def _first(self, x):
        """The first layer applied to the inputs plus clock x (margin, side of the ball). Only one of the
        2 NM blocks of crossed inputs is nonzero in a row, so the rows are grouped by block and multiplied
        with that block's weights alone: the same result, without the zeros."""
        layer, clock = self.body[0], x[:, :N_CLOCK]
        block = x[:, N_CLOCK: N_CLOCK + NM].argmax(1) + NM * x[:, N_CLOCK + NM + 1].long()
        weight = layer.weight[:, N_OBS:].reshape(-1, 2 * NM, N_CLOCK).permute(1, 2, 0)
        order = block.argsort()
        g, n = block[order], torch.bincount(block, minlength=2 * NM)
        slot = torch.arange(len(x)) - (n.cumsum(0) - n)[g]
        rows = clock.new_zeros(2 * NM, int(n.max()), N_CLOCK)
        rows[g, slot] = clock[order]
        crossed = torch.bmm(rows, weight)[g, slot]
        plain = nn.functional.linear(x, layer.weight[:, :N_OBS], layer.bias)
        return plain.index_add(0, order, crossed)


# ------------------------------------------------------------------------------- replay
class Replay:
    """Proportional prioritized replay. States are stored as small integers and turned into network
    inputs when sampled, which keeps a million transitions under 100 MB."""

    def __init__(self, capacity: int, alpha: float, rng):
        self.n, self.alpha, self.rng = capacity, alpha, rng
        self.s = np.zeros((capacity, len(FIELDS)), np.int32)
        self.s2 = np.zeros_like(self.s)
        self.a = np.zeros(capacity, np.int64)
        self.r = np.zeros(capacity, np.float32)
        self.done = np.zeros(capacity, bool)
        self.tree = np.zeros(2 * capacity)
        self.levels = int(np.log2(capacity))
        self.pos, self.size, self.top = 0, 0, 1.0

    def _set(self, i, p) -> None:
        i = i + self.n
        self.tree[i] = p
        for _ in range(self.levels):
            i = i >> 1
            self.tree[i] = self.tree[2 * i] + self.tree[2 * i + 1]

    def add(self, s: States, a, r, done, s2: States) -> None:
        i = (self.pos + np.arange(len(a))) % self.n
        self.s[i] = np.stack([getattr(s, f) for f in FIELDS], 1)
        self.s2[i] = np.stack([getattr(s2, f) for f in FIELDS], 1)
        self.a[i], self.r[i], self.done[i] = a, r, done
        self._set(i, self.top)
        self.pos, self.size = (self.pos + len(a)) % self.n, min(self.size + len(a), self.n)

    def sample(self, k: int, beta: float):
        u = (np.arange(k) + self.rng.random(k)) / k * self.tree[1]
        i = np.ones(k, np.int64)
        for _ in range(self.levels):
            left = self.tree[2 * i]
            right = u >= left
            u = np.where(right, u - left, u)
            i = 2 * i + right
        p = np.maximum(self.tree[i], 1e-12) / self.tree[1]
        i = i - self.n
        w = (self.size * p) ** -beta
        pack = lambda x: States(**{f: x[:, j] for j, f in enumerate(FIELDS)})     # noqa: E731
        return i, pack(self.s[i]), self.a[i], self.r[i], self.done[i], pack(self.s2[i]), (w / w.max())

    def update(self, i, err) -> None:
        p = (np.abs(err) + 0.01) ** self.alpha
        self.top = max(self.top, float(p.max()))
        self._set(i, p)


# ------------------------------------------------------------------------------- matchups and answer key
def key_games(final: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """An answer key's matchups: N_KEY random 2025-26 games (one lineup pair each)."""
    z = np.load(config.PROCESSED_DIR / "sides_full.npz")
    late = np.flatnonzero(z["season"] == "2025-26")
    games = np.unique(z["game_id"][late])
    rng = np.random.default_rng(2026)
    pick = rng.choice(games, N_KEY, replace=False)
    if final:
        pick = rng.choice(np.setdiff1d(games, pick), N_KEY, replace=False)
    rows = np.array([late[z["game_id"][late] == g][0] for g in pick])
    return pick, rows


def training_matchups(n: int = 40_000, seed: int = 0) -> tuple[Params2, np.ndarray, np.ndarray]:
    """Lineup pairs to train on: half met in a real game, half are random pairings (so the network also
    covers lineups that never faced each other), plus the league-average matchup as row 0. Games in the
    answer keys are left out."""
    p, _, _ = load_matchups()
    z = np.load(config.PROCESSED_DIR / "sides_full.npz")
    held = np.concatenate([key_games()[0], key_games(final=True)[0]])
    ok = np.flatnonzero(~np.isin(z["game_id"], held) & (z["season"] >= "2019-20"))
    rng = np.random.default_rng(seed)
    o, d = z["offense"], z["defense"]
    i, j, swap = rng.choice(ok, n), rng.choice(ok, n), rng.random(n) < 0.5
    a = np.where(swap[:, None], d[i], o[i])
    b = np.where(swap[:, None], o[i], d[i])
    mix = np.arange(n) >= n // 2
    b[mix] = np.where(rng.random(mix.sum())[:, None] < 0.5, o[j[mix]], d[j[mix]])
    h = IX["home"]
    b[:, h] = -a[:, h]
    a[0] = b[0] = p.average_side
    return p, a, b


def _solve_key(job):
    import json as js
    a, b, seed, n = job
    p = Params2.from_dict(js.loads((config.PROCESSED_DIR / "sim2_params_full.json").read_text()))
    s = Solver2(p, a, b).solve()
    r = np.random.default_rng(seed)
    t, m = r.integers(1, T + 1, n), r.integers(-8, 9, n)
    pp, k = r.integers(0, 2, n), (r.random(n) < 0.1).astype(int)
    fs, fo, ts, to = r.integers(0, 2, n), r.integers(0, 2, n), r.integers(0, 3, n), r.integers(0, 3, n)
    ix = (k, m + M, fs, fo, ts, to)
    q = np.full((n, N_ACTIONS), np.nan, np.float32)
    off = pp == 0
    q[:, : len(OFF2)][off] = s.Q_off[(t, slice(None), *ix)][off]
    q[:, len(OFF2):][~off] = s.Q_def[(t, slice(None), *ix)][~off]
    return np.stack([t, m, pp, k, fs, fo, ts, to], 1), q


def build_key(final: bool = False, n_states: int = 12_000, workers: int = 8) -> None:
    p, _, _ = load_matchups()
    z = np.load(config.PROCESSED_DIR / "sides_full.npz")
    games, rows = key_games(final)
    a = np.concatenate([p.average_side[None], z["offense"][rows]])
    b = np.concatenate([p.average_side[None], z["defense"][rows]])
    with pool(workers) as ex:
        jobs = [(a[i], b[i], i + 50 * final, n_states) for i in range(len(a))]
        out = list(ex.map(_solve_key, jobs))
    np.savez_compressed(FINAL_KEY if final else KEY, a=a, b=b, games=games,
                        states=np.stack([o[0] for o in out]), q=np.stack([o[1] for o in out]))
    log.info("answer key: %d matchups x %d states", len(a), n_states)


class AnswerKey:
    """Exact action values to grade a network with; z: the arrays build_key saves (or their file)."""

    def __init__(self, mean, std, z=KEY):
        z = z if isinstance(z, dict) else dict(np.load(z))
        self.a = ((z["a"] - mean) / std).astype(np.float32)
        self.b = ((z["b"] - mean) / std).astype(np.float32)
        st = z["states"]
        k, n = st.shape[:2]
        flat = st.reshape(-1, 8).astype(np.int64)
        self.s = States(np.repeat(np.arange(k), n), *flat.T)
        self.q = z["q"].reshape(-1, N_ACTIONS)
        self.x = observe(self.s, self.a, self.b)
        self.mask = ~np.isnan(self.q)
        self.average = self.s.mu == 0

    def grade(self, q: np.ndarray) -> dict:
        """q: predicted win probability [n, actions], illegal = -inf."""
        true = np.where(self.mask, self.q, -np.inf)
        srt = np.sort(true, 1)
        best, gap = srt[:, -1], srt[:, -1] - srt[:, -2]
        pick = np.where(self.mask, q, -np.inf).argmax(1)
        regret = best - true[np.arange(len(pick)), pick]
        err = np.abs(np.where(self.mask, q, -np.inf).max(1) - best)
        out = {}
        for name, k in (("average", self.average), ("unseen", ~self.average)):
            if not k.any():
                continue
            c = k & (gap >= CLEAR)
            out[name] = {"same_action": float((regret[k] <= 0).mean()),
                         "within_tie": float((regret[k] <= NEAR).mean()),
                         "clear": float((regret[c] <= 0).mean()), "regret_pp": 100 * float(regret[k].mean()),
                         "regret99_pp": 100 * float(np.quantile(regret[k], 0.99)),
                         "error_pp": 100 * float(err[k].mean()),
                         "error99_pp": 100 * float(np.quantile(err[k], 0.99)),
                         "states": int(k.sum()), "clear_states": int(c.sum())}
        return out


@torch.no_grad()
def predict(net: QNet, x: np.ndarray, mask: np.ndarray, chunk: int = 65_536) -> np.ndarray:
    f = torch.from_numpy
    return np.concatenate([torch.sigmoid(net(f(x[i:i + chunk]), f(mask[i:i + chunk]))).numpy()
                           for i in range(0, len(x), chunk)])


# ------------------------------------------------------------------------------- training
class Tracker:
    """MLflow when it is installed (always on Azure ML), and a JSON history either way."""

    def __init__(self, cfg: Config, name: str, use_mlflow: bool):
        self.history, self.ml = [], None
        if use_mlflow:
            import mlflow
            self.ml = mlflow
            mlflow.start_run(run_name=name)
            mlflow.log_params(asdict(cfg))

    def log(self, step: int, row: dict) -> None:
        self.history.append({"step": step, **row})
        if self.ml:
            flat = {f"{a}_{b}": v for a, d in row.items() if isinstance(d, dict) for b, v in d.items()}
            self.ml.log_metrics({**flat, **{k: v for k, v in row.items() if not isinstance(v, dict)}},
                                step=step)

    def close(self, files) -> None:
        if self.ml:
            for f in files:
                self.ml.log_artifact(str(f))
            self.ml.end_run()


def train(cfg: Config, name: str = "dqn", evals: int = 20, use_mlflow: bool = False) -> dict:
    torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    p, a, b = training_matchups(seed=cfg.seed)
    mean, std = side_scale(np.concatenate([a, b]))
    az, bz = ((a - mean) / std).astype(np.float32), ((b - mean) / std).astype(np.float32)
    game = VecGame(p, a, b, seed=cfg.seed)
    key = AnswerKey(mean, std)
    online, target, average = (QNet(cfg.hidden, cfg.layers, cfg.dueling, cfg.cross) for _ in range(3))
    target.load_state_dict(online.state_dict())
    average.load_state_dict(online.state_dict())
    opt = torch.optim.Adam(online.parameters(), lr=cfg.lr, eps=1e-5)
    replay = Replay(cfg.buffer, cfg.per_alpha, rng)
    track = Tracker(cfg, name, use_mlflow)

    def new_games(n: int) -> States:
        s = game.random_states(n)
        s.mu = np.where(rng.random(n) < 0.05, 0, s.mu)       # keep the league-average matchup in view
        return s

    rounds = int(cfg.steps // cfg.envs)
    warm = max(cfg.buffer // cfg.envs // 8, 4)
    s, fresh = new_games(cfg.envs), np.ones(cfg.envs, bool)
    t0, seen = time.time(), []
    for it in range(rounds):
        frac = it / rounds
        eps = max(cfg.eps_end, 1 - (1 - cfg.eps_end) * frac / cfg.eps_frac)
        for g in opt.param_groups:
            g["lr"] = cfg.lr_end + 0.5 * (cfg.lr - cfg.lr_end) * (1 + np.cos(np.pi * frac))
        mask = action_mask(s)
        q = predict(online, observe(s, az, bz), mask)
        rand = np.where(mask, rng.random(mask.shape), -1).argmax(1)
        act = np.where(fresh | (rng.random(cfg.envs) < eps), rand, q.argmax(1))
        s2, done, r = game.step(s, act)
        replay.add(s, act, r, done, s2)
        if done.any():
            s2.put(done, new_games(int(done.sum())))
        s, fresh = s2, done

        if it >= warm:
            for _ in range(cfg.updates):
                i, bs, ba, br, bd, bs2, w = replay.sample(cfg.batch, cfg.per_beta + (1 - cfg.per_beta) * frac)
                x, x2 = torch.from_numpy(observe(bs, az, bz)), torch.from_numpy(observe(bs2, az, bz))
                m1, m2 = torch.from_numpy(action_mask(bs)), torch.from_numpy(action_mask(bs2))
                with torch.no_grad():
                    q2 = torch.sigmoid(target(x2, m2))
                    pick = (online(x2, m2) if cfg.double else q2).argmax(1, keepdim=True)
                    y = torch.where(torch.from_numpy(bd), torch.from_numpy(br), q2.gather(1, pick)[:, 0])
                z = online(x, m1).gather(1, torch.from_numpy(ba)[:, None])[:, 0]
                loss_i = nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none")
                loss = (torch.from_numpy(w.astype(np.float32)) * loss_i).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(online.parameters(), 5.0)
                opt.step()
                replay.update(i, (torch.sigmoid(z) - y).detach().numpy())
                with torch.no_grad():
                    for net, tau in ((target, cfg.tau), (average, 0.002)):
                        for q_, o_ in zip(net.parameters(), online.parameters(), strict=True):
                            q_.lerp_(o_, tau)
                seen.append(loss.item())
        if (it + 1) % max(rounds // evals, 1) == 0 or it + 1 == rounds:
            g = key.grade(predict(average, key.x, key.mask))
            step = (it + 1) * cfg.envs
            track.log(step, {"loss": float(np.mean(seen[-200:])) if seen else 0.0, "eps": eps,
                             "minutes": (time.time() - t0) / 60, **g})
            log.info("%s %5.1fM  eps %.2f  unseen: tie-or-better %.1f%% clear %.1f%% regret %.3f pp "
                     "error %.2f pp | average: %.1f%% error %.2f pp  (%.1f min)", name, step / 1e6, eps,
                     100 * g["unseen"]["within_tie"], 100 * g["unseen"]["clear"], g["unseen"]["regret_pp"],
                     g["unseen"]["error_pp"], 100 * g["average"]["within_tie"], g["average"]["error_pp"],
                     (time.time() - t0) / 60)
    (RUNS / name).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": asdict(cfg), "state": average.state_dict(), "mean": mean, "std": std},
               RUNS / f"{name}.pt")
    out = {"name": name, "config": asdict(cfg), "minutes": (time.time() - t0) / 60,
           "history": track.history}
    (RUNS / f"{name}.json").write_text(json.dumps(out))
    track.close([RUNS / f"{name}.pt", RUNS / f"{name}.json"])
    return out


def load(name: str = "dqn") -> tuple[QNet, np.ndarray, np.ndarray]:
    d = torch.load(RUNS / f"{name}.pt", weights_only=False)
    c = d["config"]
    net = QNet(c["hidden"], c["layers"], c["dueling"], c.get("cross", False))
    net.load_state_dict(d["state"])
    return net.eval(), d["mean"], d["std"]


def policy_rules(net: QNet, mean, std, self_side, opp_side, t_max: int = T) -> tuple[np.ndarray, np.ndarray]:
    """The network's greedy choice in every state of one matchup, as Solver2 rules (offense, defense)."""
    az = ((np.atleast_2d(self_side) - mean) / std).astype(np.float32)
    bz = ((np.atleast_2d(opp_side) - mean) / std).astype(np.float32)
    shape = (t_max + 1, 2, *SHAPE)
    t, k, m, fs, fo, ts, to = (x.ravel() for x in np.indices(shape))
    out = []
    for p in (0, 1):
        pick = np.empty(len(t), np.int8)
        for i in range(0, len(t), 65_536):
            j = slice(i, i + 65_536)
            s = States(np.zeros_like(t[j]), t[j], m[j] - M, np.full_like(t[j], p), k[j], fs[j], fo[j], ts[j],
                       to[j])
            pick[j] = predict(net, observe(s, az, bz), action_mask(s)).argmax(1) - (len(OFF2) if p else 0)
        out.append(pick.reshape(shape))
    return out[0], out[1]


def _sweep_job(job) -> dict:
    name, cfg, folder = job
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    r = train(Config(**cfg), f"{folder}/{name.replace(' ', '_')}", evals=5)
    return {"setting": name, "minutes": r["minutes"], **{f"{a}_{b}": v for a in ("average", "unseen")
                                                         for b, v in r["history"][-1][a].items()}}


def sweep(steps: float, parallel: int = 3) -> list[dict]:
    """Every SWEEP setting for the same number of decisions, a few at a time."""
    with pool(parallel) as ex:
        jobs = [(n, {"steps": steps, **BASE, **c}, "sweep") for n, c in SWEEP.items()]
        rows = list(ex.map(_sweep_job, jobs))
    (RUNS / "sweep.json").write_text(json.dumps({"steps": steps, "rows": rows}))
    for r in rows:
        print(f"{r['setting']:15s} unseen: within tie {r['unseen_within_tie']:.3f} clear "
              f"{r['unseen_clear']:.3f} regret {r['unseen_regret_pp']:.3f} error {r['unseen_error_pp']:.2f}  "
              f"({r['minutes']:.1f} min)")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m clutch.agents.dqn")
    ap.add_argument("command", choices=["key", "train", "sweep"])
    ap.add_argument("--name", default="dqn")
    ap.add_argument("--config", help="JSON file of Config fields")
    ap.add_argument("--mlflow", action="store_true", help="log the run with MLflow")
    ap.add_argument("--evals", type=int, default=20)
    for f, d in asdict(Config()).items():
        kind = (lambda x: x.lower() in ("1", "true")) if isinstance(d, bool) else type(d)
        ap.add_argument(f"--{f}", type=kind)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    full_speed()
    if args.command == "key":
        build_key()
        build_key(final=True)
        return
    if args.command == "sweep":
        sweep(args.steps or 10e6)
        return
    given = json.loads(open(args.config).read()) if args.config else {}
    given.update({f: getattr(args, f) for f in asdict(Config()) if getattr(args, f) is not None})
    train(Config(**given), args.name, args.evals, args.mlflow)


if __name__ == "__main__":
    main()
