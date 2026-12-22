"""Hand-label audit of the decision labeler (staging.possession_labels).

    python -m clutch.audit sample   # write audit/label_audit.csv (stratified sample)
    python -m clutch.audit score    # precision/recall once true_* columns are filled in:
                                    # for the labels frozen at sampling time AND for the
                                    # current labeler (staging.possession_labels)
    python -m clutch.audit refresh  # write the current labeler's predictions into the CSV
                                    # (originals kept as *_at_sampling) so the test checks them

Fill in `true_def_action` (foul_trailing / foul_up3 / defend) and
`true_off_action` (shoot2 / shoot3 / hold / run_out_clock / turnover / other,
blank when the defense fouled first) by reading the events column or watching
the clip on nba.com (search the game id).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from clutch import config
from clutch.db import connect

AUDIT_PATH = config.REPO_ROOT / "audit" / "label_audit.csv"

# How many possessions to draw per stratum, from games used to fit the model. Hard
# negatives (non-shooting fouls the labeler called "defend") are included on purpose:
# the simulator treats them as incidental fouls, so they should not be intentional ones.
STRATA = {
    "foul_trailing": "def_action = 'foul_trailing'",
    "foul_up3": "def_action = 'foul_up3'",
    "hard_negative": ("def_action = 'defend' AND first_def_foul_before_fga "
                      "AND first_def_foul_subtype IN ('Personal','Personal Take','Inbound')"),
    "hold": "off_action = 'hold'",
    "shoot2": "off_action = 'shoot2'",
    "shoot3": "off_action = 'shoot3'",
}
PER_STRATUM = {"foul_trailing": 30, "foul_up3": 20, "hard_negative": 30,
               "hold": 25, "shoot2": 15, "shoot3": 15}


def sample(seed: int = 7) -> pd.DataFrame:
    frames = []
    with connect() as conn:
        for name, where in STRATA.items():
            q = f"""
                SELECT cp.game_id, cp.poss_num, cp.season, cp.period, cp.start_clock,
                       cp.margin_start, cp.ftg_def_start,
                       CASE WHEN cp.offense_is_home THEN g.home_team ELSE g.away_team END AS offense,
                       CASE WHEN cp.offense_is_home THEN g.away_team ELSE g.home_team END AS defense,
                       cp.def_action AS pred_def_action, cp.off_action AS pred_off_action
                FROM staging.clutch_possessions cp JOIN raw.games g USING (game_id)
                JOIN staging.game_quality q USING (game_id)
                WHERE q.use_for_model AND {where}
                ORDER BY md5(cp.game_id || cp.poss_num::text || '{seed}')
                LIMIT {PER_STRATUM[name]}"""
            d = pd.read_sql(q, conn)
            d.insert(0, "stratum", name)
            frames.append(d)
        s = pd.concat(frames, ignore_index=True)
        s = s.drop_duplicates(["game_id", "poss_num"], keep="first")   # one row per possession
        ev = pd.read_sql(
            """SELECT e.game_id, e.poss_num, e.clock, e.description
               FROM staging.events e
               JOIN (SELECT DISTINCT game_id, poss_num FROM unnest(%(g)s::text[], %(p)s::int[])
                     AS t(game_id, poss_num)) t USING (game_id, poss_num)
               WHERE e.etype NOT IN ('sub', 'replay') ORDER BY e.game_id, e.event_num""",
            conn, params={"g": s.game_id.tolist(), "p": s.poss_num.tolist()})
    ev["line"] = ev.clock.map(lambda c: f"{int(c // 60)}:{c % 60:04.1f}") + " " + ev.description
    text = ev.groupby(["game_id", "poss_num"])["line"].agg(" || ".join).rename("events")
    s = s.merge(text, on=["game_id", "poss_num"], how="left")
    s["true_def_action"] = ""
    s["true_off_action"] = ""
    s["notes"] = ""
    return s


def current_labels(df: pd.DataFrame) -> pd.DataFrame:
    """The current labeler's output for the audited possessions."""
    with connect() as conn:
        cur = pd.read_sql(
            """SELECT l.game_id, l.poss_num, l.def_action AS pred_def_action,
                      l.off_action AS pred_off_action
               FROM staging.possession_labels l
               JOIN (SELECT DISTINCT * FROM unnest(%(g)s::text[], %(p)s::int[]) AS u(game_id, poss_num)) t
                 USING (game_id, poss_num)""",
            conn, params={"g": df.game_id.astype(str).tolist(), "p": df.poss_num.astype(int).tolist()})
    out = df.drop(columns=["pred_def_action", "pred_off_action"])
    out["game_id"] = out.game_id.astype(str)
    out["poss_num"] = out.poss_num.astype(int)
    return out.merge(cur, on=["game_id", "poss_num"], how="left")


def score(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates(["game_id", "poss_num"])
    rows = []
    d = df[df.true_def_action.astype("string").fillna("") != ""]
    for lab in ["foul_trailing", "foul_up3"]:
        pred, true = d.pred_def_action == lab, d.true_def_action == lab
        rows.append({"label": lab, "n_pred": int(pred.sum()), "correct": int((pred & true).sum()),
                     "precision": (pred & true).sum() / max(pred.sum(), 1),
                     "recall_in_sample": (pred & true).sum() / max(true.sum(), 1)})
    o = df[df.true_off_action.astype("string").fillna("") != ""]
    for lab in ["shoot2", "shoot3", "hold", "other"]:
        pred, true = o.pred_off_action == lab, o.true_off_action == lab
        rows.append({"label": lab, "n_pred": int(pred.sum()), "correct": int((pred & true).sum()),
                     "precision": (pred & true).sum() / max(pred.sum(), 1),
                     "recall_in_sample": (pred & true).sum() / max(true.sum(), 1)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m clutch.audit")
    ap.add_argument("command", choices=["sample", "score", "refresh"])
    ap.add_argument("--path", type=Path, default=AUDIT_PATH, help="audit CSV (default: %(default)s)")
    ap.add_argument("--seed", type=int, default=7, help="sampling seed; use a new one for a fresh sample")
    args = ap.parse_args()
    path = args.path
    if args.command == "sample":
        if path.exists():
            raise SystemExit(f"{path} exists; delete it first to resample (keeps your labels safe)")
        path.parent.mkdir(exist_ok=True)
        s = sample(args.seed)
        s.to_csv(path, index=False)
        print(f"wrote {len(s)} possessions to {path}")
    elif args.command == "refresh":
        df = pd.read_csv(path, dtype={"game_id": str})
        for c in ("pred_def_action", "pred_off_action"):
            if f"{c}_at_sampling" not in df:
                df.insert(df.columns.get_loc(c) + 1, f"{c}_at_sampling", df[c])
        cur = current_labels(df[["game_id", "poss_num", "pred_def_action", "pred_off_action"]])
        df["pred_def_action"] = cur.pred_def_action.to_numpy()
        df["pred_off_action"] = cur.pred_off_action.to_numpy()
        df.to_csv(path, index=False)
        print(f"updated predictions in {path}")
    else:
        df = pd.read_csv(path, dtype={"game_id": str})
        if "pred_def_action_at_sampling" in df:
            first = df.assign(pred_def_action=df.pred_def_action_at_sampling,
                              pred_off_action=df.pred_off_action_at_sampling)
            print("Labels when the sample was drawn:")
            print(score(first).round(3).to_string(index=False))
        else:
            print("Labels when the sample was drawn:")
            print(score(df).round(3).to_string(index=False))
        print("\nCurrent labeler (staging.possession_labels):")
        print(score(current_labels(df)).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
