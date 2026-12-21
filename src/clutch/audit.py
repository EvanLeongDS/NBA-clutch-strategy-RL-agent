"""Hand-label audit of the decision labeler (staging.possession_labels).

    python -m clutch.audit sample   # write audit/label_audit.csv (stratified sample)
    python -m clutch.audit score    # precision/recall once true_* columns are filled in

Fill in `true_def_action` (foul_trailing / foul_up3 / defend) and
`true_off_action` (shoot2 / shoot3 / hold / run_out_clock / turnover / other,
blank when the defense fouled first) by reading the events column or watching
the clip on nba.com (search the game id).
"""

from __future__ import annotations

import argparse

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


def score(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    d = df[df.true_def_action.astype("string").fillna("") != ""]
    for lab in ["foul_trailing", "foul_up3"]:
        pred, true = d.pred_def_action == lab, d.true_def_action == lab
        rows.append({"label": lab, "n_pred": int(pred.sum()),
                     "precision": (pred & true).sum() / max(pred.sum(), 1),
                     "recall_in_sample": (pred & true).sum() / max(true.sum(), 1)})
    o = df[df.true_off_action.astype("string").fillna("") != ""]
    for lab in ["shoot2", "shoot3", "hold"]:
        pred, true = o.pred_off_action == lab, o.true_off_action == lab
        rows.append({"label": lab, "n_pred": int(pred.sum()),
                     "precision": (pred & true).sum() / max(pred.sum(), 1),
                     "recall_in_sample": (pred & true).sum() / max(true.sum(), 1)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m clutch.audit")
    ap.add_argument("command", choices=["sample", "score"])
    args = ap.parse_args()
    if args.command == "sample":
        if AUDIT_PATH.exists():
            raise SystemExit(f"{AUDIT_PATH} exists; delete it first to resample (keeps your labels safe)")
        AUDIT_PATH.parent.mkdir(exist_ok=True)
        s = sample()
        s.to_csv(AUDIT_PATH, index=False)
        print(f"wrote {len(s)} possessions to {AUDIT_PATH}")
    else:
        print(score(pd.read_csv(AUDIT_PATH)).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
