"""Week-1 exit criterion: the decision labeler is >= 90% precise on a
hand-labeled sample (audit/label_audit.csv). Skipped until labels exist."""

import pandas as pd
import pytest

from clutch.audit import AUDIT_PATH, score


def _labeled():
    if not AUDIT_PATH.exists():
        return None
    df = pd.read_csv(AUDIT_PATH)
    return df if (df.true_def_action.astype("string").fillna("") != "").sum() >= 30 else None


@pytest.mark.skipif(_labeled() is None, reason="audit/label_audit.csv not hand-labeled yet")
def test_labeler_precision_at_least_90_percent():
    s = score(_labeled())
    s = s[s.n_pred >= 10]
    assert (s.precision >= 0.90).all(), s.to_string()


def test_what_the_defense_wanted():
    """Behind with the shot clock off, every possession counts as a chase unless the defense let the clock
    run; with the shot clock on, a possession over in under 6 seconds without a foul says nothing."""
    from clutch.features import labels
    rows = [  # start, end, the offense's margin, defense, offense
        (20.0, 18.0, 2, "foul_trailing", "other"),       # fouled
        (20.0, 18.5, 2, "defend", "turnover"),           # a steal while chasing
        (20.0, 0.0, 2, "defend", "run_out_clock"),       # let the clock run
        (3.0, 0.0, 2, "defend", "run_out_clock"),        # too little time to tell
        (40.0, 37.0, 2, "defend", "shoot2"),             # shot clock on, over in 3 s
        (40.0, 30.0, 2, "defend", "shoot2"),             # shot clock on, defended
        (20.0, 12.0, -2, "defend", "shoot2")]            # the defense leads
    p = pd.DataFrame(rows, columns=["start_clock", "end_clock", "margin_start", "def_action", "off_action"])
    went, known = labels.defense_choice(p)
    assert went.tolist() == [True, True, False, True, False, False, False]
    assert known.tolist() == [True, True, True, False, False, True, True]
