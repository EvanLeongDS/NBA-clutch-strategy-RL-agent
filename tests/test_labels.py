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
