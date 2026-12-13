import pandas as pd
from retention.decomposition import detect_incidents, robust_z

def test_robust_z_ignores_one_outlier():
    z = robust_z(pd.Series([0.04, 0.05, 0.045, 0.05, 0.99]))
    assert z.iloc[-1] > 50 and z.iloc[:4].abs().max() < 2

def test_detect_incidents_flags_only_the_outage_month():
    rows = [{"target_month": m, "payment_method_id": 39, "n": 70000, "churn_rate": r}
            for m, r in zip(range(6), [0.03, 0.04, 0.035, 0.998, 0.03, 0.04])]
    rows += [{"target_month": 3, "payment_method_id": 41, "n": 400000, "churn_rate": 0.05}]
    flagged = detect_incidents(pd.DataFrame(rows))
    assert list(zip(flagged.target_month, flagged.payment_method_id)) == [(3, 39)]
    assert flagged.severity.tolist() == ["incident"]

def test_small_segments_are_ignored():
    rows = [{"target_month": m, "payment_method_id": 7, "n": 100, "churn_rate": r} for m, r in enumerate([0.0, 0.0, 1.0])]
    assert detect_incidents(pd.DataFrame(rows)).empty
