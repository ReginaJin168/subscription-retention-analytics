import numpy as np
import pandas as pd
from retention.passive import recovery_curve, revenue_scenarios, winback_km

def test_recovery_curve_only_counts_lapsed_renewals():
    gaps = pd.Series([-3, 0, 1, 2, 10, None, None, 40], dtype="Int64")  # nullable, as DuckDB returns; 6 lapsed
    c = recovery_curve(gaps).set_index("day_after_expiry")
    assert c.n_lapsed.iloc[0] == 6
    assert c.loc[2, "recovered_share"] == 2 / 6 and c.loc[29, "recovered_share"] == 3 / 6

def test_km_handles_censoring():
    r, _ = winback_km(np.array([10, 20, 30, 40]), np.array([1, 0, 1, 0]), "x", at=(15,))
    assert abs(r["returned_by_15d"] - 0.25) < 1e-9

def test_revenue_scenarios_scale_linearly():
    s = revenue_scenarios(1000.0, (0.1, 0.2), months_kept=6)
    assert s.revenue_over_horizon.tolist() == [600.0, 1200.0]
