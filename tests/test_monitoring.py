import numpy as np
import pandas as pd
from retention.monitoring import calibration_drift, psi, score_drift, segment_anomalies

def _seg(rates, segment="method 39", n=70_000):
    months = pd.date_range("2015-01-01", periods=len(rates), freq="MS")
    return pd.DataFrame({"target_month": months, "segment": segment, "n": n, "churn_rate": rates})

def test_outage_is_critical_and_only_uses_the_past():
    seg = _seg([0.03, 0.035, 0.04, 0.03, 0.032, 0.036, 0.034, 0.998, 0.03])
    a = segment_anomalies(seg, "2015-08-01")
    assert len(a) == 1 and a[0].severity == "critical"
    assert segment_anomalies(seg, "2015-09-01") == []   # the month after the outage is normal again

def test_not_enough_history_means_no_alert():
    assert segment_anomalies(_seg([0.03, 0.03, 0.9]), "2015-03-01") == []

def test_psi_zero_for_same_distribution_and_large_for_shift():
    rng = np.random.default_rng(0); ref = rng.beta(1, 12, 50_000)
    assert psi(ref, rng.beta(1, 12, 50_000)) < 0.01
    assert psi(ref, rng.beta(3, 6, 50_000)) > 0.25 and score_drift(ref, rng.beta(3, 6, 50_000), "m")[0].severity == "critical"

def test_calibration_drift_threshold():
    assert calibration_drift(0.05, 0.055, "m") == [] and len(calibration_drift(0.05, 0.08, "m")) == 1
