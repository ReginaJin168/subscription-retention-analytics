"""The estimators must recover a known effect on simulated confounded data where the naive difference is biased."""
import numpy as np
import pandas as pd
from retention.causal import aipw, cross_fit, dml_plr, e_value

def simulate(n=40_000, effect=-0.05, seed=1):
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.uniform(size=n)
    t = (rng.uniform(size=n) < 1 / (1 + np.exp(-(1.5 * x1 - 1)))).astype(int)  # confounded: high x1 -> treated
    p = np.clip(0.15 + 0.08 * x1 + 0.05 * x2 + effect * t, 0.01, 0.99)          # and high x1 -> churn
    return pd.DataFrame({"x1": x1, "x2": x2, "t": t, "y": (rng.uniform(size=n) < p).astype(int)})

def test_naive_is_biased_but_dr_estimators_recover_effect():
    df = simulate()
    naive = df.y[df.t == 1].mean() - df.y[df.t == 0].mean()
    assert naive > 0  # confounding flips the sign
    e, m, mu0, mu1 = cross_fit(df, "y", "t", ["x1", "x2"], folds=3)
    y, t = df.y.values.astype(float), df.t.values.astype(float)
    th, se = dml_plr(y, t, m, e); a, ase = aipw(y, t, e, mu0, mu1)
    assert abs(th + 0.05) < 3 * se + 0.01 and abs(a + 0.05) < 3 * ase + 0.01

def test_e_value_known_values():
    assert abs(e_value(2.0) - (2 + np.sqrt(2))) < 1e-9 and e_value(0.5) == e_value(2.0)

def test_median_aggregation_widens_se_when_splits_disagree():
    from retention.causal import median_aggregate
    med, se = median_aggregate(np.array([-0.01, -0.01, -0.01]), np.array([0.002] * 3))
    assert med == -0.01 and abs(se - 0.002) < 1e-12
    med, se = median_aggregate(np.array([-0.02, -0.01, 0.0]), np.array([0.002] * 3))
    assert med == -0.01 and se > 0.002
