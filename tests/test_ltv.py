import numpy as np
from retention.ltv import discounted_lifetime, fit_sbg, sbg_churn_at, sbg_survival

def simulate(alpha, beta, n=40_000, horizon=24, seed=0):
    rng = np.random.default_rng(seed)
    theta = rng.beta(alpha, beta, n)
    t = rng.geometric(theta)                     # renewal at which each subscriber churns
    churned = t <= horizon
    return t[churned], np.full((~churned).sum(), horizon)

def test_fit_recovers_parameters_with_censoring():
    a, b = fit_sbg(*simulate(0.8, 4.0))
    assert abs(a - 0.8) < 0.1 and abs(b - 4.0) < 0.5

def test_survival_and_churn_are_consistent():
    t = np.arange(1, 30)
    s = sbg_survival(1.2, 3.0, np.arange(0, 30))
    assert np.allclose(s[:-1] - s[1:], sbg_churn_at(1.2, 3.0, t))
    assert s[0] == 1.0

def test_heterogeneity_makes_churn_fall_with_tenure():
    s = sbg_survival(0.5, 3.0, np.arange(0, 10)); h = 1 - s[1:] / s[:-1]
    assert np.all(np.diff(h) < 0)

def test_discounted_lifetime_matches_geometric_limit():
    # nearly homogeneous theta=0.1 with no discounting: expected paid months = 1/theta = 10
    assert abs(discounted_lifetime(1e4 * 0.1, 1e4 * 0.9, d=0.0) - 10) < 0.05
