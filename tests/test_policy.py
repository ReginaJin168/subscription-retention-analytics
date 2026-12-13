"""On simulated data where only half the users respond to the discount, the targeted policy must beat both
'everyone' and 'nobody', and the DR estimator must be unbiased for a policy that was never actually run."""
import numpy as np
from retention.policy import dr_churn, evaluate

def sim(n=200_000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(size=n)
    e = 0.2 + 0.6 * x                                    # confounded assignment
    t = (rng.uniform(size=n) < e).astype(int)
    mu0 = 0.10 + 0.1 * x
    mu1 = mu0 - np.where(x > 0.5, 0.08, 0.0)             # only x > 0.5 respond
    y = (rng.uniform(size=n) < np.where(t == 1, mu1, mu0)).astype(float)
    return x, t, e, mu0, mu1, y

def test_dr_is_unbiased_for_an_unrun_policy():
    x, t, e, mu0, mu1, y = sim()
    pol = (x > 0.5).astype(int)
    truth = np.where(pol == 1, mu1, mu0).mean()
    noisy0, noisy1 = mu0 + 0.03, mu1 - 0.02              # misspecified outcome models: propensity rescues it
    assert abs(dr_churn(pol, y, t, e, noisy0, noisy1).mean() - truth) < 0.003

def test_targeting_beats_blanket_policies():
    x, t, e, mu0, mu1, y = sim()
    w = np.ones_like(y)
    r = evaluate({"nobody": np.zeros_like(t), "everyone": np.ones_like(t), "targeted": (x > 0.5).astype(int)},
                 y, t, e, mu0, mu1, w, n_boot=0).set_index("policy")
    g = r.gain_vs_no_discount_per_1000
    assert g["targeted"] > g["everyone"] and g["targeted"] > g["nobody"] == 0
