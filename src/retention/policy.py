"""Phase 2: is there a targeting rule under which the 149 -> 119 discount pays for itself?

Off-policy evaluation on the historical renewals used in causal.py. For a policy pi(x) in {0, 1} (discount or not),
the doubly-robust estimate of its retention outcome for user i is
    Y_pi(i) = mu_pi(x_i) + 1{T_i = pi(x_i)} * (Y_i - mu_T(x_i)) / P(T_i | x_i),
with cross-fitted outcome models mu_0, mu_1 and propensity e(x). Net value per user =
    price * months_kept * (1 - churn_pi) - discount * pi(x).
Controls were sampled at CONTROL_PCT%, so rows are reweighted to the population mix of discounted / full-price users.
The uplift policy uses out-of-fold CATE estimates (mu_1 - mu_0), so no user is scored by a model that saw them.
"""
import duckdb
import numpy as np
import pandas as pd

from retention.causal import SPLIT_SEEDS, X, cross_fit, load
from retention.config import DB, SEED, TABLES

PRICE, DISCOUNT, MONTHS_KEPT, CONTROL_PCT = 149.0, 30.0, 12.0, 15


def dr_churn(policy: np.ndarray, y: np.ndarray, t: np.ndarray, e: np.ndarray, mu0: np.ndarray, mu1: np.ndarray) -> np.ndarray:
    """Per-user doubly-robust estimate of churn if `policy` had been followed."""
    mu_pi = np.where(policy == 1, mu1, mu0)
    mu_t = np.where(t == 1, mu1, mu0)
    p_t = np.where(t == 1, e, 1 - e)
    return mu_pi + (t == policy) * (y - mu_t) / p_t


def net_value(policy: np.ndarray, churn_scores: np.ndarray, price: float = PRICE, months: float = MONTHS_KEPT,
              discount: float = DISCOUNT) -> np.ndarray:
    return price * months * (1 - churn_scores) - discount * policy


def evaluate(policies: dict[str, np.ndarray], y, t, e, mu0, mu1, w, n_boot: int = 300, seed: int = SEED) -> pd.DataFrame:
    """Weighted DR value of each policy and its difference from 'discount nobody', with bootstrap CIs."""
    base = net_value(np.zeros_like(t), dr_churn(np.zeros_like(t), y, t, e, mu0, mu1))
    rng = np.random.default_rng(seed)
    idx = [rng.integers(0, len(y), len(y)) for _ in range(n_boot)]
    wavg = lambda v, ix=slice(None): float((w[ix] * v[ix]).sum() / w[ix].sum())
    rows = []
    for name, pol in policies.items():
        v = net_value(pol, dr_churn(pol, y, t, e, mu0, mu1))
        diff = v - base
        boots = np.array([wavg(diff, ix) for ix in idx])
        low = wavg(((pol == 1) & (e < 0.05)).astype(float)) / max(wavg(pol.astype(float)), 1e-12)
        rows.append({"policy": name, "share_discounted": wavg(pol.astype(float)),
                     "discounts_in_low_overlap_share": low if pol.any() else np.nan,   # e(x) < 0.05: mostly extrapolation
                     "churn_if_followed": wavg(dr_churn(pol, y, t, e, mu0, mu1)),
                     "value_per_user_ntd": wavg(v), "gain_vs_no_discount_per_1000": 1000 * wavg(diff),
                     "ci_low_per_1000": 1000 * np.quantile(boots, 0.025) if n_boot else np.nan,
                     "ci_high_per_1000": 1000 * np.quantile(boots, 0.975) if n_boot else np.nan})
    return pd.DataFrame(rows)


def run(con) -> dict[str, pd.DataFrame]:
    df = load(con, control_pct=CONTROL_PCT)
    y, t = df.y.values.astype(float), df.t.values.astype(int)
    # average out-of-fold nuisances over the same repeated splits as causal.py, so one lucky split can't drive the result
    fits = [cross_fit(df, "y", "t", X, seed=s) for s in SPLIT_SEEDS]
    e, mu0, mu1 = (np.mean([f[i] for f in fits], axis=0) for i in (0, 2, 3))
    keep = (e > 0.01) & (e < 0.99)
    df, y, t, e, mu0, mu1 = df[keep], y[keep], t[keep], e[keep], mu0[keep], mu1[keep]
    w = np.where(t == 1, 1.0, 100.0 / CONTROL_PCT)

    uplift = mu0 - mu1                                   # predicted churn reduction from the discount (out-of-fold)
    breakeven = DISCOUNT / (PRICE * MONTHS_KEPT)          # churn reduction needed to pay for one discount
    policies = {
        "discount nobody": np.zeros_like(t),
        "discount everyone": np.ones_like(t),
        "current practice (as observed)": t.copy(),
        "first renewal only": (df.prior_renewal_cycles.values == 0).astype(int),
        "uplift model: predicted gain > cost": (uplift > breakeven).astype(int),
        "uplift model: top 10%": (uplift >= np.quantile(uplift, 0.9)).astype(int),
    }
    res = evaluate(policies, y, t, e, mu0, mu1, w)
    res["breakeven_churn_reduction_pp"] = breakeven * 100

    # sensitivity: how many retained months would make each policy break even?
    sens = []
    for months in (6, 12, 24, 36):
        r = evaluate({k: policies[k] for k in ("discount everyone", "first renewal only", "uplift model: predicted gain > cost")},
                     y, t, e, mu0, mu1, w, n_boot=0)
        for _, row in r.iterrows():
            v_pol = net_value(policies[row.policy], dr_churn(policies[row.policy], y, t, e, mu0, mu1), months=months)
            v_0 = net_value(np.zeros_like(t), dr_churn(np.zeros_like(t), y, t, e, mu0, mu1), months=months)
            sens.append({"months_kept": months, "policy": row.policy,
                         "gain_vs_no_discount_per_1000": 1000 * float((w * (v_pol - v_0)).sum() / w.sum())})
    out = {"policy_values": res, "policy_sensitivity": pd.DataFrame(sens),
           "policy_uplift_distribution": pd.DataFrame({"uplift_pp": np.quantile(uplift, [0.05, .25, .5, .75, .95]) * 100,
                                                       "quantile": [0.05, .25, .5, .75, .95]})}
    for k, v in out.items():
        v.to_csv(TABLES / f"{k}.csv", index=False)
    return out


if __name__ == "__main__":
    with duckdb.connect(str(DB), read_only=True) as con:
        r = run(con)
    for k, v in r.items():
        print(k); print(v.round(3).to_string(index=False)); print()
