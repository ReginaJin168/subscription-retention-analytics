"""Stage 4: does a one-cycle discount (149 -> 119) change churn at the next renewal?

Observational data: discounted users were chosen by KKBox's promotions, not at random. We estimate the effect
under 'no unmeasured confounding given pre-treatment history' with two doubly-robust estimators, then probe how
fragile that assumption is (overlap, placebo outcome, E-value, subgroup effects).
"""
import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import KFold

from retention.config import DB, SEED, TABLES
from retention.model import CAT, prep

# pre-treatment covariates only: every feature that contains the discounted payment itself is rebuilt or dropped
X_NUM = ["tenure_days", "days_since_last_txn", "expire_day_of_month", "price_change", "n_txn", "n_cancel",
         "n_cancel_180d", "n_txn_90d", "prior_discounts", "n_free", "n_manual", "n_payment_methods",
         "lifetime_paid_before", "prior_churns", "prior_renewal_cycles", "age", "days_since_registration",
         "last_auto_renew"]
X = X_NUM + CAT


def load(con, control_pct: int = 15) -> pd.DataFrame:
    inc = pd.read_csv(TABLES / "billing_incidents.csv").query("severity == 'incident'")
    con.register("incidents", inc[["target_month", "payment_method_id"]].astype({"target_month": "datetime64[ns]"}))
    df = con.execute("""
        select p.*, (p.last_amount_paid = 119)::int as t,
               p.n_discounted - (p.last_amount_paid = 119)::int as prior_discounts,
               p.lifetime_paid - p.last_amount_paid as lifetime_paid_before
        from fct_renewal_panel p
        anti join incidents i on i.target_month = p.target_month and i.payment_method_id = p.payment_method_id
        where p.current_plan_days = 30 and p.last_list_price = 149 and not p.last_is_cancel
          and p.last_amount_paid in (119, 149)
          and (p.last_amount_paid = 119 or hash(p.msno || p.target_month::varchar) % 100 < ?)
        order by p.msno, p.target_month""", [control_pct]).df()   # fixed row order -> fixed folds
    df["y"] = df.is_churn.astype(int)
    return prep(df)


def _lgbm(classifier: bool):
    kw = dict(n_estimators=300, learning_rate=0.05, num_leaves=63, min_child_samples=300, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, random_state=SEED, deterministic=True, force_row_wise=True, verbose=-1, n_jobs=8)
    return lgb.LGBMClassifier(**kw) if classifier else lgb.LGBMRegressor(**kw)


def cross_fit(df: pd.DataFrame, y: str, t: str, x: list[str], folds: int = 5, seed: int = SEED) -> tuple[np.ndarray, ...]:
    """Out-of-fold nuisance predictions: e(x)=P(T=1|x), m(x)=E[Y|x], mu0(x)=E[Y|x,T=0], mu1(x)=E[Y|x,T=1]."""
    n = len(df); e, m, mu0, mu1 = (np.zeros(n) for _ in range(4))
    for a, b in KFold(folds, shuffle=True, random_state=seed).split(df):
        A, B = df.iloc[a], df.iloc[b]
        e[b] = _lgbm(True).fit(A[x], A[t]).predict_proba(B[x])[:, 1]
        m[b] = _lgbm(True).fit(A[x], A[y]).predict_proba(B[x])[:, 1]
        for arm, store in ((0, mu0), (1, mu1)):
            Aa = A[A[t] == arm]
            store[b] = _lgbm(True).fit(Aa[x], Aa[y]).predict_proba(B[x])[:, 1]
    return e, m, mu0, mu1


def dml_plr(yv: np.ndarray, tv: np.ndarray, m: np.ndarray, e: np.ndarray) -> tuple[float, float]:
    """Partially linear model (Chernozhukov et al. 2018): regress Y-m(x) on T-e(x). Returns (theta, se)."""
    ry, rt = yv - m, tv - e
    theta = (rt * ry).sum() / (rt * rt).sum()
    psi = (ry - theta * rt) * rt / (rt * rt).mean()
    return float(theta), float(psi.std(ddof=1) / np.sqrt(len(yv)))


def aipw(yv, tv, e, mu0, mu1, clip: float = 0.01, target: str = "ate") -> tuple[float, float]:
    """Augmented IPW. target='att' gives the effect on users who actually got the discount."""
    e = np.clip(e, clip, 1 - clip)
    if target == "ate":
        psi = mu1 - mu0 + tv * (yv - mu1) / e - (1 - tv) * (yv - mu0) / (1 - e)
        return float(psi.mean()), float(psi.std(ddof=1) / np.sqrt(len(yv)))
    p = tv.mean()
    psi = (tv * (yv - mu0) - (1 - tv) * e / (1 - e) * (yv - mu0)) / p
    return float(psi.mean()), float(psi.std(ddof=1) / np.sqrt(len(yv)))


def e_value(rr: float) -> float:
    """VanderWeele & Ding: how strong (risk-ratio scale) an unmeasured confounder would need to be to explain away rr."""
    rr = rr if rr >= 1 else 1 / rr
    return float(rr + np.sqrt(rr * (rr - 1)))


SPLIT_SEEDS = (42, 43, 44, 45, 46)


def median_aggregate(effects: np.ndarray, ses: np.ndarray) -> tuple[float, float]:
    """Repeated cross-fitting (Chernozhukov et al. 2018, sec. 3.4): median estimate across sample splits, with an SE
    that adds each split's distance from the median, so split-to-split instability widens the interval."""
    med = float(np.median(effects))
    return med, float(np.median(np.sqrt(ses ** 2 + (effects - med) ** 2)))


def _one_split(df: pd.DataFrame, yv: np.ndarray, tv: np.ndarray, seed: int) -> dict:
    e, m, mu0, mu1 = cross_fit(df, "y", "t", X, seed=seed)
    keep = (e > 0.01) & (e < 0.99)
    est = {"DML partially linear": dml_plr(yv[keep], tv[keep], m[keep], e[keep]),
           "AIPW (ATE)": aipw(yv[keep], tv[keep], e[keep], mu0[keep], mu1[keep]),
           "AIPW (ATT, discounted users)": aipw(yv[keep], tv[keep], e[keep], mu0[keep], mu1[keep], target="att")}
    seg = {"first renewal": df.prior_renewal_cycles.values == 0, "later renewals": df.prior_renewal_cycles.values > 0}
    het = {name: aipw(yv[keep & msk], tv[keep & msk], e[keep & msk], mu0[keep & msk], mu1[keep & msk], target="att")
           for name, msk in seg.items()}
    pdf = df.assign(placebo=(df.prior_churns > 0).astype(int))
    xp = [c for c in X if c not in ("prior_churns", "prior_renewal_cycles")]
    pe, _, p0, p1 = cross_fit(pdf, "placebo", "t", xp, folds=3, seed=seed)
    pk = (pe > 0.01) & (pe < 0.99)
    placebo = aipw(pdf.placebo.values[pk].astype(float), tv[pk], pe[pk], p0[pk], p1[pk])
    return {"est": est, "het": het, "placebo": placebo, "e": e, "keep": keep}


def run(con, seeds: tuple[int, ...] = SPLIT_SEEDS) -> dict[str, pd.DataFrame]:
    df = load(con)
    yv, tv = df.y.values.astype(float), df.t.values.astype(float)
    splits = [_one_split(df, yv, tv, s) for s in seeds]

    naive = yv[tv == 1].mean() - yv[tv == 0].mean()
    rows = [{"estimator": "naive difference", "effect": naive, "se": np.sqrt(yv[tv == 1].var() / (tv == 1).sum() + yv[tv == 0].var() / (tv == 0).sum()),
             "split_min": naive, "split_max": naive}]
    for name in splits[0]["est"]:
        eff = np.array([sp["est"][name][0] for sp in splits]); ses = np.array([sp["est"][name][1] for sp in splits])
        med, se = median_aggregate(eff, ses)
        rows.append({"estimator": name, "effect": med, "se": se, "split_min": eff.min(), "split_max": eff.max()})
    est = pd.DataFrame(rows)
    est["ci_low"], est["ci_high"] = est.effect - 1.96 * est.se, est.effect + 1.96 * est.se
    est["p_value"] = 2 * stats.norm.sf(np.abs(est.effect / est.se))
    att = est.set_index("estimator").effect["AIPW (ATT, discounted users)"]
    keep0 = splits[0]["keep"]
    treated_churn = yv[keep0 & (tv == 1)].mean()
    est["e_value"] = np.nan
    est.loc[est.estimator.str.startswith("AIPW (ATT"), "e_value"] = e_value(treated_churn / (treated_churn - att))
    est["n_treated"], est["n_control_sampled"] = int(tv[keep0].sum()), int((1 - tv[keep0]).sum())
    est["n_splits"] = len(seeds)

    pe_ = np.array([sp["placebo"][0] for sp in splits]); ps_ = np.array([sp["placebo"][1] for sp in splits])
    pa, pse = median_aggregate(pe_, ps_)
    placebo = pd.DataFrame([{"outcome": "churned at an earlier renewal (pre-treatment)", "aipw_effect": pa, "se": pse,
                             "p_value": 2 * stats.norm.sf(abs(pa / pse)), "split_min": pe_.min(), "split_max": pe_.max()}])

    e = np.mean([sp["e"] for sp in splits], axis=0)
    overlap = pd.DataFrame({"t": tv, "e": e}).assign(bin=lambda d: pd.cut(d.e, [0, .01, .05, .1, .2, .4, .6, .8, .99, 1]))\
        .groupby(["bin", "t"], observed=False).size().unstack(fill_value=0).reset_index()
    overlap.columns = ["propensity_bin", "control", "treated"]; overlap["propensity_bin"] = overlap.propensity_bin.astype(str)

    het = []
    for name in splits[0]["het"]:
        eff = np.array([sp["het"][name][0] for sp in splits]); ses = np.array([sp["het"][name][1] for sp in splits])
        med, se = median_aggregate(eff, ses)
        msk = keep0 & ((df.prior_renewal_cycles.values == 0) if name == "first renewal" else (df.prior_renewal_cycles.values > 0))
        het.append({"segment": name, "n_treated": int(tv[msk].sum()), "att": med, "se": se, "treated_churn": yv[msk & (tv == 1)].mean()})
    out = {"causal_estimates": est, "causal_placebo": placebo, "causal_overlap": overlap,
           "causal_heterogeneity": pd.DataFrame(het)}
    for k, v in out.items():
        v.to_csv(TABLES / f"{k}.csv", index=False)
    return out


if __name__ == "__main__":
    with duckdb.connect(str(DB), read_only=True) as con:
        r = run(con)
    for k, v in r.items():
        print(k); print(v.round(4).to_string(index=False)); print()
