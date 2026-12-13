"""Phase 2: cohort retention with the shifted-beta-geometric (sBG) model and customer lifetime value.

sBG (Fader & Hardie 2007): each subscriber has a constant per-renewal churn probability theta, and theta varies across
subscribers as Beta(alpha, beta). Two parameters explain why churn falls with tenure: high-theta users leave first, so
the survivors are increasingly loyal ("sorting"), even though nobody's own risk changes.

Lifetime = consecutive renewals from the first renewal until the first churn. A churn inside a billing-outage cell is
not a decision to leave, so the lifetime is censored there instead. Cohorts: first renewal Mar-Aug 2015 on a paid
30-day plan, so every cohort has 18+ months of follow-up. Validation: fit on the first 6 renewals only, then predict
renewals 7-18 and compare with Kaplan-Meier.
"""
import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from scipy.optimize import minimize
from scipy.special import betaln

from retention.config import DB, FIGURES, TABLES

COHORTS = ("2015-03-01", "2015-08-01")
FIT_HORIZON = 6
MONTHLY_DISCOUNT = 0.01
LTV_HORIZON = 60   # months; sBG fitted on 6 renewals over-predicts survival at 18, so do not extrapolate forever


def sbg_survival(alpha: float, beta: float, t: np.ndarray) -> np.ndarray:
    """P(still subscribed after t renewals) = B(alpha, beta + t) / B(alpha, beta)."""
    t = np.asarray(t, float)
    return np.exp(betaln(alpha, beta + t) - betaln(alpha, beta))


def sbg_churn_at(alpha: float, beta: float, t: np.ndarray) -> np.ndarray:
    """P(first churn happens at renewal t), t = 1, 2, ..."""
    t = np.asarray(t, float)
    return np.exp(betaln(alpha + 1, beta + t - 1) - betaln(alpha, beta))


def fit_sbg(t_churn: np.ndarray, t_censor: np.ndarray) -> tuple[float, float]:
    """MLE. t_churn: renewal number of each observed churn (1 = churned at first renewal).
    t_censor: number of renewals survived by each censored subscriber."""
    tc, cnt_c = np.unique(t_churn, return_counts=True)
    ts, cnt_s = np.unique(t_censor, return_counts=True)

    def nll(log_ab):
        a, b = np.exp(log_ab)
        ll = (cnt_c * np.log(np.clip(sbg_churn_at(a, b, tc), 1e-300, None))).sum()
        ll += (cnt_s * np.log(np.clip(sbg_survival(a, b, ts), 1e-300, None))).sum()
        return -ll

    r = minimize(nll, x0=np.log([1.0, 5.0]), method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-6, "maxiter": 4000})
    a, b = np.exp(r.x)
    return float(a), float(b)


def discounted_lifetime(alpha: float, beta: float, d: float = MONTHLY_DISCOUNT, horizon: int = 600) -> float:
    """Expected discounted number of paid months, counting the initial payment: sum_t S(t) / (1+d)^t."""
    t = np.arange(horizon)
    return float((sbg_survival(alpha, beta, t) / (1 + d) ** t).sum())


def load(con) -> pd.DataFrame:
    inc = pd.read_csv(TABLES / "billing_incidents.csv").query("severity == 'incident'")
    con.register("incidents", inc[["target_month", "payment_method_id"]].astype({"target_month": "datetime64[ns]"}))
    return con.execute("""
        with firsts as (
            select msno, min(target_month) as cohort from fct_renewal_panel group by msno),
        seq as (
            select p.msno, f.cohort, p.target_month, p.is_churn, p.renewal_mode, p.revenue_at_risk,
                   p.prior_renewal_cycles, p.current_plan_days, p.last_free,
                   (i.target_month is not null) as in_outage,
                   row_number() over (partition by p.msno order by p.target_month) as k
            from fct_renewal_panel p join firsts f using (msno)
            left join incidents i on i.target_month = p.target_month and i.payment_method_id = p.payment_method_id
            where f.cohort between ? and ?),
        starters as (   -- first decision must be a genuine first renewal of a paid 30-day plan
            select msno, cohort, renewal_mode as first_mode, revenue_at_risk as first_price
            from seq where k = 1 and prior_renewal_cycles = 0 and current_plan_days = 30 and not last_free),
        ends as (
            select s.msno, min(q.k) filter (where q.is_churn) as first_churn_k, max(q.k) as n_obs,
                   bool_or(q.in_outage and q.is_churn and q.k = (select min(k) from seq q2 where q2.msno = s.msno and q2.is_churn)) as churn_in_outage
            from starters s join seq q using (msno) group by s.msno)
        select s.*, e.first_churn_k, e.n_obs, coalesce(e.churn_in_outage, false) as churn_in_outage
        from starters s join ends e using (msno)""", list(COHORTS)).df()


def lifetimes(df: pd.DataFrame) -> pd.DataFrame:
    """Per subscriber: duration (renewals survived) and event (1 = churned; 0 = censored at data end or at an outage)."""
    churned = df.first_churn_k.notna() & ~df.churn_in_outage
    duration = np.where(df.first_churn_k.notna(), df.first_churn_k - 1, df.n_obs)   # renewals survived
    return df.assign(duration=duration.astype(int), event=churned.astype(int))


def _fit_segment(lt: pd.DataFrame, horizon: int | None) -> tuple[float, float]:
    d, e = lt.duration.values, lt.event.values
    if horizon is not None:        # pretend we only observed the first `horizon` renewals
        e = np.where(d < horizon, e, 0)
        d = np.minimum(d, horizon)
    return fit_sbg(d[e == 1] + 1, d[e == 0])


def run(con) -> dict[str, pd.DataFrame]:
    lt = lifetimes(load(con))
    segments = {"all paid 30-day": lt, "auto-renew at first renewal": lt[lt.first_mode == "auto_renew"],
                "manual at first renewal": lt[lt.first_mode == "manual"]}
    params, curves = [], []
    ts = np.arange(0, 19)
    for name, g in segments.items():
        a_full, b_full = _fit_segment(g, None)
        a_cal, b_cal = _fit_segment(g, FIT_HORIZON)
        km = KaplanMeierFitter().fit(g.duration, g.event)
        actual = np.nan_to_num(km.survival_function_at_times(ts - 0.5).values, nan=1.0)  # P(duration >= t), as sbg_survival
        pred = sbg_survival(a_cal, b_cal, ts)
        hold = ts > FIT_HORIZON
        price = g.first_price.mean()
        dl = discounted_lifetime(a_full, b_full, horizon=LTV_HORIZON)
        params.append({"segment": name, "subscribers": len(g), "churn_events": int(g.event.sum()),
                       "alpha": a_full, "beta": b_full, "mean_theta": a_full / (a_full + b_full),
                       "holdout_mape_renewals_7_18": float(np.mean(np.abs(pred[hold] - actual[hold]) / actual[hold])),
                       "monthly_price": price, "discounted_expected_months_5y": dl, "ltv_5y_ntd": price * dl})
        # implied churn at renewal t = 1 - S(t)/S(t-1): falls with t purely through sorting
        for t in ts:
            curves.append({"segment": name, "renewal": int(t), "km_actual": float(actual[t]),
                           "sbg_fit_first_6": float(pred[t]), "sbg_fit_all": float(sbg_survival(a_full, b_full, t))})
    params = pd.DataFrame(params)
    curves = pd.DataFrame(curves)
    p = params.set_index("segment")
    gap = pd.DataFrame([{"comparison": "auto-renew vs manual at first renewal",
                         "ltv_auto": p.loc["auto-renew at first renewal", "ltv_5y_ntd"],
                         "ltv_manual": p.loc["manual at first renewal", "ltv_5y_ntd"],
                         "ltv_gap": p.loc["auto-renew at first renewal", "ltv_5y_ntd"] - p.loc["manual at first renewal", "ltv_5y_ntd"]}])
    a, b = p.loc["all paid 30-day", ["alpha", "beta"]]
    s = sbg_survival(a, b, np.arange(0, 13))
    hazard = pd.DataFrame({"renewal": np.arange(1, 13), "implied_churn": 1 - s[1:] / s[:-1]})
    out = {"ltv_sbg_params": params, "ltv_survival_curves": curves, "ltv_gap": gap, "ltv_implied_churn": hazard}
    for k, v in out.items():
        v.to_csv(TABLES / f"{k}.csv", index=False)
    _plot(curves)
    return out


def _plot(curves: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4))
    colors = {"auto-renew at first renewal": "#4C78A8", "manual at first renewal": "#F58518", "all paid 30-day": "#333333"}
    for seg, c in curves.groupby("segment"):
        ax.plot(c.renewal, c.km_actual * 100, "o", ms=3, color=colors[seg])
        ax.plot(c.renewal, c.sbg_fit_first_6 * 100, "-", lw=1.5, color=colors[seg], label=seg)
    ax.axvline(FIT_HORIZON + 0.5, color="#9D9D9D", ls="--", lw=1)
    ax.text(FIT_HORIZON + 0.8, 95, "predicted →", fontsize=8, color="#666")
    ax.set_xlabel("Renewals since the first one"); ax.set_ylabel("Still subscribed (%)")
    ax.set_title("sBG fitted on renewals 1-6 (lines) vs actual (dots)", fontsize=10)
    ax.legend(frameon=False, fontsize=8); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIGURES / "ltv_sbg.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    with duckdb.connect(str(DB), read_only=True) as con:
        r = run(con)
    for k, v in r.items():
        print(k); print(v.round(4).head(20).to_string(index=False)); print()
