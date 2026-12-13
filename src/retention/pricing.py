"""Phase 2: what happened when a payment channel moved its customers to auto-renew at a higher price?

In April 2016 payment method 36 changed from manual payment at NT$150 to auto-renew at NT$180. Users who paid through
method 38 (manual, NT$149) in Q1 2016 did not change in that window and tracked method 36 closely beforehand, so they
are the comparison group. Difference-in-differences on renewal decisions Oct 2015 - Aug 2016 (method 38's prices start
moving in Sep 2016, which ends the clean window). The estimate is the effect of the PACKAGE (auto-renew + ~20% price
rise); the two parts are not separately identified, and the module says so in its outputs.
"""
import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from retention.config import DB, FIGURES, TABLES

EVENT = pd.Timestamp("2016-04-01")      # first month with method-36 transactions at 180 / auto-renew
REF = pd.Timestamp("2016-03-01")        # reference month for the event study
WINDOW = ("2015-10-01", "2016-08-01")
TREATED, CONTROL = 36, 38


def load(con) -> pd.DataFrame:
    """User-month renewal decisions for users whose last Q1-2016 payment was via method 36 or 38."""
    return con.execute(f"""
        with cohort as (
            select msno, arg_max(payment_method_id, transaction_date) as pm
            from stg_transactions
            where not is_cancel and plan_days = 30 and amount_paid > 0
              and transaction_date between '2016-01-01' and '2016-03-31' and payment_method_id in ({TREATED}, {CONTROL})
            group by msno)
        select p.msno, p.target_month, c.pm, p.is_churn::int as churn, p.last_auto_renew::int as auto_renew,
               p.last_list_price as price, p.revenue_at_risk
        from fct_renewal_panel p join cohort c using (msno)
        where p.target_month between ? and ? and p.current_plan_days >= 30 and not p.last_free   -- paid decisions only
        """, list(WINDOW)).df()


def event_study(df: pd.DataFrame) -> pd.DataFrame:
    """churn ~ month FE + treated x month (ref = March 2016), SE clustered by user."""
    d = df.assign(treated=(df.pm == TREATED).astype(int), month=df.target_month.dt.strftime("%Y-%m"))
    months = sorted(m for m in d.month.unique() if m != REF.strftime("%Y-%m"))
    for m in months:
        d[f"tx_{m.replace('-', '_')}"] = ((d.month == m) & (d.treated == 1)).astype(int)
    terms = " + ".join(f"tx_{m.replace('-', '_')}" for m in months)
    fit = smf.ols(f"churn ~ C(month) + treated + {terms}", d).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d.msno)[0]})
    rows = [{"month": m, "event_time": (pd.Timestamp(m + "-01").to_period("M") - EVENT.to_period("M")).n,
             "coef": fit.params[f"tx_{m.replace('-', '_')}"], "se": fit.bse[f"tx_{m.replace('-', '_')}"]} for m in months]
    rows.append({"month": REF.strftime("%Y-%m"), "event_time": -1, "coef": 0.0, "se": 0.0})
    out = pd.DataFrame(rows).sort_values("event_time")
    pre = [f"tx_{m.replace('-', '_')}" for m in months if pd.Timestamp(m + "-01") < REF]
    out.attrs["pretrend_p"] = float(fit.f_test(" = ".join(pre) + " = 0" if len(pre) == 1 else ", ".join(f"{t} = 0" for t in pre)).pvalue)
    return out


def did(df: pd.DataFrame, post_start: str = "2016-05-01", event_month_excluded: bool = True) -> dict:
    """Pooled 2x2 DiD with month fixed effects; April 2016 (transition month) excluded."""
    d = df.copy()
    if event_month_excluded:
        d = d[d.target_month != EVENT]
    d["treated"] = (d.pm == TREATED).astype(int)
    d["post"] = (d.target_month >= pd.Timestamp(post_start)).astype(int)
    d["month"] = d.target_month.dt.strftime("%Y-%m")
    fit = smf.ols("churn ~ C(month) + treated + treated:post", d).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d.msno)[0]})
    b, se = fit.params["treated:post"], fit.bse["treated:post"]
    return {"did": float(b), "se": float(se), "ci_low": float(b - 1.96 * se), "ci_high": float(b + 1.96 * se),
            "p_value": float(fit.pvalues["treated:post"]), "n_obs": int(len(d)), "n_users": int(d.msno.nunique())}


def run(con) -> dict[str, pd.DataFrame]:
    df = load(con)
    es = event_study(df)
    main = did(df)
    placebo = did(df[df.target_month < EVENT], post_start="2016-01-01")   # fake event inside the pre-period

    g = df.assign(period=np.where(df.target_month < EVENT, "pre (Oct 2015-Mar 2016)",
                                  np.where(df.target_month == EVENT, "transition (Apr 2016)", "post (May-Aug 2016)")))
    summary = g.groupby(["pm", "period"]).agg(decisions=("churn", "size"), churn=("churn", "mean"),
                                              auto_renew_share=("auto_renew", "mean"), mean_list_price=("price", "mean")).reset_index()

    # revenue: expected monthly revenue kept per renewal decision = (1 - churn) x price
    s = summary.set_index(["pm", "period"])
    pre, post = "pre (Oct 2015-Mar 2016)", "post (May-Aug 2016)"
    rev = lambda pm, per: (1 - s.loc[(pm, per), "churn"]) * s.loc[(pm, per), "mean_list_price"]
    revenue = pd.DataFrame([{
        "group": f"method {pm}", "kept_revenue_per_decision_pre": rev(pm, pre), "kept_revenue_per_decision_post": rev(pm, post),
        "change": rev(pm, post) - rev(pm, pre)} for pm in (TREATED, CONTROL)])
    revenue.loc[len(revenue)] = {"group": "difference-in-differences", "kept_revenue_per_decision_pre": np.nan,
                                 "kept_revenue_per_decision_post": np.nan,
                                 "change": revenue.change.iloc[0] - revenue.change.iloc[1]}

    # mechanism (descriptive, selected): after the change, treated users who were / were not on auto-renew
    mech = (df[(df.pm == TREATED) & (df.target_month > EVENT)].groupby("auto_renew")
            .agg(decisions=("churn", "size"), churn=("churn", "mean"), mean_list_price=("price", "mean")).reset_index())

    # sensitivity (in the spirit of Rambachan & Roth 2023): allow a post-period trend violation as large as the largest
    # pre-period deviation from the reference month; the effect survives if the bound still excludes zero
    max_pre = float(es.loc[es.event_time < -1, "coef"].abs().max())
    main["max_pre_period_gap"] = max_pre
    main["effect_if_violation_as_large_as_pre"] = main["did"] + np.sign(-main["did"]) * max_pre
    est = pd.DataFrame([{"estimate": "DiD: auto-renew at 180 vs manual at ~150", **main,
                         "pretrend_joint_p": es.attrs["pretrend_p"]},
                        {"estimate": "placebo: fake event Jan 2016 (pre-period only)", **placebo, "pretrend_joint_p": np.nan}])
    out = {"pricing_did": est, "pricing_event_study": es, "pricing_summary": summary,
           "pricing_revenue": revenue, "pricing_mechanism": mech}
    for k, v in out.items():
        v.to_csv(TABLES / f"{k}.csv", index=False)
    _plot(es, df)
    return out


def _plot(es: pd.DataFrame, df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    raw = df.groupby(["target_month", "pm"]).churn.mean().unstack()
    axes[0].plot(raw.index, raw[TREATED] * 100, "o-", ms=3, color="#4C78A8", label=f"method {TREATED}: manual 150 → auto-renew 180")
    axes[0].plot(raw.index, raw[CONTROL] * 100, "o-", ms=3, color="#9D9D9D", label=f"method {CONTROL}: manual 149 (comparison)")
    axes[0].axvline(EVENT, color="#E45756", ls="--", lw=1)
    axes[0].set_ylabel("Churn at renewal (%)"); axes[0].set_title("Churn by Q1-2016 payment channel", fontsize=10)
    axes[0].legend(frameon=False, fontsize=7); axes[0].tick_params(axis="x", labelrotation=45, labelsize=7)
    axes[1].errorbar(es.event_time, es.coef * 100, yerr=1.96 * es.se * 100, fmt="o", ms=4, color="#4C78A8", capsize=2)
    axes[1].axhline(0, color="#9D9D9D", lw=1); axes[1].axvline(-0.5, color="#E45756", ls="--", lw=1)
    axes[1].set_xlabel("Months since the change (Apr 2016 = 0)"); axes[1].set_ylabel("Treated − comparison (pp)")
    axes[1].set_title(f"Event study (pre-trend joint p = {es.attrs['pretrend_p']:.2f})", fontsize=10)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIGURES / "pricing_event_study.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    with duckdb.connect(str(DB), read_only=True) as con:
        r = run(con)
    for k, v in r.items():
        print(k); print(v.round(4).to_string(index=False)); print()
