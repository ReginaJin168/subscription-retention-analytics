"""Retention dashboard. Reads only the aggregate tables in outputs/ (no user-level data), so it runs anywhere.

    streamlit run app/dashboard.py
"""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

OUT = Path(__file__).resolve().parents[1] / "outputs"
T = OUT / "tables"
BLUE, ORANGE, GREEN, GREY, RED = "#4C78A8", "#F58518", "#54A24B", "#9D9D9D", "#E45756"
TYPE_COLORS = {"passive_lapse": BLUE, "manual_nonrenewal": ORANGE, "active_cancel": RED}

st.set_page_config(page_title="Subscription retention", layout="wide")


@st.cache_data
def t(name: str) -> pd.DataFrame:
    return pd.read_csv(T / f"{name}.csv")


def pct(x: float, d: int = 1) -> str:
    return f"{x * 100:.{d}f}%"


def twd(x: float) -> str:
    return f"NT${x / 1e6:,.1f}M"


st.title("Subscription retention: KKBox, framed as a recurring-billing business")
st.caption("16.6M renewal decisions, Mar 2015 to Feb 2017. Labels replicate Kaggle's WSDM churn definition "
           "(no renewal within 30 days of expiry); 98.4% agreement with the official February labels.")

mr = t("monthly_retention").assign(target_month=lambda d: pd.to_datetime(d.target_month))
tp = t("trial_vs_paid").assign(target_month=lambda d: pd.to_datetime(d.target_month))
paid = tp[tp.population == "paid subscription"]
ct = t("churn_by_type")

c = st.columns(4)
c[0].metric("Paid renewal decisions", f"{mr.candidates.sum() / 1e6:.1f}M", "of 16.6M incl. trials", delta_color="off")
c[1].metric("Paid-subscription churn (median month)", pct(paid.churn_rate.median()))
c[2].metric("Churned revenue that was passive", pct(ct.set_index("churn_type").revenue_share["passive_lapse"]))
c[3].metric("Biggest billing incident", "72,813 users", "method 39, Mar 2016", delta_color="off")

tabs = st.tabs(["Where churn comes from", "Billing incidents", "Who will churn", "Does a discount help",
                "Passive churn and recovery", "Monitoring", "Auto-renew and price", "Lifetime value", "Discount targeting",
                "Monthly report"])

with tabs[0]:
    l, r = st.columns([3, 2])
    with l:
        shares = mr.melt("target_month", ["passive_lapse_share", "manual_nonrenewal_share", "active_cancel_share"],
                         var_name="type", value_name="share")
        shares["type"] = shares.type.str.replace("_share", "")
        shares = shares.merge(mr[["target_month", "churn_rate"]])
        shares["rate"] = shares.share * shares.churn_rate * 100
        fig = px.bar(shares, x="target_month", y="rate", color="type", color_discrete_map=TYPE_COLORS,
                     labels={"rate": "Churn rate (%)", "target_month": "", "type": ""})
        fig.add_scatter(x=mr.target_month, y=mr.churn_rate_ex_incidents * 100, name="excl. billing incidents",
                        mode="lines", line=dict(color="black", dash="dash"))
        fig.update_layout(title="Monthly churn by type", legend=dict(orientation="h", y=-0.15), height=420)
        st.plotly_chart(fig, width='stretch')
    with r:
        fig = px.line(tp, x="target_month", y="churn_rate", color="population",
                      color_discrete_map={"paid subscription": BLUE, "trial / free": GREY},
                      labels={"churn_rate": "Churn / non-conversion rate", "target_month": "", "population": ""})
        fig.update_layout(title="Paid subscriptions vs trials", yaxis_tickformat=".0%", height=420,
                          legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(fig, width='stretch')
    tn = t("churn_by_tenure")
    order = ["0 (first renewal)", "1-2", "3-5", "6-11", "12+"]
    fig = px.bar(tn[(tn.renewal_mode != "cancelled") & (tn.population == "paid subscription")], x="prior_cycles", y="churn_rate", color="renewal_mode",
                 barmode="group", category_orders={"prior_cycles": order}, color_discrete_map={"auto_renew": BLUE, "manual": ORANGE},
                 labels={"prior_cycles": "Renewals completed before this one", "churn_rate": "Churn rate", "renewal_mode": ""})
    fig.update_layout(title="Paid subscriptions: churn is highest at the first renewal (trials excluded)", yaxis_tickformat=".0%", height=360)
    st.plotly_chart(fig, width='stretch')
    st.dataframe(ct.assign(revenue_share=ct.revenue_share.map(pct),
                           churned_monthly_revenue=ct.churned_monthly_revenue.map(twd)), hide_index=True)

with tabs[1]:
    st.markdown("A payment method where **almost every auto-renew user fails at once** is a billing outage, not a "
                "change in user intent. Detected with a robust z-score of each method's churn against its own history.")
    inc = t("incident_winback")
    inc_show = inc.assign(churn_rate=inc.churn_rate.map(pct), returned=inc.returned.map(pct),
                          same_method=inc.same_method.map(pct), lost_revenue_while_away=inc.lost_revenue_while_away.map(twd))
    st.dataframe(inc_show, hide_index=True, width='stretch')
    big = inc.loc[inc.lost_revenue_while_away.idxmax()]
    st.info(f"Method {int(big.payment_method_id)} in {big.target_month[:7]}: {pct(big.returned)} of affected users came back, "
            f"{pct(big.same_method)} on the same method, after a median {int(big.median_days_to_return)} days. "
            f"Revenue lost while they were away: {twd(big.lost_revenue_while_away)}.")

with tabs[2]:
    mm = t("model_metrics")
    st.markdown("Train 2015-03 to 2016-08, calibrate on 2016-09 to 11, test on 2016-12 to 2017-02. Paid subscriptions only; "
                "billing-incident cells removed from training. Every feature is computed from transactions before the target month.")
    st.dataframe(mm.drop(columns="best_iteration").round(4), hide_index=True, width='stretch')
    l, r = st.columns(2)
    with l:
        bm = t("metrics_by_month")
        fig = go.Figure([go.Bar(x=bm.target_month, y=bm.roc_auc, marker_color=[RED, BLUE, BLUE], text=bm.roc_auc.round(3))])
        fig.update_layout(title="Test ROC-AUC by month: December breaks", yaxis_range=[0.5, 1], height=340)
        st.plotly_chart(fig, width='stretch')
        st.caption("December 2016: churn on payment method 41 jumped from 0.7% to 3.7%. A user-level model cannot see a "
                   "payment-side shock; the monitor catches it instead (Monitoring tab).")
    with r:
        sh = t("shap_importance").head(12).iloc[::-1]
        fig = px.bar(sh, x="mean_abs_shap", y="feature", orientation="h", color_discrete_sequence=[BLUE])
        fig.update_layout(title="What drives the score (mean |SHAP|)", height=340, yaxis_title="", xaxis_title="")
        st.plotly_chart(fig, width='stretch')
    l, r = st.columns(2)
    with l:
        st.markdown("**Leakage check**: one feature counted over the whole table (including the future)")
        st.dataframe(t("leakage_check")[["setup", "roc_auc", "pr_auc"]].round(3), hide_index=True)
    with r:
        st.markdown("**Does listening behaviour add signal?** (March 2017, Kaggle's corrected labels, 5-fold CV)")
        st.dataframe(t("usage_value")[["features", "roc_auc_mean", "pr_auc_mean", "roc_auc_sd"]].round(4), hide_index=True)

with tabs[3]:
    st.markdown("**Question:** does paying 119 instead of 149 for one cycle lower churn at the next renewal? "
                "Discounts were targeted, so a raw comparison is confounded. Two doubly-robust estimators with "
                "cross-fitted LightGBM nuisance models; propensity trimmed to (0.01, 0.99).")
    ce = t("causal_estimates")
    fig = go.Figure(go.Scatter(x=ce.effect * 100, y=ce.estimator, mode="markers", marker=dict(size=10, color=BLUE),
                               error_x=dict(type="data", array=1.96 * ce.se * 100)))
    fig.add_vline(x=0, line_color=GREY)
    fig.update_layout(title="Effect on next-renewal churn (percentage points, 95% CI)", height=300,
                      xaxis_title="pp", yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig, width='stretch')
    l, r = st.columns(2)
    with l:
        st.markdown("**By segment (ATT)**")
        st.dataframe(t("causal_heterogeneity").dropna().round(4), hide_index=True)
        st.markdown("**Placebo**: 'effect' of the discount on churn that happened *before* it")
        st.dataframe(t("causal_placebo").round(4), hide_index=True)
    with r:
        st.markdown("**Overlap**: users per propensity bin")
        st.dataframe(t("causal_overlap"), hide_index=True)
    st.subheader("Break-even calculator")
    a, b, c3 = st.columns(3)
    effect = a.slider("Churn reduction (pp)", 0.0, 3.0, 0.61, 0.01)
    months = b.slider("Months a saved user stays", 1, 36, 12)
    price = c3.number_input("Monthly price (NT$)", value=149)
    gain, cost = effect / 100 * months * price * 1000, 30 * 1000
    st.metric("Per 1,000 discounted users: revenue kept vs discount cost",
              f"NT${gain:,.0f} vs NT${cost:,.0f}", f"{'+' if gain >= cost else ''}{gain - cost:,.0f}")

with tabs[4]:
    l, r = st.columns(2)
    rc = t("recovery_curves")
    with l:
        sub = rc[rc.renewal_mode.isin(["auto_renew", "manual"])]
        fig = px.line(sub, x="day_after_expiry", y="recovered_share", color="renewal_mode",
                      color_discrete_map={"auto_renew": BLUE, "manual": ORANGE},
                      labels={"recovered_share": "Recovered", "day_after_expiry": "Days after expiry", "renewal_mode": ""})
        fig.update_layout(title="Renewals not done by expiry: share recovered by day N", yaxis_tickformat=".0%", height=380)
        st.plotly_chart(fig, width='stretch')
    with r:
        wb = t("winback_survival")
        long = wb.melt("churn_type", [c for c in wb if c.startswith("returned_by")], var_name="h", value_name="share")
        long["days"] = long.h.str.extract(r"(\d+)").astype(int)
        fig = px.line(long, x="days", y="share", color="churn_type", markers=True, color_discrete_map=TYPE_COLORS,
                      labels={"share": "Returned", "days": "Days after churn", "churn_type": ""})
        fig.update_layout(title="After churn: who comes back (Kaplan-Meier, incidents excluded)", yaxis_tickformat=".0%", height=380)
        st.plotly_chart(fig, width='stretch')
    st.markdown("**Recovery scenarios** (assumptions, not estimates): recover X% more passive lapses, each kept 12 months.")
    sc = t("passive_revenue_scenarios")
    st.dataframe(sc.assign(monthly_revenue_recovered=sc.monthly_revenue_recovered.map(twd),
                           revenue_over_horizon=sc.revenue_over_horizon.map(twd)), hide_index=True)

with tabs[5]:
    st.markdown("Dagster runs a monitor after each monthly refresh. Rules: segment churn anomaly (robust z), "
                "level shift (≥3× the 3-month median and ≥1pp), score drift (PSI), calibration drift (>25% off).")
    rows = []
    for f in sorted((OUT / "alerts").glob("*.json")):
        alerts = json.loads(f.read_text())
        rows += [{"month": f.stem, **a} for a in alerts] or [{"month": f.stem, "severity": "ok", "check": "", "segment": "", "message": "no alerts"}]
    al = pd.DataFrame(rows)
    st.dataframe(al[["month", "severity", "check", "segment", "message"]], hide_index=True, width='stretch')

with tabs[6]:
    st.markdown("**Natural experiment.** In April 2016, payment method 36 moved its users from *manual payment at NT$150* to "
                "*auto-renew at NT$180*. Users paying through method 38 (manual, NT$149) did not change and tracked method 36 "
                "closely before. Difference-in-differences, Oct 2015 to Aug 2016.")
    d = t("pricing_did")
    main = d.iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric("Effect on churn", f"{main.did * 100:+.2f} pp", f"95% CI {main.ci_low * 100:.2f} to {main.ci_high * 100:.2f}", delta_color="off")
    c2.metric("If trends drifted as much as before", f"{main.effect_if_violation_as_large_as_pre * 100:+.2f} pp", delta_color="off")
    rv = t("pricing_revenue")
    c3.metric("Kept revenue per renewal decision (DiD)", f"NT${rv.change.iloc[-1]:+.1f}", delta_color="off")
    st.image(str(OUT / "figures" / "pricing_event_study.png"))
    st.markdown("**The package is identified, not its parts.** Descriptively, after the change method-36 users still paying "
                "manually churned at about the comparison group's rate despite the higher price; those on auto-renew churned far less.")
    st.dataframe(t("pricing_mechanism").round(4), hide_index=True)

with tabs[7]:
    st.markdown("**Shifted-beta-geometric model** (Fader & Hardie): each subscriber has a fixed churn probability per renewal, "
                "varying across subscribers. Fitted on renewals 1-6 of the Mar-Aug 2015 cohorts, checked on renewals 7-18.")
    lp = t("ltv_sbg_params")
    st.dataframe(lp[["segment", "subscribers", "alpha", "beta", "mean_theta", "holdout_mape_renewals_7_18",
                     "discounted_expected_months_5y", "ltv_5y_ntd"]].round(3), hide_index=True, width='stretch')
    st.image(str(OUT / "figures" / "ltv_sbg.png"))
    st.caption("Auto-renew survival steps down around renewals 7 and 13, months with payment-method anomalies: calendar "
               "shocks the sBG model cannot represent, which is why it over-predicts their survival at 18 months.")

with tabs[8]:
    st.markdown("**Off-policy evaluation.** Doubly-robust value of discount rules on historical renewals, net of the NT$30 "
                "discount, assuming a retained subscriber pays NT$149 for 12 months. Per 1,000 eligible subscribers.")
    pv = t("policy_values")
    st.dataframe(pv[["policy", "share_discounted", "discounts_in_low_overlap_share", "churn_if_followed",
                     "gain_vs_no_discount_per_1000", "ci_low_per_1000", "ci_high_per_1000"]].round(3), hide_index=True, width='stretch')
    st.caption("'Low overlap' = discounts given to users KKBox almost never discounted (propensity < 5%). Gains there rest "
               "on model extrapolation: treat them as hypotheses for an experiment.")
    st.dataframe(t("policy_sensitivity").round(0), hide_index=True)

with tabs[9]:
    reports = sorted((OUT / "reports").glob("*.html"))
    if reports:
        pick = st.selectbox("Month", [r.stem for r in reports], index=len(reports) - 1)
        st.iframe(OUT / "reports" / f"{pick}.html", height=1100)   # our own generated file; alert text is HTML-escaped
    else:
        st.info("Run `make report` to generate the monthly reports.")
