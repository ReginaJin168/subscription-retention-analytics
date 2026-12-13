"""Stage 2: where churn and churned revenue come from, and the billing incidents behind the spikes."""
import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from retention.config import DB, FIGURES, TABLES


def robust_z(x: pd.Series) -> pd.Series:
    """(x - median) / (1.4826 * MAD): a z-score that a few extreme months cannot inflate."""
    med = x.median()
    mad = (x - med).abs().median()
    return (x - med) / (1.4826 * mad) if mad > 0 else pd.Series(0.0, index=x.index)


def detect_incidents(seg: pd.DataFrame, min_n: int = 5000, z: float = 6.0) -> pd.DataFrame:
    """Flag (payment method, month) cells whose churn rate is an outlier against that method's own history."""
    seg = seg[seg.n >= min_n].copy()
    seg["z"] = seg.groupby("payment_method_id").churn_rate.transform(robust_z)
    flagged = seg[seg.z > z].copy()
    # most users of a channel failing to renew at once = billing incident; otherwise a statistical anomaly
    flagged["severity"] = np.where(flagged.churn_rate >= 0.5, "incident", "anomaly")
    return flagged.sort_values(["severity", "z"], ascending=[False, False])


def run(con: duckdb.DuckDBPyConnection) -> dict[str, pd.DataFrame]:
    out = {}
    monthly = con.sql("select * from fct_monthly_retention order by target_month").df()
    monthly["churn_rate_z"] = robust_z(monthly.churn_rate)
    out["monthly_retention"] = monthly

    out["churn_by_mode"] = con.sql("""
        select case when current_plan_days >= 30 and not last_free then 'paid subscription' else 'trial / free' end as population, renewal_mode, count(*) as decisions, avg(is_churn::int) as churn_rate,
               sum(revenue_at_risk) filter (where is_churn) as churned_revenue
        from fct_renewal_panel group by all order by population, decisions desc""").df()   # trials churn 70-90%: never pool them with paid

    out["churn_by_type"] = con.sql("""
        select churn_type, count(*) as churners, sum(revenue_at_risk) as churned_monthly_revenue,
               sum(revenue_at_risk) / sum(sum(revenue_at_risk)) over () as revenue_share
        from fct_renewal_panel where is_churn and current_plan_days >= 30 and not last_free group by 1 order by 2 desc""").df()   # paid only: trials never paid

    out["churn_by_tenure"] = con.sql("""
        select case when prior_renewal_cycles = 0 then '0 (first renewal)'
                    when prior_renewal_cycles <= 2 then '1-2' when prior_renewal_cycles <= 5 then '3-5'
                    when prior_renewal_cycles <= 11 then '6-11' else '12+' end as prior_cycles,
               renewal_mode, case when current_plan_days >= 30 and not last_free then 'paid subscription' else 'trial / free' end as population, count(*) as decisions, avg(is_churn::int) as churn_rate
        from fct_renewal_panel group by all order by all""").df()

    # trials (<= 7-day or free plans) are a conversion funnel, not subscriber retention: report them apart
    out["trial_vs_paid"] = con.sql("""
        select target_month,
               case when current_plan_days >= 30 and not last_free then 'paid subscription' else 'trial / free' end as population,
               count(*) as decisions, avg(is_churn::int) as churn_rate, 1 - avg(is_churn::int) as renewal_or_conversion_rate
        from fct_renewal_panel group by all order by all""").df()

    seg = con.sql("""
        select target_month, payment_method_id, count(*) as n, avg(is_churn::int) as churn_rate
        from fct_renewal_panel where renewal_mode = 'auto_renew' group by all""").df()
    incidents = detect_incidents(seg)
    out["billing_incidents"] = incidents

    # what happened to the users caught in each incident: return rate, delay, revenue lost while away
    rows = []
    for r in incidents.itertuples():
        w = con.execute("""
            select count(*) n, avg((return_date is not null)::int) returned,
                   median(days_to_return) median_days_to_return,
                   avg((return_payment_method = payment_method_id)::int) filter (where return_date is not null) same_method,
                   sum(revenue_at_risk * coalesce(days_to_return, days_observed) / 30.0) lost_revenue_while_away
            from fct_winback where target_month = ? and payment_method_id = ?""",
            [r.target_month, r.payment_method_id]).df().iloc[0]
        rows.append({"target_month": r.target_month, "payment_method_id": r.payment_method_id,
                     "auto_renew_users": r.n, "churn_rate": r.churn_rate, **w.to_dict()})
    out["incident_winback"] = pd.DataFrame(rows)

    # baseline churn excluding incident cells, so the trend is not dominated by outages
    excl = con.sql("""
        select p.target_month, avg(p.is_churn::int) as churn_rate_ex_incidents
        from (select * from fct_renewal_panel where current_plan_days >= 30 and not last_free) p   -- paid, like the mart
        anti join (select * from incidents where severity = 'incident') i on i.target_month = p.target_month and i.payment_method_id = p.payment_method_id
                              and p.renewal_mode = 'auto_renew'
        group by 1 order by 1""").df()
    out["monthly_retention"] = monthly.merge(excl, on="target_month")

    for name, df in out.items():
        df.to_csv(TABLES / f"{name}.csv", index=False)
    _plot(out["monthly_retention"], incidents)
    return out


def _plot(m: pd.DataFrame, incidents: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = pd.to_datetime(m.target_month)
    bottom = np.zeros(len(m))
    for col, label, color in [("passive_lapse_share", "Passive lapse (auto-renew failed)", "#4C78A8"),
                              ("manual_nonrenewal_share", "Manual non-renewal", "#F58518"),
                              ("active_cancel_share", "Active cancel", "#E45756")]:
        h = m[col] * m.churn_rate * 100
        ax.bar(x, h, width=25, bottom=bottom, label=label, color=color)
        bottom += h
    ax.plot(x, m.churn_rate_ex_incidents * 100, "k--", lw=1.2, label="Churn excl. billing incidents")
    for t in pd.to_datetime(incidents.query("severity == 'incident'").target_month.unique()):
        ax.annotate("billing incident", (t, bottom[x == t].max()), xytext=(0, 6), textcoords="offset points",
                    ha="center", fontsize=8)
    ax.set_ylabel("Churn rate (%)"); ax.set_title("Monthly churn by type, KKBox renewals 2015-03 to 2017-02")
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIGURES / "monthly_churn_by_type.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    with duckdb.connect(str(DB), read_only=True) as con:
        res = run(con)
    for k in ("churn_by_mode", "churn_by_type", "billing_incidents", "incident_winback"):
        print(k); print(res[k].to_string(index=False)); print()
