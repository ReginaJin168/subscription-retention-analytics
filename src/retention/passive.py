"""Stage 5: passive churn. When an auto-renew payment does not go through at expiry, how many users recover,
on which day, and how much revenue would better recovery (retries, card updates, reminders) be worth?"""
import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter

from retention.config import DB, FIGURES, TABLES


def recovery_curve(gaps: pd.Series, horizon: int = 30) -> pd.DataFrame:
    """Among renewals NOT completed by the expiry date (gap > 0 or never), cumulative share completed by day d.
    Every outcome is resolved within the 30-day label window, so the empirical curve is exact (no censoring);
    'never within 30 days' is the competing outcome (= churn)."""
    gaps = gaps.astype("float64")  # DuckDB returns nullable Int64; pd.NA would silently drop never-renewed users
    late = gaps[(gaps > 0) | gaps.isna()]
    days = np.arange(1, horizon)
    return pd.DataFrame({"day_after_expiry": days,
                         "recovered_share": [((late > 0) & (late <= d)).mean() for d in days],
                         "n_lapsed": len(late)})


def winback_km(durations: np.ndarray, events: np.ndarray, label: str, at=(30, 60, 90, 180, 365)) -> dict:
    """Kaplan-Meier: probability a churned user has come back by day t, censored at the end of the data."""
    km = KaplanMeierFitter().fit(durations, events, label=label)
    return {"churn_type": label, "n": len(durations), **{f"returned_by_{t}d": float(1 - km.predict(t)) for t in at},
            "median_days_to_return": float(km.median_survival_time_)}, km


def revenue_scenarios(passive_rev_per_month: float, extra_recovery=(0.1, 0.2, 0.3), months_kept: float = 12.0) -> pd.DataFrame:
    """Scenario sizing (assumptions, not estimates): recovering X% more of passive lapses keeps their monthly
    revenue for `months_kept` months on average."""
    return pd.DataFrame([{"extra_share_of_passive_lapses_recovered": x,
                          "monthly_revenue_recovered": x * passive_rev_per_month,
                          "revenue_over_horizon": x * passive_rev_per_month * months_kept,
                          "assumed_months_kept": months_kept} for x in extra_recovery])


def run(con) -> dict[str, pd.DataFrame]:
    out = {}
    inc = pd.read_csv(TABLES / "billing_incidents.csv").query("severity == 'incident'")
    con.register("incidents", inc[["target_month", "payment_method_id"]].astype({"target_month": "datetime64[ns]"}))
    # paid subscriptions only: a trial that ends without its first payment is a conversion miss, not lost revenue
    base = """from (select * from fct_renewal_panel where current_plan_days >= 30 and not last_free) p anti join incidents i
              on i.target_month = p.target_month and i.payment_method_id = p.payment_method_id"""
    g = con.sql(f"select p.renewal_mode, p.payment_method_id, p.gap_days, p.revenue_at_risk, p.is_churn {base}").df()

    # timing of renewals relative to expiry
    g["timing"] = pd.cut(g.gap_days.fillna(999), [-1e9, 0, 3, 7, 14, 29, 1e9],
                         labels=["on/before expiry", "1-3 days late", "4-7", "8-14", "15-29", "not within 30 days"])
    out["renewal_timing"] = (g.groupby(["renewal_mode", "timing"], observed=False).size()
                             .groupby(level=0).transform(lambda s: s / s.sum()).rename("share").reset_index())

    curves = []
    for mode in ("auto_renew", "manual"):
        c = recovery_curve(g.loc[g.renewal_mode == mode, "gap_days"]); c["renewal_mode"] = mode; curves.append(c)
    top_methods = g[g.renewal_mode == "auto_renew"].payment_method_id.value_counts().head(5).index
    for pm in top_methods:
        c = recovery_curve(g.loc[(g.renewal_mode == "auto_renew") & (g.payment_method_id == pm), "gap_days"])
        c["renewal_mode"] = f"auto_renew / method {pm}"; curves.append(c)
    out["recovery_curves"] = pd.concat(curves)

    # beyond the 30-day window: win-back survival by churn type (censored at data end)
    # billing-incident cohorts return en masse when the payment method is fixed; they are analysed in decomposition
    w = con.sql("""select w.churn_type, coalesce(w.days_to_return, w.days_observed) d, (w.return_date is not null)::int e
                   from fct_winback w
                   semi join (select msno, target_month from fct_renewal_panel where current_plan_days >= 30 and not last_free) pp
                     on pp.msno = w.msno and pp.target_month = w.target_month
                   anti join incidents i
                   on i.target_month = w.target_month and i.payment_method_id = w.payment_method_id""").df()
    rows, kms = [], []
    for ct, sub in w.groupby("churn_type"):
        r, km = winback_km(sub.d.clip(lower=1).values, sub.e.values, ct); rows.append(r); kms.append(km)
    out["winback_survival"] = pd.DataFrame(rows)

    passive_rev = con.sql(f"""select sum(p.revenue_at_risk) / count(distinct p.target_month)
                              {base} where p.churn_type = 'passive_lapse'""").fetchall()[0][0]
    out["passive_revenue_scenarios"] = revenue_scenarios(passive_rev)

    for k, v in out.items():
        v.to_csv(TABLES / f"{k}.csv", index=False)
    _plot(out["recovery_curves"], kms)
    return out


def _plot(curves: pd.DataFrame, kms) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for mode, c in curves.groupby("renewal_mode"):
        if mode in ("auto_renew", "manual"):
            axes[0].plot(c.day_after_expiry, c.recovered_share * 100, lw=2, label=mode.replace("_", "-"))
    axes[0].axvspan(1, 3, color="#ddd", alpha=.5); axes[0].set_xlabel("Days after expiry")
    axes[0].set_ylabel("Lapsed renewals recovered (%)"); axes[0].set_title("Recovery within the 30-day window", fontsize=10)
    for km in kms:
        km.plot_cumulative_density(ax=axes[1], ci_show=False)
    axes[1].set_xlim(0, 365); axes[1].set_xlabel("Days after churn"); axes[1].set_ylabel("Share returned")
    axes[1].set_title("Win-back after churn (Kaplan-Meier)", fontsize=10)
    for ax in axes:
        ax.legend(frameon=False, fontsize=8); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIGURES / "passive_recovery.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    with duckdb.connect(str(DB), read_only=True) as con:
        r = run(con)
    for k, v in r.items():
        print(k); print(v.round(4).head(14).to_string(index=False)); print()
