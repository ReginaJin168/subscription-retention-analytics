"""Automated monthly retention report (self-contained HTML), built only from the metric layer and the monitor's alerts.

    python -m retention.report 2016-12      # -> outputs/reports/2016-12.html
Dagster materialises it for every monthly partition right after the monitor.
"""
import base64
import html
import io
import json
import sys

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from retention.config import ALERTS, DB, ROOT
from retention.metrics import query

REPORTS = ROOT / "outputs" / "reports"
PAID = {"population": "paid"}


def _prev(month: str, k: int) -> str:
    return (pd.Period(month, "M") - k).strftime("%Y-%m")


def kpis(con, month: str) -> pd.DataFrame:
    """Headline metrics for the month vs last month and the trailing 12-month median (paid subscriptions)."""
    names = ["renewal_decisions", "churn_rate", "revenue_churn_rate", "passive_churn_rate", "active_cancel_rate", "churned_revenue"]
    hist = query(con, names, by=["month"], filters=PAID, start=_prev(month, 12), end=month).set_index("month")
    cur, last, base = hist.loc[month], hist.loc[_prev(month, 1)] if _prev(month, 1) in hist.index else None, hist.drop(index=month).median()
    return pd.DataFrame({"metric": names, "this_month": cur.values,
                         "last_month": last.values if last is not None else None, "median_prior_12m": base.values})


def movers(con, month: str, dim: str = "payment_method", min_n: int = 2000, top: int = 5) -> pd.DataFrame:
    """Segments whose churn moved most against their own prior-3-month median (auto-renew, paid)."""
    df = query(con, ["churn_rate", "renewal_decisions"], by=["month", dim], filters={**PAID, "renewal_mode": "auto_renew"},
               start=_prev(month, 3), end=month)
    cur = df[df.month == month].set_index(dim)
    base = df[df.month != month].groupby(dim).churn_rate.median()
    out = cur.join(base.rename("prior_3m_median"), how="inner")
    out = out[out.renewal_decisions >= min_n].assign(change_pp=lambda d: (d.churn_rate - d.prior_3m_median) * 100)
    return out.reindex(out.change_pp.abs().sort_values(ascending=False).index).head(top).reset_index()


def _trend_png(con, month: str) -> str:
    t = query(con, ["passive_churn_rate", "active_cancel_rate", "manual_nonrenewal_rate"], by=["month"], filters=PAID,
              start=_prev(month, 12), end=month)
    fig, ax = plt.subplots(figsize=(7, 2.6))
    bottom = 0
    for col, color, label in (("passive_churn_rate", "#4C78A8", "passive lapse"), ("manual_nonrenewal_rate", "#F58518", "manual non-renewal"),
                              ("active_cancel_rate", "#E45756", "active cancel")):
        ax.bar(t.month, t[col] * 100, bottom=bottom, color=color, label=label)
        bottom = bottom + t[col] * 100
    ax.set_ylabel("Churn (%)"); ax.tick_params(axis="x", labelrotation=45, labelsize=7); ax.legend(frameon=False, fontsize=7)
    ax.spines[["top", "right"]].set_visible(False); fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=130); plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _fmt(metric: str, v) -> str:
    if v is None or pd.isna(v):
        return "–"
    if metric.endswith("rate"):
        return f"{v * 100:.2f}%"
    if metric == "churned_revenue":
        return f"NT${v / 1e6:.2f}M"
    return f"{v:,.0f}"


def render(con, month: str, alerts: list[dict]) -> str:
    k, mv = kpis(con, month), movers(con, month)
    churn = k.set_index("metric").loc["churn_rate"]
    delta = (churn.this_month - churn.median_prior_12m) * 100
    headline = (f"Paid-subscriber churn was {churn.this_month * 100:.2f}% in {month}, "
                f"{abs(delta):.2f} points {'above' if delta > 0 else 'below'} its 12-month median.")
    if alerts:
        headline += f" The monitor raised {len(alerts)} alert(s); see below."
    rows = "".join(f"<tr><td>{m.replace('_', ' ')}</td><td>{_fmt(m, a)}</td><td>{_fmt(m, b)}</td><td>{_fmt(m, c)}</td></tr>"
                   for m, a, b, c in k.itertuples(index=False))
    mrows = "".join(f"<tr><td>method {int(r.payment_method)}</td><td>{r.renewal_decisions:,.0f}</td><td>{r.prior_3m_median * 100:.2f}%</td>"
                    f"<td>{r.churn_rate * 100:.2f}%</td><td class='{'up' if r.change_pp > 0 else 'down'}'>{r.change_pp:+.2f}</td></tr>"
                    for r in mv.itertuples())
    arows = "".join(f"<li><b>{html.escape(a['severity'])}</b> · {html.escape(a['check'])} · {html.escape(a['segment'])}: "
                    f"{html.escape(a['message'])}</li>" for a in alerts) or "<li>No alerts.</li>"
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Retention report {month}</title>
<style>body{{font:15px/1.5 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;max-width:820px;margin:40px auto;color:#222;padding:0 16px}}
h1{{font-size:22px;margin-bottom:4px}} h2{{font-size:16px;margin-top:28px}} .sub{{color:#666;margin-top:0}}
.lead{{font-size:17px;background:#f5f7fa;padding:12px 16px;border-radius:6px}}
table{{border-collapse:collapse;width:100%;font-size:14px}} td,th{{padding:6px 8px;border-bottom:1px solid #e5e5e5;text-align:right}}
td:first-child,th:first-child{{text-align:left}} th{{color:#666;font-weight:600}} .up{{color:#c0392b}} .down{{color:#1e7d32}}
img{{max-width:100%}} footer{{color:#888;font-size:12px;margin-top:32px}}</style></head><body>
<h1>Subscription retention: {month}</h1><p class="sub">Paid subscriptions · generated automatically from the metric layer</p>
<p class="lead">{headline}</p>
<h2>Headline metrics</h2><table><tr><th>Metric</th><th>{month}</th><th>Last month</th><th>Median, prior 12 months</th></tr>{rows}</table>
<h2>Churn by type, last 13 months</h2><img alt="Monthly churn by type" src="data:image/png;base64,{_trend_png(con, month)}">
<h2>Biggest movers: auto-renew churn by payment method</h2>
<table><tr><th>Segment</th><th>Decisions</th><th>Prior 3-month median</th><th>{month}</th><th>Change (pp)</th></tr>{mrows}</table>
<h2>Monitor alerts</h2><ul>{arows}</ul>
<footer>Churn = no renewal within 30 days of expiry. Revenue is monthly-equivalent list price. Source: KKBox (Kaggle WSDM 2018).</footer>
</body></html>"""


def write(con, month: str) -> str:
    f = ALERTS / f"{month}.json"
    alerts = json.loads(f.read_text()) if f.exists() else []
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / f"{month}.html"
    out.write_text(render(con, month, alerts))
    return str(out)


if __name__ == "__main__":
    with duckdb.connect(str(DB), read_only=True) as con:
        for m in sys.argv[1:] or ["2016-12"]:
            print(write(con, m))
