"""Metric layer: one definition of every retention metric, queried by name.

The dashboard, the monthly report and the AI analyst all go through `query()`, so "churn rate" means the same thing
everywhere. Only registered metrics, dimensions and filters are accepted; identifiers come from this file, never from
the caller, and filter values are bound as parameters. That makes it safe to expose as a tool to an LLM.
"""
from dataclasses import dataclass

import duckdb
import pandas as pd

TABLE = "fct_renewal_panel"


@dataclass(frozen=True)
class Metric:
    name: str
    sql: str
    description: str
    unit: str          # "share" | "count" | "ntd"


METRICS = {m.name: m for m in [
    Metric("renewal_decisions", "count(*)", "Subscriptions whose plan expired in the month (renewal decisions).", "count"),
    Metric("churned_subscribers", "count(*) filter (where is_churn)", "Renewal decisions with no renewal within 30 days of expiry.", "count"),
    Metric("churn_rate", "avg(is_churn::int)", "Share of renewal decisions that churned (Kaggle WSDM definition).", "share"),
    Metric("revenue_at_risk", "sum(revenue_at_risk)", "Monthly-equivalent list price of all expiring subscriptions, NT$.", "ntd"),
    Metric("churned_revenue", "sum(revenue_at_risk) filter (where is_churn)", "Monthly-equivalent revenue of churned subscriptions, NT$.", "ntd"),
    Metric("revenue_churn_rate", "sum(revenue_at_risk) filter (where is_churn) / nullif(sum(revenue_at_risk), 0)",
           "Churned revenue as a share of revenue at risk.", "share"),
    Metric("passive_churn_rate", "avg(coalesce(churn_type = 'passive_lapse', false)::int)",
           "Share of decisions lost to a failed auto-renewal (auto-renew on, no renewal).", "share"),
    Metric("active_cancel_rate", "avg(coalesce(churn_type = 'active_cancel', false)::int)", "Share of decisions where the user cancelled.", "share"),
    Metric("manual_nonrenewal_rate", "avg(coalesce(churn_type = 'manual_nonrenewal', false)::int)", "Share of decisions where a manual payer did not pay again.", "share"),
    Metric("auto_renew_share", "avg((renewal_mode = 'auto_renew')::int)", "Share of decisions on auto-renew.", "share"),
    Metric("discounted_share", "avg(last_discounted::int)", "Share of decisions whose last payment was discounted.", "share"),
]}

DIMENSIONS = {
    "month": "strftime(target_month, '%Y-%m')",
    "renewal_mode": "renewal_mode",
    "payment_method": "payment_method_id",
    "churn_type": "coalesce(churn_type, 'renewed')",
    "first_renewal": "case when prior_renewal_cycles = 0 then 'first renewal' else 'later renewal' end",
    "population": "case when current_plan_days >= 30 and not last_free then 'paid' else 'trial/free' end",
    "plan_days": "current_plan_days",
    "city": "city",
    "registered_via": "registered_via",
}
FIRST_MONTH, LAST_MONTH = "2015-03", "2017-02"


class MetricError(ValueError):
    pass


def describe() -> dict:
    """Machine-readable catalogue (used as the AI analyst's tool documentation)."""
    return {"metrics": {m.name: {"description": m.description, "unit": m.unit} for m in METRICS.values()},
            "dimensions": list(DIMENSIONS), "months_available": [FIRST_MONTH, LAST_MONTH],
            "filters": "equality on any dimension, e.g. {'renewal_mode': 'auto_renew', 'population': 'paid'}"}


def query(con: duckdb.DuckDBPyConnection, metrics: list[str], by: list[str] | None = None,
          filters: dict | None = None, start: str = FIRST_MONTH, end: str = LAST_MONTH, limit: int = 500) -> pd.DataFrame:
    by, filters = list(by or []), dict(filters or {})
    unknown = [m for m in metrics if m not in METRICS] + [d for d in by + list(filters) if d not in DIMENSIONS]
    if not metrics or unknown:
        raise MetricError(f"unknown or missing names: {unknown or 'no metrics'}; see describe()")
    for s in (start, end):
        if not (len(s) == 7 and s[4] == "-" and s[:4].isdigit() and s[5:].isdigit()):
            raise MetricError(f"months must look like YYYY-MM, got {s!r}")
    select = [f"{DIMENSIONS[d]} as {d}" for d in by] + [f"{METRICS[m].sql} as {m}" for m in metrics]
    where = ["strftime(target_month, '%Y-%m') between ? and ?"] + [f"cast({DIMENSIONS[d]} as varchar) = ?" for d in filters]
    sql = (f"select {', '.join(select)} from {TABLE} where {' and '.join(where)}"
           + (f" group by {', '.join(str(i + 1) for i in range(len(by)))} order by {', '.join(str(i + 1) for i in range(len(by)))}" if by else "")
           + f" limit {int(min(limit, 5000))}")
    return con.execute(sql, [start, end] + [str(v) for v in filters.values()]).df()
