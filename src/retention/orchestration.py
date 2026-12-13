"""Dagster definitions: dbt models + Python analyses as one asset graph, plus a monthly partitioned monitor.

    dagster dev -m retention.orchestration          # UI with lineage graph, runs, asset checks
    dagster asset materialize -m retention.orchestration --select monthly_monitor --partition 2016-12-01
"""
import os

import duckdb
import pandas as pd
from dagster import (AssetExecutionContext, AssetKey, Definitions, MaterializeResult, MetadataValue,
                     MonthlyPartitionsDefinition, asset, build_schedule_from_partitioned_job, define_asset_job)
from dagster_dbt import DbtCliResource, DbtProject, dbt_assets

from retention import causal, decomposition, ltv, model, monitoring, passive, policy, pricing, report
from retention.config import DB, ROOT

os.environ.setdefault("RET_DB", str(DB))
os.environ.setdefault("RET_PQ_DIR", str(ROOT / "data" / "parquet"))

dbt_project = DbtProject(project_dir=ROOT / "dbt", profiles_dir=ROOT / "dbt")
dbt_project.prepare_if_dev()


@dbt_assets(manifest=dbt_project.manifest_path)
def warehouse(context: AssetExecutionContext, dbt: DbtCliResource):
    """All dbt models; dbt tests run as Dagster asset checks."""
    yield from dbt.cli(["build"], context=context).stream()


def _con():
    return duckdb.connect(str(DB), read_only=True)


@asset(deps=[AssetKey("fct_monthly_retention"), AssetKey("fct_renewal_panel"), AssetKey("fct_winback")],
       group_name="analysis")
def churn_decomposition() -> MaterializeResult:
    with _con() as con:
        r = decomposition.run(con)
    inc = r["billing_incidents"]
    return MaterializeResult(metadata={"incidents": int((inc.severity == "incident").sum()),
                                       "anomalies": int((inc.severity == "anomaly").sum())})


@asset(deps=[churn_decomposition, AssetKey("fct_march_cohort")], group_name="analysis")
def churn_model() -> MaterializeResult:
    with _con() as con:
        r = model.run(con)
    best = r["model_metrics"].set_index("model").loc["LightGBM + Platt calibration"]
    return MaterializeResult(metadata={"test_roc_auc": float(best.roc_auc), "test_pr_auc": float(best.pr_auc)})


@asset(deps=[churn_decomposition], group_name="analysis")
def discount_effect() -> MaterializeResult:
    with _con() as con:
        r = causal.run(con)
    att = r["causal_estimates"].set_index("estimator").loc["AIPW (ATT, discounted users)"]
    return MaterializeResult(metadata={"att": float(att.effect), "ci": f"[{att.ci_low:.4f}, {att.ci_high:.4f}]"})


@asset(deps=[churn_decomposition], group_name="analysis")
def passive_recovery() -> MaterializeResult:
    with _con() as con:
        passive.run(con)
    return MaterializeResult()


@asset(deps=[churn_decomposition], group_name="analysis")
def price_change_effect() -> MaterializeResult:
    """Phase 2: DiD on method 36's move to auto-renew at NT$180."""
    with _con() as con:
        r = pricing.run(con)
    d = r["pricing_did"].iloc[0]
    return MaterializeResult(metadata={"did": float(d["did"]), "ci": f"[{d.ci_low:.4f}, {d.ci_high:.4f}]"})


@asset(deps=[churn_decomposition], group_name="analysis")
def cohort_ltv() -> MaterializeResult:
    """Phase 2: sBG cohort retention and 5-year LTV."""
    with _con() as con:
        r = ltv.run(con)
    return MaterializeResult(metadata={"ltv_gap_auto_vs_manual": float(r["ltv_gap"].ltv_gap.iloc[0])})


@asset(deps=[discount_effect], group_name="analysis")
def discount_policy() -> MaterializeResult:
    """Phase 2: off-policy evaluation of discount targeting rules."""
    with _con() as con:
        r = policy.run(con)
    return MaterializeResult(metadata={"policies": MetadataValue.md(r["policy_values"].round(3).to_markdown(index=False))})


months = MonthlyPartitionsDefinition(start_date="2016-09-01", end_date="2017-03-01")


@asset(partitions_def=months, deps=[churn_model], group_name="monitoring")
def monthly_monitor(context: AssetExecutionContext) -> MaterializeResult:
    """Run every month after the refresh: segment anomalies, score drift, calibration drift -> outputs/alerts/."""
    month = context.partition_key
    m = pd.Timestamp(month)
    with _con() as con:
        seg = con.sql("""
            select target_month, 'auto-renew / method ' || payment_method_id as segment, count(*) n, avg(is_churn::int) churn_rate
            from fct_renewal_panel where renewal_mode = 'auto_renew' group by all
            union all
            select target_month, 'paid subscriptions', count(*), avg(is_churn::int) from fct_renewal_panel
            where current_plan_days >= 30 and not last_free group by all""").df()
        cur = model.score_month(con, month)
        ref = pd.concat([model.score_month(con, (m - pd.DateOffset(months=k)).strftime("%Y-%m-%d")).p for k in (1, 2, 3)])
    alerts = (monitoring.segment_anomalies(seg, month)
              + monitoring.score_drift(ref.values, cur.p.values, month)
              + monitoring.calibration_drift(cur.p.mean(), cur.is_churn.mean(), month))
    df = monitoring.write_alerts(month, alerts)
    for a in alerts:
        (context.log.error if a.severity == "critical" else context.log.warning)(f"[{a.check}] {a.segment}: {a.message}")
    return MaterializeResult(metadata={
        "alerts": len(alerts), "critical": int((df.severity == "critical").sum()) if len(df) else 0,
        "observed_churn": float(cur.is_churn.mean()), "predicted_churn": float(cur.p.mean()),
        "alerts_table": MetadataValue.md(df.to_markdown(index=False) if len(df) else "no alerts")})


@asset(partitions_def=months, deps=[monthly_monitor], group_name="monitoring")
def monthly_report(context: AssetExecutionContext) -> MaterializeResult:
    """Self-contained HTML report for the month, from the metric layer + this month's alerts."""
    with _con() as con:
        path = report.write(con, context.partition_key[:7])
    return MaterializeResult(metadata={"path": MetadataValue.path(path)})


monthly_job = define_asset_job("monthly_refresh", selection=[monthly_monitor, monthly_report], partitions_def=months)

defs = Definitions(
    assets=[warehouse, churn_decomposition, churn_model, discount_effect, passive_recovery, price_change_effect,
            cohort_ltv, discount_policy, monthly_monitor, monthly_report],
    jobs=[monthly_job],
    schedules=[build_schedule_from_partitioned_job(monthly_job, hour_of_day=6, day_of_month=2)],
    resources={"dbt": DbtCliResource(project_dir=dbt_project, profiles_dir=str(ROOT / "dbt"),
                                     dbt_executable=str(ROOT / ".venv" / "bin" / "dbt"))},
)
