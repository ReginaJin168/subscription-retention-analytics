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

from retention import causal, decomposition, model, monitoring, passive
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


monthly_job = define_asset_job("monthly_refresh", selection=[monthly_monitor], partitions_def=months)

defs = Definitions(
    assets=[warehouse, churn_decomposition, churn_model, discount_effect, passive_recovery, monthly_monitor],
    jobs=[monthly_job],
    schedules=[build_schedule_from_partitioned_job(monthly_job, hour_of_day=6, day_of_month=2)],
    resources={"dbt": DbtCliResource(project_dir=dbt_project, profiles_dir=str(ROOT / "dbt"),
                                     dbt_executable=str(ROOT / ".venv" / "bin" / "dbt"))},
)
