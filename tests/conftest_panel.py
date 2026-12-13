"""A tiny in-memory fct_renewal_panel for tests of the metric layer, report and AI analyst tools."""
import duckdb
import numpy as np
import pandas as pd


def tiny_panel() -> duckdb.DuckDBPyConnection:
    rng = np.random.default_rng(0)
    rows = []
    for m in pd.date_range("2016-01-01", "2017-02-01", freq="MS"):
        for i in range(400):
            auto = i % 4 != 0
            spike = m == pd.Timestamp("2016-12-01") and i % 10 == 1 and auto   # method 41 spike in Dec 2016
            churn = bool(rng.uniform() < (0.03 if auto else 0.2)) or spike
            rows.append({"target_month": m, "msno": f"u{i}", "is_churn": churn,
                         "churn_type": None if not churn else ("passive_lapse" if auto else "manual_nonrenewal"),
                         "renewal_mode": "auto_renew" if auto else "manual", "payment_method_id": 41 if i % 10 == 1 else 38,
                         "prior_renewal_cycles": i % 5, "current_plan_days": 30, "last_free": False, "last_discounted": i % 7 == 0,
                         "revenue_at_risk": 149.0, "city": 1, "registered_via": 7})
    con = duckdb.connect()
    con.register("df", pd.DataFrame(rows))
    con.execute("create table fct_renewal_panel as select * from df")
    return con
