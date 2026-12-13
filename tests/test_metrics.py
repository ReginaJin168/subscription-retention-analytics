import pytest
from conftest_panel import tiny_panel
from retention.metrics import METRICS, MetricError, describe, query

def test_churn_rate_matches_hand_computation():
    con = tiny_panel()
    got = query(con, ["churn_rate", "renewal_decisions"], by=["month"])
    raw = con.sql("select strftime(target_month,'%Y-%m') m, avg(is_churn::int) r from fct_renewal_panel group by 1 order by 1").df()
    assert (got.churn_rate.round(9) == raw.r.round(9)).all() and (got.renewal_decisions == 400).all()

def test_filters_and_dimensions():
    df = query(tiny_panel(), ["churn_rate"], by=["payment_method"], filters={"renewal_mode": "auto_renew"}, start="2016-12", end="2016-12")
    assert df.set_index("payment_method").churn_rate[41] > 0.9

def test_rejects_unknown_names_and_injection():
    con = tiny_panel()
    with pytest.raises(MetricError):
        query(con, ["churn_rate; drop table fct_renewal_panel"])
    with pytest.raises(MetricError):
        query(con, ["churn_rate"], by=["msno"])
    with pytest.raises(MetricError):
        query(con, ["churn_rate"], start="2016-01' or 1=1 --")
    # values are bound, so a hostile filter value just matches nothing
    assert query(con, ["renewal_decisions"], filters={"renewal_mode": "x' or '1'='1"}).renewal_decisions.iloc[0] == 0

def test_catalogue_lists_every_metric():
    assert set(describe()["metrics"]) == set(METRICS)

def test_churn_types_add_up_to_churn_rate():
    # regression: churn_type is NULL for renewals, and avg() over NULLs silently became a share of churners
    df = query(tiny_panel(), ["churn_rate", "passive_churn_rate", "active_cancel_rate", "manual_nonrenewal_rate"], by=["month"])
    parts = df.passive_churn_rate + df.active_cancel_rate + df.manual_nonrenewal_rate
    assert ((parts - df.churn_rate).abs() < 1e-12).all()
