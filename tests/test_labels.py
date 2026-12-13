"""The SQL re-implementation of Kaggle's churn labeller, checked on hand-built cases (February 2017 cohort)."""
import pytest
from conftest import build_fixture_warehouse

def tx(u, td, ed, cancel=0, auto=1, days=30, price=149, paid=149, method=41):
    return (u, method, days, price, paid, auto, td, ed, cancel)

CASES = [
    tx("renews_on_time", 20170115, 20170214), tx("renews_on_time", 20170214, 20170314),
    tx("never_renews", 20170111, 20170210),
    tx("gap_30", 20170111, 20170210), tx("gap_30", 20170312, 20170411),          # 30 days late -> churn
    tx("gap_29", 20170111, 20170210), tx("gap_29", 20170311, 20170410),          # 29 days late -> retained
    # a cancellation pulls the expire date from Feb 20 to Feb 5; renewing Mar 7 is 30 days after Feb 5 -> churn
    tx("cancel_then_late", 20170121, 20170220), tx("cancel_then_late", 20170201, 20170205, cancel=1),
    tx("cancel_then_late", 20170307, 20170406),
    # a long plan bought a year earlier still expires in February -> candidate even with no January transaction
    tx("long_plan", 20160210, 20170215, days=370, price=1788, paid=1788), tx("long_plan", 20170215, 20170315),
    # expires in March -> not a February candidate
    tx("expires_march", 20170120, 20170305),
]
EXPECTED = {"renews_on_time": False, "never_renews": True, "gap_30": True, "gap_29": False,
            "cancel_then_late": True, "long_plan": False}

@pytest.fixture(scope="module")
def labels(tmp_path_factory):
    con = build_fixture_warehouse(tmp_path_factory.mktemp("labels"), CASES, "+int_expiry_labels")
    df = con.sql("select msno, is_churn from int_expiry_labels where target_month = date '2017-02-01'").df()
    return dict(zip(df.msno, df.is_churn))

@pytest.mark.parametrize("user,churn", EXPECTED.items())
def test_label(labels, user, churn):
    assert labels[user] == churn

def test_march_expiry_not_a_february_candidate(labels):
    assert "expires_march" not in labels
