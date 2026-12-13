from conftest_panel import tiny_panel
from retention.report import kpis, movers, render

def test_kpis_compare_with_history():
    k = kpis(tiny_panel(), "2016-12").set_index("metric")
    assert k.loc["renewal_decisions", "this_month"] == 400
    assert k.loc["churn_rate", "this_month"] > k.loc["churn_rate", "median_prior_12m"]

def test_movers_find_the_spiking_method():
    mv = movers(tiny_panel(), "2016-12", min_n=10)
    assert int(mv.iloc[0].payment_method) == 41 and mv.iloc[0].change_pp > 50

def test_render_escapes_alert_text_and_states_the_headline():
    alerts = [{"severity": "warning", "check": "x", "segment": "<script>", "message": "m"}]
    page = render(tiny_panel(), "2016-12", alerts)
    assert "<script>" not in page and "&lt;script&gt;" in page and "above its 12-month median" in page
