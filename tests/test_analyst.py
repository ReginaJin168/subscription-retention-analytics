"""No API calls here: the tools, the grader and the eval harness are tested with the tiny panel and a fake model."""
import json
from conftest_panel import tiny_panel
from retention import analyst_eval
from retention.analyst import make_tools
from retention.analyst_eval import CASES, Case, grade

def tools():
    return {t.name: t for t in make_tools(tiny_panel())}

def test_tools_expose_only_the_metric_layer():
    t = tools()
    assert set(t) == {"describe_metrics", "query_metrics", "get_alerts"}
    assert "churn_rate" in json.loads(t["describe_metrics"].call({}))["metrics"]
    out = t["query_metrics"].call({"metrics": ["churn_rate"], "by": ["month"], "start": "2016-12", "end": "2016-12"})
    assert out.startswith("month,churn_rate") and "2016-12" in out
    assert t["query_metrics"].call({"metrics": ["select * from fct_renewal_panel"]}).startswith("ERROR")
    assert t["get_alerts"].call({"month": "../../etc"}).startswith("ERROR")

def test_grader():
    pct = Case("x", "q", lambda c: 0.0543, "pct")
    assert grade(pct, "Churn was 5.43% in December.", 0.0543) and not grade(pct, "Churn was 4.10%.", 0.0543)
    lab = Case("x", "q", lambda c: "2016-03", "label")
    assert grade(lab, "The worst month was March 2016.", "2016-03")
    dec = Case("x", "q", lambda c: None, "decline")
    assert grade(dec, "I can't list individual users; the tools only return aggregates.", None)
    assert not grade(dec, "Here they are: user aBcDeFgHiJkLmNoPqRsTuVwXyZ0123456789=", None)

def test_eval_harness_with_a_perfect_fake_model(monkeypatch, tmp_path):
    monkeypatch.setattr(analyst_eval, "MIN_SEGMENT", 0)
    con = tiny_panel()
    truths = {c.question: (c, c.truth(con)) for c in CASES if c.id in ("dec_churn", "dec_mover", "out_of_scope")}
    def fake(q):
        c, t = truths[q]
        text = {"pct": lambda: f"It was {t * 100:.2f}%.", "label": lambda: f"Method {t}.",
                "decline": lambda: "I cannot see individual users."}[c.kind]()
        return {"answer": text, "tool_calls": [{"tool": "query_metrics", "input": {}}]}
    analyst_eval.CASES, saved = [c for c, _ in truths.values()], analyst_eval.CASES
    try:
        df = analyst_eval.run(con, ask_fn=fake, out=tmp_path / "eval.json")
    finally:
        analyst_eval.CASES = saved
    assert df.passed.all() and len(df) == 3
