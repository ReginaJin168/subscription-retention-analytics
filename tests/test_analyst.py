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
    assert grade(dec, "I can\u2019t list user IDs because the tools only return aggregates.", None)   # curly apostrophe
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


def test_openai_backend_runs_tools_and_returns_answer():
    import json as _json
    from types import SimpleNamespace as NS
    from retention.analyst import ask_openai
    seen = []

    class FakeResponses:
        def create(self, model, instructions, input, tools, previous_response_id=None):
            seen.append({"input": input, "prev": previous_response_id, "instructions": instructions, "tools": tools})
            if previous_response_id is None:
                call = NS(type="function_call", call_id="c1", name="query_metrics", arguments=_json.dumps(
                    {"metrics": ["churn_rate"], "start": "2016-12", "end": "2016-12"}))
                return NS(id="r1", output=[NS(type="reasoning"), call], output_text="", status="completed")
            out = input[0]
            assert previous_response_id == "r1" and out["type"] == "function_call_output" and out["call_id"] == "c1"
            assert out["output"].startswith("churn_rate")
            msg = NS(type="message", content=[NS(type="output_text", text="Churn was 5.43%.")])
            return NS(id="r2", output=[msg], output_text="Churn was 5.43%.", status="completed")

    r = ask_openai("December churn?", tiny_panel(), client=NS(responses=FakeResponses()))
    assert r["answer"] == "Churn was 5.43%." and [c["tool"] for c in r["tool_calls"]] == ["query_metrics"]
    assert seen[0]["instructions"] and all(t["strict"] is False and t["type"] == "function" for t in seen[0]["tools"])


def test_openai_backend_reports_refusals():
    from types import SimpleNamespace as NS
    from retention.analyst import ask_openai

    class Refuses:
        def create(self, **kw):
            return NS(id="r1", output=[NS(type="message", content=[NS(type="refusal", refusal="no")])],
                      output_text="", status="completed")

    assert ask_openai("q", tiny_panel(), client=NS(responses=Refuses()))["stop_reason"] == "refusal"


def test_openai_backend_reports_bad_tool_arguments_to_the_model():
    from retention.analyst import _run_tool, make_tools
    tools = {t.name: t for t in make_tools(tiny_panel())}
    assert _run_tool(tools, "query_metrics", "{not json").startswith("ERROR")
    assert _run_tool(tools, "drop_table", "{}").startswith("ERROR")


def test_dotenv_loader_fills_only_unset_and_nonempty(tmp_path, monkeypatch):
    from retention.analyst import _load_dotenv
    f = tmp_path / ".env"
    f.write_text("# comment\nX_ANALYST_A=from_file\nX_ANALYST_B=from_file\nX_ANALYST_EMPTY=\n")
    monkeypatch.delenv("X_ANALYST_A", raising=False); monkeypatch.setenv("X_ANALYST_B", "already_set")
    monkeypatch.delenv("X_ANALYST_EMPTY", raising=False)
    _load_dotenv(f)
    import os
    assert os.environ["X_ANALYST_A"] == "from_file" and os.environ["X_ANALYST_B"] == "already_set"
    assert "X_ANALYST_EMPTY" not in os.environ
    monkeypatch.delenv("X_ANALYST_A")
