"""Phase 2: a retention analyst you can ask questions in plain English, built on the Claude API.

Claude (claude-opus-5-5) runs in the SDK's tool runner with three read-only tools: the metric catalogue, the metric
query (retention.metrics.query) and the monitor's alerts. It never sees SQL, raw tables or user-level data, so every
number it reports comes from the same definitions as the dashboard and the monthly report.

    ant auth login                     # or export ANTHROPIC_API_KEY=... (Claude Console account)
    python -m retention.analyst "Why did churn rise in December 2016?"

The same tools and system prompt also run on OpenAI's Responses API, for comparison:

    export OPENAI_API_KEY=...          # in your own terminal; OPENAI_MODEL overrides the default model
    ANALYST_PROVIDER=openai python -m retention.analyst "..."
"""
import json
import os
import sys

import anthropic
import duckdb
from anthropic import beta_tool

from retention.config import ALERTS, DB
from retention.metrics import MetricError, describe, query



def _load_dotenv(path=None) -> None:
    """Read KEY=VALUE lines from the repo's .env (gitignored) without overriding variables already set."""
    from retention.config import ROOT
    f = path or ROOT / ".env"
    if not f.exists():
        return
    for line in f.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            if v.strip() and k.strip() not in os.environ:
                os.environ[k.strip()] = v.strip().strip('"').strip("'")


_load_dotenv()
MODEL = "claude-opus-5-5"
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-6.1-sol")
MAX_ITERATIONS = 12
SYSTEM = """You are a retention analyst for a subscription business (KKBox music streaming, Mar 2015 - Feb 2017),
analysed as if it were a merchant on a recurring-billing platform.

Rules:
- Every number you state must come from a tool result in this conversation. Never estimate or recall numbers.
- Start with describe_metrics if you are unsure which metric or dimension fits.
- State the metric, the population (paid subscriptions unless the user asks otherwise: filter population=paid) and the
  month(s) for each number. Rates as percentages with two decimals.
- If a question needs data the tools do not have (individual users, future months, data outside the range, causes the
  data cannot show), say so plainly instead of guessing.
- Lead with the answer in one or two sentences, then the supporting numbers. Keep it under 200 words."""


def make_tools(con: duckdb.DuckDBPyConnection) -> list:
    @beta_tool
    def describe_metrics() -> str:
        """List the available metrics (with definitions and units), dimensions, filters and the months covered."""
        return json.dumps(describe(), indent=1)

    @beta_tool
    def query_metrics(metrics: list[str], by: list[str] | None = None, filters: dict[str, str] | None = None,
                      start: str = "2015-03", end: str = "2017-02") -> str:
        """Compute registered retention metrics, optionally grouped by dimensions and filtered by equality.

        Args:
            metrics: metric names from describe_metrics, e.g. ["churn_rate", "renewal_decisions"].
            by: dimensions to group by, e.g. ["month"] or ["month", "payment_method"].
            filters: equality filters on dimensions, e.g. {"population": "paid", "renewal_mode": "auto_renew"}.
            start: first month, YYYY-MM.
            end: last month, YYYY-MM.
        """
        try:
            df = query(con, metrics, by=by, filters=filters, start=start, end=end, limit=200)
        except MetricError as e:
            return f"ERROR: {e}"
        return df.to_csv(index=False, float_format="%.6g") if len(df) else "no rows"

    @beta_tool
    def get_alerts(month: str) -> str:
        """Alerts raised by the automated monthly monitor for a month (YYYY-MM), e.g. churn anomalies or model drift.

        Args:
            month: YYYY-MM.
        """
        if not (len(month) == 7 and month[4] == "-" and month.replace("-", "").isdigit()):
            return "ERROR: month must look like YYYY-MM"
        f = ALERTS / f"{month}.json"
        return f.read_text() if f.exists() else f"no monitor run stored for {month} (monitor replay covers 2016-09 to 2017-02)"

    return [describe_metrics, query_metrics, get_alerts]


def provider() -> str:
    return os.environ.get("ANALYST_PROVIDER", "anthropic").lower()


def ask(question: str, con: duckdb.DuckDBPyConnection, client=None) -> dict:
    """Answer one question with the configured provider (ANALYST_PROVIDER = anthropic | openai)."""
    return ask_openai(question, con, client) if provider() == "openai" else ask_claude(question, con, client)


def ask_claude(question: str, con: duckdb.DuckDBPyConnection, client: anthropic.Anthropic | None = None) -> dict:
    """Answer one question. Returns the answer text, the tool calls made, and the stop reason."""
    client = client or anthropic.Anthropic()
    runner = client.beta.messages.tool_runner(
        model=MODEL,
        max_tokens=16000,
        system=SYSTEM,
        thinking={"type": "adaptive"},
        output_config={"effort": "medium"},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",            # on a safety decline, the API reruns the request on a fallback model
        max_iterations=MAX_ITERATIONS,
        tools=make_tools(con),
        messages=[{"role": "user", "content": question}],
    )
    calls, final = [], None
    for message in runner:
        final = message
        calls += [{"tool": b.name, "input": b.input} for b in message.content if b.type == "tool_use"]
    if final is None:
        return {"answer": "", "tool_calls": calls, "stop_reason": None}
    if final.stop_reason == "refusal":
        return {"answer": "The model declined to answer this request.", "tool_calls": calls, "stop_reason": "refusal"}
    text = "".join(b.text for b in final.content if b.type == "text").strip()
    return {"answer": text, "tool_calls": calls, "stop_reason": final.stop_reason}


def _run_tool(tools: dict, name: str, raw_args: str) -> str:
    if name not in tools:
        return f"ERROR: unknown tool {name}"
    try:
        args = json.loads(raw_args or "{}")
        return tools[name].call(args)
    except Exception as e:  # bad JSON or arguments: tell the model, let it retry
        return f"ERROR: {type(e).__name__}: {e}"


def ask_openai(question: str, con: duckdb.DuckDBPyConnection, client=None) -> dict:
    """Same tools, prompt and output shape as ask_claude, on OpenAI's Responses API (reasoning models only accept
    function tools there). Turns are chained with previous_response_id, so OpenAI stores each response (aggregate
    metrics only; no user-level data ever reaches the model)."""
    if client is None:
        from openai import OpenAI
        client = OpenAI()
    tools = {t.name: t for t in make_tools(con)}
    specs = [{"type": "function", "name": t.name, "description": t.description, "parameters": t.input_schema,
              "strict": False} for t in tools.values()]           # optional arguments with defaults -> not strict
    resp = client.responses.create(model=OPENAI_MODEL, instructions=SYSTEM, input=question, tools=specs)
    calls = []
    for _ in range(MAX_ITERATIONS):
        items = resp.output or []
        if any(c.type == "refusal" for o in items if o.type == "message" for c in o.content):
            return {"answer": "The model declined to answer this request.", "tool_calls": calls, "stop_reason": "refusal"}
        fcalls = [o for o in items if o.type == "function_call"]
        if not fcalls:
            return {"answer": (resp.output_text or "").strip(), "tool_calls": calls, "stop_reason": resp.status}
        outputs = []
        for c in fcalls:
            calls.append({"tool": c.name, "input": c.arguments})
            outputs.append({"type": "function_call_output", "call_id": c.call_id,
                            "output": _run_tool(tools, c.name, c.arguments)})
        resp = client.responses.create(model=OPENAI_MODEL, instructions=SYSTEM, previous_response_id=resp.id,
                                       input=outputs, tools=specs)
    return {"answer": "", "tool_calls": calls, "stop_reason": "max_iterations"}


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Why did paid-subscriber churn rise in December 2016?"
    with duckdb.connect(str(DB), read_only=True) as con:
        r = ask(q, con)
    print(r["answer"]); print("\n[tools used]", ", ".join(c["tool"] for c in r["tool_calls"]))
