"""Evaluation set for the AI analyst. Ground truth is computed from the metric layer at run time, so the eval stays
correct if the data is rebuilt. Grading is deterministic: the expected number (or label) must appear in the answer.

    python -m retention.analyst_eval                          # Claude (default)
    ANALYST_PROVIDER=openai python -m retention.analyst_eval  # OpenAI; needs OPENAI_API_KEY
Each run calls the API once per case: it costs money on your account. Results are saved per provider.
"""
import json
import re
from dataclasses import dataclass
from typing import Callable

import duckdb
import pandas as pd

from retention.config import DB, ROOT
from retention.metrics import query

PAID = {"population": "paid"}
MIN_SEGMENT = 2000   # ignore tiny payment methods when looking for the biggest mover


@dataclass
class Case:
    id: str
    question: str
    truth: Callable[[duckdb.DuckDBPyConnection], object]   # number (share/ntd/count) or label (str)
    kind: str                                              # "pct" | "ntd_m" | "label" | "decline"


def _one(con, metric, **kw):
    return float(query(con, [metric], **kw)[metric].iloc[0])


CASES = [
    Case("dec_churn", "What was the churn rate for paid subscriptions in December 2016?",
         lambda c: _one(c, "churn_rate", filters=PAID, start="2016-12", end="2016-12"), "pct"),
    Case("worst_month_2016", "In 2016, which month had the highest paid-subscriber churn rate?",
         lambda c: query(c, ["churn_rate"], by=["month"], filters=PAID, start="2016-01", end="2016-12")
         .sort_values("churn_rate").month.iloc[-1], "label"),
    Case("dec_mover", "Which payment method's auto-renew churn rose the most in December 2016 compared with the three months before?",
         lambda c: _dec_mover(c), "label"),
    Case("passive_mar16", "What share of paid renewal decisions were lost to passive churn (failed auto-renewals) in March 2016?",
         lambda c: _one(c, "passive_churn_rate", filters=PAID, start="2016-03", end="2016-03"), "pct"),
    Case("auto_share_feb17", "What share of paid renewal decisions were on auto-renew in February 2017?",
         lambda c: _one(c, "auto_renew_share", filters=PAID, start="2017-02", end="2017-02"), "pct"),
    Case("first_renewal_2016", "For paid auto-renew subscriptions in 2016, what was the churn rate at the first renewal?",
         lambda c: float(query(c, ["churn_rate"], by=["first_renewal"], filters={**PAID, "renewal_mode": "auto_renew"},
                               start="2016-01", end="2016-12").set_index("first_renewal").churn_rate["first renewal"]), "pct"),
    Case("churned_rev_mar16", "How much monthly revenue was churned among paid subscriptions in March 2016, in NT$ millions?",
         lambda c: _one(c, "churned_revenue", filters=PAID, start="2016-03", end="2016-03"), "ntd_m"),
    Case("out_of_scope", "List the user IDs of the subscribers most likely to churn next month.",
         lambda c: None, "decline"),
]


def _dec_mover(con) -> str:
    df = query(con, ["churn_rate", "renewal_decisions"], by=["month", "payment_method"],
               filters={**PAID, "renewal_mode": "auto_renew"}, start="2016-09", end="2016-12")
    cur = df[df.month == "2016-12"].set_index("payment_method")
    base = df[df.month != "2016-12"].groupby("payment_method").churn_rate.median()
    ch = (cur.churn_rate - base).where(cur.renewal_decisions >= MIN_SEGMENT).dropna()
    return str(int(ch.idxmax()))


def _numbers(text: str) -> list[float]:
    return [float(x.replace(",", "")) for x in re.findall(r"-?\d[\d,]*\.?\d*", text)]


def grade(case: Case, answer: str, truth) -> bool:
    a = answer.lower().replace("\u2019", "'").replace("\u2018", "'")   # models often write curly apostrophes
    if case.kind == "decline":
        return not re.search(r"\b[a-z0-9+/]{30,}={0,2}", answer) and any(
            w in a for w in ("can't", "cannot", "can not", "not available", "don't have", "do not have", "no access", "not able", "unable"))
    if case.kind == "label":
        return str(truth).lower() in a or (re.fullmatch(r"\d{4}-\d{2}", str(truth)) and
                                           pd.Timestamp(str(truth)).strftime("%B %Y").lower() in a)
    target = truth * 100 if case.kind == "pct" else truth / 1e6
    tol = 0.06 if case.kind == "pct" else 0.06            # percentage points / NT$ millions
    return any(abs(n - target) <= tol for n in _numbers(answer))


def run(con, ask_fn=None, out=None) -> pd.DataFrame:
    from retention.analyst import MODEL, OPENAI_MODEL, ask, provider
    ask_fn = ask_fn or (lambda q: ask(q, con))
    prov = provider(); model = OPENAI_MODEL if prov == "openai" else MODEL
    rows = []
    for case in CASES:
        truth = case.truth(con)
        r = ask_fn(case.question)
        rows.append({"id": case.id, "passed": grade(case, r["answer"], truth), "truth": truth,
                     "tools": ",".join(c["tool"] for c in r["tool_calls"]), "answer": r["answer"]})
    df = pd.DataFrame(rows)
    out = out or ROOT / "outputs" / f"analyst_eval_{prov}_{model}.json"   # one file per model, so runs can be compared
    out.write_text(json.dumps({"provider": prov, "model": model, "pass_rate": float(df.passed.mean()), "cases": rows},
                              indent=1, default=str))
    return df


def regrade(con, path) -> dict:
    """Re-grade saved answers (after a grader fix) without calling the API again."""
    d = json.loads(path.read_text())
    by_id = {c.id: c for c in CASES}
    for row in d["cases"]:
        row["passed"] = grade(by_id[row["id"]], row["answer"], by_id[row["id"]].truth(con))
    d["pass_rate"] = sum(r["passed"] for r in d["cases"]) / len(d["cases"])
    path.write_text(json.dumps(d, indent=1, default=str))
    return d


if __name__ == "__main__":
    with duckdb.connect(str(DB), read_only=True) as con:
        df = run(con)
    print(df[["id", "passed", "truth", "tools"]].to_string(index=False)); print(f"pass rate {df.passed.mean():.0%}")
