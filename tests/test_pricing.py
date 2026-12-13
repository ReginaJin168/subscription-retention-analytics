"""DiD must recover a known effect on simulated panels with a common shock, and report ~0 for a placebo."""
import numpy as np
import pandas as pd
from retention.pricing import CONTROL, TREATED, did, event_study

def panel(effect=-0.05, n=3000, seed=0):
    rng = np.random.default_rng(seed)
    months = pd.date_range("2015-10-01", "2016-08-01", freq="MS")
    shock = {m: (0.08 if m.month in (2, 3) else 0.0) for m in months}       # common spike, like Feb-Mar 2016
    rows = []
    for pm, base in ((TREATED, 0.07), (CONTROL, 0.09)):
        for u in range(n):
            for m in months:
                p = base + shock[m] + (effect if pm == TREATED and m >= pd.Timestamp("2016-05-01") else 0)
                rows.append((f"{pm}-{u}", m, pm, int(rng.uniform() < p)))
    return pd.DataFrame(rows, columns=["msno", "target_month", "pm", "churn"])

def test_did_recovers_effect_despite_common_shock():
    r = did(panel())
    assert abs(r["did"] + 0.05) < 3 * r["se"] + 0.005

def test_no_effect_gives_flat_pretrends_and_null_did():
    df = panel(effect=0.0, seed=1)
    r = did(df); es = event_study(df)
    assert abs(r["did"]) < 3 * r["se"] + 0.003
    assert es.attrs["pretrend_p"] > 0.01 and (es.event_time == -1).sum() == 1
