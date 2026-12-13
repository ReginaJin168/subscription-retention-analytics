"""Monthly monitors run after each refresh: segment churn anomalies, model score drift, calibration drift.
Each check only looks at the month being monitored and the months before it (as it would in production)."""
import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from retention.config import ALERTS
from retention.decomposition import robust_z


@dataclass
class Alert:
    month: str
    check: str
    severity: str        # "critical" | "warning"
    segment: str
    value: float
    threshold: float
    message: str


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population stability index of `actual` scores against the reference distribution `expected`."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(((a - e) * np.log(a / e)).sum())


def segment_anomalies(seg: pd.DataFrame, month: str, lookback: int = 12, min_n: int = 5000,
                      z: float = 6.0, jump_ratio: float = 3.0, jump_abs: float = 0.01) -> list[Alert]:
    """seg: [target_month, segment, n, churn_rate]. Two rules, either fires:
    1. robust z against the segment's previous `lookback` months (catches spikes on a stable baseline);
    2. level shift: >= `jump_ratio` x the median of the last 3 months and >= `jump_abs` higher. A trending segment
       (e.g. method 41, churn falling 10% -> 0.6% over 2016) inflates the 12-month MAD and hides a 5x jump from rule 1."""
    seg = seg.assign(target_month=pd.to_datetime(seg.target_month))
    m = pd.Timestamp(month)
    alerts = []
    for s, g in seg.groupby("segment"):
        hist = g[(g.target_month < m) & (g.target_month >= m - pd.DateOffset(months=lookback))]
        cur = g[g.target_month == m]
        if cur.empty or len(hist) < 6 or cur.n.iloc[0] < min_n:
            continue
        zz = robust_z(pd.concat([hist.churn_rate, cur.churn_rate])).iloc[-1]
        rate = cur.churn_rate.iloc[0]
        recent = hist.sort_values("target_month").churn_rate.tail(3).median()
        sev = "critical" if rate >= 0.5 else "warning"
        if zz > z and rate - hist.churn_rate.median() >= jump_abs:   # statistically AND practically significant
            alerts.append(Alert(month, "segment_churn_anomaly", sev, str(s), float(rate), z,
                                f"churn {rate:.1%} vs median {hist.churn_rate.median():.1%} over prior {len(hist)} months (robust z={zz:.0f})"))
        elif rate >= jump_ratio * recent and rate - recent >= jump_abs:
            alerts.append(Alert(month, "segment_churn_level_shift", sev, str(s), float(rate), jump_ratio,
                                f"churn {rate:.1%} is {rate / recent:.1f}x the last-3-month median {recent:.1%}"))
    return alerts


def score_drift(reference: np.ndarray, current: np.ndarray, month: str) -> list[Alert]:
    v = psi(reference, current)
    if v >= 0.25:
        return [Alert(month, "score_drift_psi", "critical", "all", v, 0.25, f"score PSI {v:.3f} >= 0.25: model inputs have shifted")]
    if v >= 0.10:
        return [Alert(month, "score_drift_psi", "warning", "all", v, 0.10, f"score PSI {v:.3f} >= 0.10")]
    return []


def calibration_drift(pred_mean: float, observed: float, month: str, rel_tol: float = 0.25) -> list[Alert]:
    """Once a month's labels have matured: mean predicted churn vs observed churn."""
    rel = abs(observed - pred_mean) / max(pred_mean, 1e-9)
    if rel > rel_tol:
        return [Alert(month, "calibration_drift", "warning", "all", rel, rel_tol,
                      f"predicted {pred_mean:.2%} vs observed {observed:.2%} churn ({rel:.0%} off)")]
    return []


def write_alerts(month: str, alerts: list[Alert]) -> pd.DataFrame:
    df = pd.DataFrame([asdict(a) for a in alerts], columns=list(Alert.__dataclass_fields__))
    (ALERTS / f"{month[:7]}.json").write_text(json.dumps([asdict(a) for a in alerts], indent=2, default=str))
    return df
