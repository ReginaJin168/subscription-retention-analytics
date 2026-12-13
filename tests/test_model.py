import numpy as np
from retention.model import SPLITS, capture_at, evaluate, fit_calibrator

def test_splits_do_not_overlap_and_are_ordered():
    tr, va, te = SPLITS["train"], SPLITS["valid"], SPLITS["test"]
    assert tr[1] < va[0] and va[1] < te[0]

def test_capture_at_perfect_and_weighted():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0]); p = np.linspace(1, 0, 10)
    assert capture_at(y, p, np.ones(10), 0.2) == 1.0
    assert capture_at(y, p, np.array([3, 1, 1, 1, 1, 1, 1, 1, 1, 1.]), 0.1) == 0.75

def test_calibrator_is_monotone_and_bounded():
    rng = np.random.default_rng(0); p = rng.uniform(size=5000); y = rng.uniform(size=5000) < p ** 2
    out = fit_calibrator(p, y).predict(np.linspace(-1, 2, 50))
    assert np.all(np.diff(out) >= 0) and out.min() > 0 and out.max() < 1

def test_evaluate_keys():
    r = evaluate([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8], [1, 1, 1, 1])
    assert r["roc_auc"] == 1.0 and set(r) >= {"pr_auc", "brier", "revenue_capture_top10"}
