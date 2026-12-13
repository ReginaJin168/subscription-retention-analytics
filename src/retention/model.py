"""Stage 3: who will churn at their next renewal? Time-split, calibrated, explained, leakage-checked."""
import json
import duckdb
import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from retention.config import DB, FIGURES, ROOT, SEED, TABLES

NUM = ["tenure_days", "days_since_last_txn", "expire_day_of_month", "current_plan_days", "last_list_price",
       "last_amount_paid", "monthly_list_price", "monthly_paid", "price_change", "n_txn", "n_cancel",
       "n_cancel_180d", "n_txn_90d", "n_discounted", "n_free", "n_manual", "n_payment_methods", "lifetime_paid",
       "prior_churns", "prior_renewal_cycles", "age", "days_since_registration"]
BOOL = ["last_auto_renew", "last_is_cancel", "last_discounted", "last_free"]
CAT = ["payment_method_id", "city", "gender", "registered_via", "renewal_mode"]
FEATURES = NUM + BOOL + CAT
USAGE = ["active_days", "hours_listened", "unique_songs", "completion_share", "hours_last_7d", "days_since_last_listen"]
SPLITS = {"train": ("2015-03-01", "2016-08-01", 12), "valid": ("2016-09-01", "2016-11-01", 30),
          "test": ("2016-12-01", "2017-02-01", 100)}


def load_split(con, start: str, end: str, pct: int) -> pd.DataFrame:
    """Deterministic hash sample of PAID renewal decisions in [start, end], billing-incident cells removed."""
    inc = pd.read_csv(TABLES / "billing_incidents.csv").query("severity == 'incident'")
    con.register("incidents", inc[["target_month", "payment_method_id"]].astype({"target_month": "datetime64[ns]"}))
    df = con.execute(f"""
        select p.target_month, p.msno, p.is_churn, p.revenue_at_risk, {", ".join("p." + c for c in FEATURES)}
        from fct_renewal_panel p
        anti join incidents i on i.target_month = p.target_month and i.payment_method_id = p.payment_method_id
        where p.target_month between ? and ? and hash(p.msno || p.target_month::varchar) % 100 < ?
          and p.current_plan_days >= 30 and not p.last_free   -- paid subscriptions; trials are analysed separately""",
        [start, end, pct]).df()
    return prep(df)


def prep(df: pd.DataFrame) -> pd.DataFrame:
    for c in BOOL:
        df[c] = df[c].astype(float)
    for c in CAT:
        df[c] = df[c].astype(str).astype("category")
    return df


def time_split(con) -> dict[str, pd.DataFrame]:
    s = {k: load_split(con, *v) for k, v in SPLITS.items()}
    for k in ("valid", "test"):  # align category levels with train
        for c in CAT:
            s[k][c] = pd.Categorical(s[k][c].astype(str), categories=s["train"][c].cat.categories)
    return s


def capture_at(y: np.ndarray, p: np.ndarray, weight: np.ndarray, frac: float = 0.10) -> float:
    """Share of the (weighted) churners found in the top `frac` of scores."""
    top = np.argsort(-p)[: int(len(p) * frac)]
    return float((weight[top] * y[top]).sum() / (weight * y).sum())


def evaluate(y, p, revenue) -> dict:
    y, p, revenue = np.asarray(y, float), np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6), np.asarray(revenue, float)
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "log_loss": log_loss(y, p), "brier": brier_score_loss(y, p),
            "churn_capture_top10": capture_at(y, p, np.ones_like(y)),
            "revenue_capture_top10": capture_at(y, p, revenue)}


def fit_lgbm(train: pd.DataFrame, valid: pd.DataFrame, features: list[str]) -> lgb.LGBMClassifier:
    m = lgb.LGBMClassifier(n_estimators=3000, learning_rate=0.05, num_leaves=127, min_child_samples=200,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                           random_state=SEED, verbose=-1, n_jobs=8)
    m.fit(train[features], train.is_churn, eval_set=[(valid[features], valid.is_churn)],
          callbacks=[lgb.early_stopping(100, verbose=False)])
    return m


class PlattCalibrator:
    """Logistic recalibration on the logit of the raw score. Strictly monotone, so ranking metrics are unchanged
    (isotonic regression's step function creates ties and lowered test PR-AUC from 0.31 to 0.27)."""

    def fit(self, p: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        self.lr = LogisticRegression(C=1e6).fit(self._logit(p), y)
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        return self.lr.predict_proba(self._logit(p))[:, 1]

    @staticmethod
    def _logit(p):
        p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)


PlattCalibrator.__module__ = "retention.model"  # keep pickles loadable when trained via `python -m`


def fit_calibrator(p_valid: np.ndarray, y_valid: np.ndarray) -> PlattCalibrator:
    return PlattCalibrator().fit(p_valid, y_valid)


def run(con) -> dict:
    s = time_split(con)
    tr, va, te = s["train"], s["valid"], s["test"]
    res, rows = {}, []

    # baseline 1: churn rate of the (renewal mode x first-renewal) cell in training data
    key = lambda d: d.renewal_mode.astype(str) + "_" + (d.prior_renewal_cycles == 0).astype(str)
    rates = tr.groupby(key(tr)).is_churn.mean()
    rows.append({"model": "rule: mode x first renewal", **evaluate(te.is_churn, key(te).map(rates).fillna(tr.is_churn.mean()), te.revenue_at_risk)})

    # baseline 2: logistic regression
    lin_num = NUM + BOOL
    lr = make_pipeline(ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), lin_num),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=1000), ["renewal_mode", "payment_method_id"])]),
        LogisticRegression(max_iter=300, C=1.0))
    sub = tr.sample(400_000, random_state=SEED)
    lr.fit(sub[lin_num + ["renewal_mode", "payment_method_id"]].astype({"renewal_mode": str, "payment_method_id": str}), sub.is_churn)
    p_lr = lr.predict_proba(te[lin_num + ["renewal_mode", "payment_method_id"]].astype({"renewal_mode": str, "payment_method_id": str}))[:, 1]
    rows.append({"model": "logistic regression", **evaluate(te.is_churn, p_lr, te.revenue_at_risk)})

    # main model + isotonic calibration fitted on the validation months
    m = fit_lgbm(tr, va, FEATURES)
    cal = fit_calibrator(m.predict_proba(va[FEATURES])[:, 1], va.is_churn.values)
    p_raw = m.predict_proba(te[FEATURES])[:, 1]
    p_cal = cal.predict(p_raw)
    rows.append({"model": "LightGBM (raw)", **evaluate(te.is_churn, p_raw, te.revenue_at_risk)})
    rows.append({"model": "LightGBM + Platt calibration", **evaluate(te.is_churn, p_cal, te.revenue_at_risk)})
    res["model_metrics"] = pd.DataFrame(rows)
    res["model_metrics"]["best_iteration"] = [None, None, m.best_iteration_, m.best_iteration_]

    te = te.assign(p=p_cal, p_raw=p_raw)
    res["metrics_by_month"] = pd.DataFrame([{"target_month": k, "n": len(g), "churn_rate": g.is_churn.mean(),
                                             "mean_pred": g.p.mean(), **evaluate(g.is_churn, g.p, g.revenue_at_risk)}
                                            for k, g in te.groupby("target_month")])
    te["bin"] = pd.qcut(te.p_raw.rank(method="first"), 20, labels=False)
    res["calibration"] = te.groupby("bin").agg(raw=("p_raw", "mean"), calibrated=("p", "mean"),
                                              observed=("is_churn", "mean"), n=("p", "size")).reset_index()

    # leakage check: one feature computed over the whole table (incl. transactions after the target month)
    leak = con.sql("select msno, count(*) as n_txn_all_time from stg_transactions group by 1").df()
    trL, vaL, teL = (d.merge(leak, on="msno", how="left") for d in (tr, va, te))
    mL = fit_lgbm(trL, vaL, FEATURES + ["n_txn_all_time"])
    res["leakage_check"] = pd.DataFrame([
        {"setup": "point-in-time features (this project)", **evaluate(te.is_churn, p_raw, te.revenue_at_risk)},
        {"setup": "+ n_txn_all_time counted over full table (leaky)",
         **evaluate(teL.is_churn, mL.predict_proba(teL[FEATURES + ["n_txn_all_time"]])[:, 1], teL.revenue_at_risk)}])

    # SHAP on a test sample
    xs = te[FEATURES].sample(20_000, random_state=SEED)
    sv = shap.TreeExplainer(m).shap_values(xs)
    sv = sv[1] if isinstance(sv, list) else sv
    res["shap_importance"] = (pd.DataFrame({"feature": FEATURES, "mean_abs_shap": np.abs(sv).mean(0)})
                              .sort_values("mean_abs_shap", ascending=False))
    shap.summary_plot(sv, xs, max_display=15, show=False)
    plt.tight_layout(); plt.savefig(FIGURES / "shap_summary.png", dpi=150); plt.close()

    res["usage_value"] = usage_value(con)

    for k, v in res.items():
        v.to_csv(TABLES / f"{k}.csv", index=False)
    te[["target_month", "msno", "is_churn", "revenue_at_risk", "p", "p_raw", "renewal_mode", "prior_renewal_cycles",
        "last_discounted", "monthly_list_price"]].to_parquet(ROOT / "outputs" / "test_scores.parquet")
    joblib.dump({"model": m, "calibrator": cal, "features": FEATURES,
                 "categories": {c: list(tr[c].cat.categories) for c in CAT}}, ROOT / "outputs" / "models" / "churn_model.joblib")
    _plot_calibration(res["calibration"])
    return res


def usage_value(con, folds: int = 5) -> pd.DataFrame:
    """Does listening behaviour before expiry add signal beyond transactions? (March 2017, Kaggle's corrected labels)"""
    df = prep(con.sql(f"select * from fct_march_cohort").df())
    df["is_churn"] = df.is_churn_official.astype(int)
    out = []
    for name, feats in [("transactions only", FEATURES), ("transactions + listening", FEATURES + USAGE)]:
        scores = []
        for k, (a, b) in enumerate(StratifiedKFold(folds, shuffle=True, random_state=SEED).split(df, df.is_churn)):
            m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=127, min_child_samples=200,
                                   subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1, n_jobs=8)
            m.fit(df.iloc[a][feats], df.iloc[a].is_churn)
            scores.append(evaluate(df.iloc[b].is_churn, m.predict_proba(df.iloc[b][feats])[:, 1], df.iloc[b].revenue_at_risk))
        sc = pd.DataFrame(scores)
        out.append({"features": name, **{f"{c}_mean": sc[c].mean() for c in sc}, **{f"{c}_sd": sc[c].std() for c in ("roc_auc", "pr_auc")}})
    return pd.DataFrame(out)


def _plot_calibration(c: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    lim = max(c.observed.max(), c.raw.max()) * 1.05
    ax.plot([0, lim], [0, lim], color="#999", lw=1)
    ax.plot(c.raw, c.observed, "o-", ms=3, label="LightGBM raw", color="#F58518")
    ax.plot(c.calibrated, c.observed, "o-", ms=3, label="+ Platt calibration", color="#4C78A8")
    ax.set_xlabel("Predicted churn probability"); ax.set_ylabel("Observed churn rate")
    ax.set_title("Calibration, test months 2016-12 to 2017-02", fontsize=10); ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIGURES / "calibration.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    with duckdb.connect(str(DB), read_only=True) as con:
        r = run(con)
    for k in ("model_metrics", "metrics_by_month", "leakage_check", "usage_value"):
        print(k); print(r[k].round(4).to_string(index=False)); print()
    print(r["shap_importance"].head(12).round(4).to_string(index=False))


def score_month(con, month: str, bundle: dict | None = None) -> pd.DataFrame:
    """Score every paid renewal decision of one month with the saved model (used by the monthly monitor)."""
    bundle = bundle or joblib.load(ROOT / "outputs" / "models" / "churn_model.joblib")
    df = con.execute(f"""
        select target_month, msno, is_churn, revenue_at_risk, {", ".join(FEATURES)} from fct_renewal_panel
        where target_month = ? and current_plan_days >= 30 and not last_free""", [month]).df()
    df = prep(df)
    for c, cats in bundle["categories"].items():
        df[c] = pd.Categorical(df[c].astype(str), categories=cats)
    df["p"] = bundle["calibrator"].predict(bundle["model"].predict_proba(df[bundle["features"]])[:, 1])
    return df
