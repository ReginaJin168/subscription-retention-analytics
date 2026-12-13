# Subscription retention analytics

**Why do subscribers stop paying, which of those losses can a billing team prevent, and does a discount help?**

KKBox (Kaggle WSDM 2018) is a music-streaming subscription business. I treat it the way a recurring-billing
product would: every month, each subscriber whose plan expires faces a *renewal decision*, and every lost renewal is
lost recurring revenue. The project rebuilds the churn label from 22.9M raw transactions, decomposes 24 months of
churn into causes, predicts who will churn, estimates the causal effect of a discount, sizes passive (payment-failure)
churn, and runs all of it as a monitored monthly pipeline.

| | |
|---|---|
| Data | 22.9M transactions, 6.8M members, 18.4M daily listening logs (Kaggle; not redistributed) |
| Panel | **16.6M renewal decisions**, Mar 2015 to Feb 2017, plus the Mar 2017 cohort with Kaggle's corrected labels |
| Stack | DuckDB · dbt (11 models, 7 custom data tests) · LightGBM · SHAP · DML / AIPW · lifelines · Dagster · Streamlit · pytest + CI |

![Monthly churn by type](docs/monthly_churn_by_type.png)

## Findings

**1. The two largest churn spikes were payment-method outages, not users leaving.** In March 2016, 99.8% of the 72,813
auto-renew users on payment method 39 failed to renew in the same month. 93% came back, 95% of them on the same method,
but after a median 138 days, costing about **NT$57.3M** while they were away. In April 2015 three methods failed together
(68,980 users, **NT$28.5M**). Without those cells the spike months fall from 18.0% to 9.8% and from 19.2% to 6.0% churn.

**2. Passive churn is half of lost revenue, and it is recoverable only in the first days.** Churned monthly revenue
splits **49.8%** passive lapse (auto-renew on, payment did not go through), 43.8% manual non-renewal, 6.4% active
cancellation. Of auto-renewals not completed by the expiry date, 73% succeed on day 1 and 76.5% by day 3; after that
the curve is nearly flat. Passive churners who miss the 30-day window rarely return: 34% within a year (outages
excluded), fewer than manual non-renewers (46%).

**3. The first renewal is the cliff.** Auto-renew users churn 14.5% at their first renewal and 1–4% afterwards; manual
payers 38%, falling to 10% after 12 renewals. Paid-subscriber churn has a median of 4.6% a month.

**4. A simple model ranks risk as well as a complex one, and no model sees payment shocks.** Test months Dec 2016 to
Feb 2017, paid subscriptions only:

| Model | ROC-AUC | PR-AUC | Churners in top 10% | Churned revenue in top 10% |
|---|---|---|---|---|
| Rule: renewal mode × first renewal | 0.777 | 0.209 | 52% | 56% |
| Logistic regression | 0.787 | 0.301 | 58% | 63% |
| LightGBM | 0.778 | 0.310 | 58% | 61% |

AUC is 0.86 / 0.85 in January / February but 0.66 in December, when churn on payment method 41 jumped from 0.7% to
3.7%: a payment-side event the monitor flags (finding 6) and no user-level model can. One feature that peeks at future
transactions lifts AUC to 0.88 and PR-AUC to 0.72: the leakage check shows how easily this task produces fake results.
Listening behaviour adds +0.013 AUC (5-fold CV, March 2017 cohort): real, small.

**5. The 149 → 119 discount lowers next-renewal churn by at most about half a point, and does not pay for itself
under any estimate.**

| Estimator | Effect (pp) | 95% CI |
|---|---|---|
| Naive difference | −3.39 | |
| DML, partially linear | −1.16 | [−1.53, −0.80] |
| AIPW, ATE | −0.83 | [−1.29, −0.37] |
| **AIPW, ATT (discounted users)** | **−0.55** | [−1.05, −0.06] |

Most of the naive gap is selection: discounts went to users already less likely to leave. Diagnostics: 101,375
discounted users had propensity > 0.99 and were trimmed (no comparable controls); every discounted user was on
auto-renew; the placebo outcome (churn *before* the discount) is −0.27pp, about half the ATT, so residual confounding
remains; E-value 2.09. The decision is robust anyway: at NT$30 per discount and 12 retained months at NT$149, 1,000
discounts keep NT$9.8k (ATT) to NT$20.7k (DML) against NT$30k of cost.

**6. The monthly monitor catches what the model misses.** Replaying Sep 2016 to Feb 2017, it is silent for five months
and raises two alerts in December: a level shift on payment method 41 (4.9× its 3-month median) and calibration drift
(predicted 3.2%, observed 5.4%).

**A data fix worth knowing about.** Mar–Oct 2015 has ~860k ordinary NT$149 renewals logged with plan length and list
price 0. They are imputed as 30-day plans in staging (flagged, with the raw values kept in the label sort key so the
replicated labels are unchanged) and guarded by a dbt test.

## How it is built

```
Kaggle 7z ─▶ parquet ─▶ dbt (DuckDB)                                   ─▶ Python analyses            ─▶ outputs/
                         staging      stg_transactions (v1 ∪ v2, deduped)    decomposition.py              tables/*.csv
                         intermediate int_expiry_labels  (label logic)       model.py                      figures/*.png
                                      int_txn_running    (running windows)   causal.py                     alerts/*.json
                                      int_renewal_features                   passive.py                 ─▶ app/dashboard.py
                         marts        fct_renewal_panel, fct_monthly_retention, fct_winback, fct_march_cohort
                                      ▲ dbt tests: label agreement ≥ 95%, point-in-time features, uniqueness, ranges
Dagster: one asset graph over dbt models + analyses; monthly partitioned monitor on a schedule
```

**Labels.** Kaggle's labeller (Scala/Spark) re-implemented in SQL and generalised from one month to 24: order
transactions, walk forward from the last expiry before the target month (a cancellation can only move expiry earlier),
churn if no non-cancel renewal within 30 days. Agreement with the official labels: 98.4% (Feb 2017, 879k users),
96.5% (Mar 2017). The rest traces to Kaggle using a different data snapshot. Seven hand-built edge cases are tested
through dbt on fixtures.

**No leakage by construction.** Every feature comes from the running-window row of the last transaction *before* the
target month; prior-churn counts use only label windows that had already closed. A dbt test fails the build if any
feature is computed after the decision date.

**Time split.** Train 2015-03 to 2016-08, validate/calibrate 2016-09 to 11, test 2016-12 to 2017-02. Billing-incident
cells are removed from training (they are not predictable from user history). Trials are modelled apart from paid renewals.

**Causal design.** Treatment: paid 119 on a 149 30-day plan. Outcome: churn at the next renewal. Covariates: pre-treatment
history only (discount counts and lifetime spend are rebuilt to exclude the treated payment). Nuisance models are
cross-fitted LightGBM (5 folds); propensity trimmed to (0.01, 0.99). Estimators are checked on simulated confounded
data where the naive difference has the wrong sign (tests/test_causal.py).

## Run it

```bash
make setup     # uv venv + install
make data      # needs a Kaggle account that accepted the competition rules, and ~/.kaggle/kaggle.json
make all       # dbt build + tests, every analysis, monthly monitor replay (about half an hour on a laptop)
make dashboard # Streamlit on the aggregate tables
make dagster   # asset graph, runs and checks in the Dagster UI
make test      # pytest; needs no Kaggle data (label tests run dbt on fixtures)
```

Docs: `docs/memo.md` (one-page summary for a billing team), `docs/deep-dive.md` (every decision explained),
`docs/interview-qa.md`.

Raw data, the DuckDB warehouse and user-level scores are not in the repository (Kaggle competition rules).

## Limits and next steps

- Prices are list prices of the last plan; revenue figures are monthly-equivalent and ignore taxes and app-store fees.
- The causal estimate holds only where discounted and full-price users overlap; KKBox's targeting rule is unknown.
- Retry timing is observed, not experimented on; the recovery-revenue figures are scenarios with stated assumptions.
- Planned: price-elasticity event study around the 180 tier (May 2016), cohort LTV (sBG), off-policy evaluation of a
  targeted-discount policy, a semantic metric layer, and an assistant that answers questions through the metric layer only.
