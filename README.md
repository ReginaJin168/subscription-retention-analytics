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
| Stack | DuckDB · dbt (11 models, 7 custom data tests) · LightGBM · SHAP · DML / AIPW · DiD · sBG · off-policy evaluation · lifelines · Dagster · Streamlit · Claude API · pytest + CI |

![Monthly churn by type](docs/monthly_churn_by_type.png)

## Findings

**1. The two largest churn spikes were payment-method outages, not users leaving.** In March 2016, 99.8% of the 72,813
auto-renew users on payment method 39 failed to renew in the same month. 93% came back, 95% of them on the same method,
but after a median 138 days, costing about **NT$57.3M** while they were away. In April 2015 three methods failed together
(68,980 users, **NT$28.5M**). Without those cells, paid-subscriber churn in the spike months falls from 15.2% to 6.4% and from 18.6% to 5.0%.

**2. Two-fifths of lost revenue is passive churn, and most of it is recovered in the first days.** Among paid
subscriptions, churned monthly revenue splits 53.2% manual non-renewal, **41.3%** passive lapse (auto-renew on, payment
did not go through) and 5.5% active cancellation. Of auto-renewals not completed by the expiry date, 79% succeed on day 1
and 83% by day 3; after that the curve rises slowly (88% by day 29). Passive churners who miss the 30-day window are not
lost for good: 56% return within a year (outages excluded), about as many as manual non-renewers (54%) and sooner
(median 153 vs 265 days). They are a win-back segment, not a write-off.

**3. The first renewal carries the risk.** Paid auto-renew subscribers churn 7.2% at their first renewal, 2.1% after
1–2 renewals and 1.2% after 12+; manual payers 28.9%, falling to 9.1% after 12 renewals. Overall, auto-renew churns 2.9%
per renewal and manual 20.8%. Paid-subscriber churn has a median of 4.6% a month. Free trials are a separate funnel
(72–83% do not convert) and are excluded from every subscriber rate here.

**4. A simple model ranks risk as well as a complex one, and no model sees payment shocks.** Test months Dec 2016 to
Feb 2017, paid subscriptions only:

| Model | ROC-AUC | PR-AUC | Churners in top 10% | Churned revenue in top 10% |
|---|---|---|---|---|
| Rule: renewal mode × first renewal | 0.777 | 0.209 | 52% | 56% |
| Logistic regression | 0.784 | 0.298 | 58% | 62% |
| LightGBM | 0.779 | 0.308 | 58% | 62% |

AUC is 0.86 / 0.85 in January / February but 0.66 in December, when churn on payment method 41 jumped from 0.7% to
3.7%: a payment-side event the monitor flags (finding 6) and no user-level model can. One feature that peeks at future
transactions lifts AUC to 0.88 and PR-AUC to 0.72: the leakage check shows how easily this task produces fake results.
Listening behaviour adds +0.013 AUC (5-fold CV, March 2017 cohort): real, small.

**5. The 149 → 119 discount lowers next-renewal churn by about 0.6 points for the users who got it, and does not pay
for itself under any estimate.**

| Estimator | Effect (pp) | 95% CI |
|---|---|---|
| Naive difference | −3.39 | |
| DML, partially linear | −1.24 | [−1.61, −0.87] |
| AIPW, ATE | −0.96 | [−1.39, −0.53] |
| **AIPW, ATT (discounted users)** | **−0.61** | [−1.10, −0.12] |

Most of the naive gap is selection: discounts went to users already less likely to leave. Estimates are medians over 5 repeated cross-fitting splits
(split-to-split spread is added to the SE). Diagnostics: 98,496 discounted users had propensity > 0.99 and were trimmed (no comparable controls); every discounted user was on
auto-renew; the placebo outcome (churn *before* the discount) is −0.19pp, about a third of the ATT, so residual
confounding remains; E-value 2.18. The decision is robust anyway: at NT$30 per discount and 12 retained months at NT$149, 1,000
discounts keep NT$10.9k (ATT) to NT$22.2k (DML) against NT$30k of cost.

**6. The monthly monitor catches what the model misses.** Replaying Sep 2016 to Feb 2017, it is silent for five months
and raises two alerts in December: a level shift on payment method 41 (4.9× its 3-month median) and calibration drift
(predicted 3.2%, observed 5.4%). It also writes a monthly HTML report (finding 10).

**A data fix worth knowing about.** Mar–Oct 2015 has ~860k ordinary NT$149 renewals logged with plan length and list
price 0. They are imputed as 30-day plans in staging (flagged, with the raw values kept in the label sort key so the
replicated labels are unchanged) and guarded by a dbt test.

## Phase 2 findings

**7. Moving customers to auto-renew cut churn even with a 20% price rise.** In April 2016 payment method 36 switched from
manual payment at NT$150 to auto-renew at NT$180; method 38 (manual, NT$149) did not change and had tracked it closely.
Difference-in-differences on paid renewals (month fixed effects, user-clustered errors): **−4.4pp churn** (95% CI −4.8
to −4.1) and **+NT$20 kept revenue per renewal decision** (about +14%). Pre-trends are not perfectly flat; allowing a
violation as large as the largest pre-period gap still leaves −2.5pp. What is identified is the package (auto-renew + price), not each part.

**8. Most of the first-renewal cliff is sorting, not loyalty.** A shifted-beta-geometric model (fitted on renewals 1–6,
8% error predicting renewals 7–18) implies churn falls from 9.9% to 2.0% over 12 renewals purely because likely leavers
leave first. Five-year LTV: **NT$4,436** for subscribers on auto-renew at their first renewal vs **NT$1,389** for manual
payers. Where the model misses, the misses line up with payment-method shocks in calendar time.

**9. Discount targeting.** Evaluated as a policy with doubly-robust off-policy evaluation, KKBox's
current discount targeting loses about **NT$9k per 1,000** eligible subscribers. Targeting by a cross-fitted uplift model
is estimated to gain NT$21–22k per 1,000 (95% CI above zero), but a quarter of those discounts go to users who were almost
never discounted, so it is a hypothesis for a randomised test (≈2,000 subscribers per arm), not a result. All causal and
policy estimates use 5 repeated cross-fitting splits and are reproducible run to run.

**10. Automation and an AI analyst on one metric layer.** Every metric is defined once (`metrics.py`); the dashboard, an
automated monthly HTML report and an AI analyst (Claude Opus 5.5 via the Anthropic SDK's tool runner, read-only tools
over the metric layer, 8-question auto-graded eval) all query it by name, so a number means the same thing everywhere.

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
make report    # monthly HTML reports in outputs/reports/
make eval      # AI analyst eval (calls Claude or OpenAI per .env; costs money)
```

Docs: `docs/memo.md` (one-page summary for a billing team). Monthly reports: `outputs/reports/`.

Raw data, the DuckDB warehouse and user-level scores are not in the repository (Kaggle competition rules).

## Limits and next steps

- Prices are list prices of the last plan; revenue figures are monthly-equivalent and ignore taxes and app-store fees.
- The causal estimate holds only where discounted and full-price users overlap; KKBox's targeting rule is unknown.
- Retry timing is observed, not experimented on; the recovery-revenue figures are scenarios with stated assumptions.
- The AI analyst's eval runs against the live API (`make eval`); its harness and grader are unit-tested offline. It uses
  Claude by default (`ant auth login` or `ANTHROPIC_API_KEY`); set `ANALYST_PROVIDER=openai` and `OPENAI_API_KEY` in a
  local `.env` (copy `.env.example`; gitignored) to run the same tools and eval on OpenAI.
