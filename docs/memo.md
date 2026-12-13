# Memo: Where subscription revenue leaks, and what to do about it

**To:** Head of Billing / Retention · **Data:** KKBox subscription transactions, Mar 2015 to Feb 2017 (16.6M renewal decisions)

## Bottom line

Half of the revenue lost to churn is failed payments, not customers choosing to leave. The two worst months on record
were payment-method outages. The levers that matter are on the billing side: detect outages fast, recover failed
renewals in the first three days, and focus on the first renewal. The current 149 → 119 discount costs more than it retains.

## What we found

| | Finding | Evidence |
|---|---|---|
| 1 | **Outages, not departures, caused the two biggest spikes** | Mar 2016: 99.8% of 72,813 auto-renew users on payment method 39 failed at once. 93% came back on the same method, after a median 138 days. Revenue lost while away: NT$57.3M. Apr 2015: three methods, NT$28.5M. |
| 2 | **Passive churn is two-fifths of churned revenue** | Paid subscriptions: manual non-renewal 53.2%, passive lapse 41.3%, active cancellation 5.5% |
| 3 | **Most recovery happens in three days** | Of auto-renewals not done by expiry, 79% succeed by day 1 and 83% by day 3, 88% by day 29. Passive churners are worth winning back: 56% return within a year, as many as manual non-renewers. |
| 4 | **The first renewal carries the risk** | Paid auto-renew churn is 7.2% at the first renewal vs 1–2% later; manual 29% vs 9% after 12 renewals |
| 5 | **The discount, as used, does not pay** | Effect on discounted users: −0.61pp of churn (95% CI −1.10 to −0.12). The raw gap of −3.4pp is mostly targeting. Even the most favourable estimate (−1.24pp) retains about NT$22k per 1,000 discounts against NT$30k of cost. Evaluated as a policy, current practice loses about NT$9k per 1,000 eligible subscribers. |
| 6 | **Risk scoring works on normal months only** | The top 10% of scores hold 58% of churners and 62% of churned revenue (AUC 0.85–0.86 in Jan–Feb). In Dec it fell to 0.66 because of a payment-side shock, which the monitor caught. |
| 7 | **Auto-renew beats price** | When one channel moved users from manual NT$150 to auto-renew NT$180, churn fell 4.4pp against an unchanged channel and revenue per renewal rose about 14%. |
| 8 | **Auto-renew subscribers are worth 3× more** | Five-year LTV: NT$4,436 (auto-renew at first renewal) vs NT$1,389 (manual). |

## Recommendations

1. **Run outages as incidents.** Page on a payment method whose churn jumps (the monitor already detects this). Then
   contact affected users to update their payment method within days, not months. The months-long absence is the cost.
2. **Invest in the first 72 hours after a failed renewal.** Use retry scheduling, card-updater services and reminders.
   Sizing: every extra 10% of passive lapses recovered is worth about NT$147k a month. That figure is a scenario: it
   assumes a recovered user stays 12 months.
3. **Convert manual payers to auto-renew.** It is the single biggest lever in the data (findings 7–8), and it tolerated a price rise.
4. **Make the first renewal a moment.** Use onboarding and a pre-renewal reminder for first-cycle subscribers, especially manual payers.
5. **Stop the current discount targeting; test a model-targeted one.** Off-policy evaluation suggests targeting by
   predicted uplift could gain about NT$21k per 1,000 subscribers, but a quarter of those discounts go to users who were
   almost never discounted, so it is a hypothesis. A randomised test needs about 2,000 subscribers per arm.
6. **Keep the risk model simple, and monitored.** The logistic model matches the tree model. Refit calibration monthly.

## How much to trust this

- Churn labels replicate Kaggle's official definition with 98.4% agreement. Features use only information available
  before each decision, and a deliberate leakage test shows what happens otherwise.
- The discount estimate is observational. The placebo check shows residual confounding of about a third of the effect, and
  98k discounted users had no comparable full-price users. That is why recommendation 5 is an experiment. The
  "current practice doesn't pay" conclusion holds under every estimator.
- Revenue figures are monthly list prices, before taxes and fees. The recovery value is a scenario, not a measured effect.
