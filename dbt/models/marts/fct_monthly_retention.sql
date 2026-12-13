-- monthly retention KPIs for PAID subscriptions (the MBR series); *_share columns are shares of churners.
-- Trials (<30-day or free plans) are a conversion funnel and churn 70-90%: pooling them distorts every rate.
select
    target_month,
    count(*)                                                         as candidates,
    avg(is_churn::int)                                               as churn_rate,
    sum(revenue_at_risk)                                             as revenue_at_risk,
    sum(revenue_at_risk) filter (where is_churn)                     as churned_revenue,
    sum(revenue_at_risk) filter (where is_churn) / nullif(sum(revenue_at_risk), 0) as revenue_churn_rate,
    avg((churn_type = 'active_cancel')::int)                         as active_cancel_share,
    avg((churn_type = 'passive_lapse')::int)                         as passive_lapse_share,
    avg((churn_type = 'manual_nonrenewal')::int)                     as manual_nonrenewal_share,
    avg(last_discounted::int)                                        as discounted_share
from {{ ref('fct_renewal_panel') }}
where current_plan_days >= 30 and not last_free
group by 1
