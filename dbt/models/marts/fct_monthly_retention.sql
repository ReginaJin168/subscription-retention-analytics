-- monthly retention KPIs (the MBR series and the input to anomaly monitoring); *_share columns are shares of churners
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
group by 1
