-- one row per (user, target month in which the membership expires), every month incl. the censored March 2017:
-- label + churn type + revenue + point-in-time features
with labels as (
    select l.*,
           -- earlier renewal outcomes, only from months whose 30-day label window had closed before this target month
           count(*) filter (where is_churn and not is_censored) over p as prior_churns,
           count(*) over p                         as prior_renewal_cycles
    from {{ ref('int_expiry_labels') }} l
    window p as (partition by msno order by target_month range between unbounded preceding and interval 2 month preceding)
)
select
    l.target_month,
    l.msno,
    l.is_churn,
    l.is_censored,
    l.last_expire,
    l.gap_days,
    case when not l.is_churn then null
         when r.is_cancel then 'active_cancel'
         when r.is_auto_renew then 'passive_lapse'
         else 'manual_nonrenewal' end                              as churn_type,
    case when r.is_cancel then 'cancelled'
         when r.is_auto_renew then 'auto_renew'
         else 'manual' end                                          as renewal_mode,
    coalesce(r.monthly_list_price, 0)                               as revenue_at_risk,   -- monthly list price of the current plan
    -- point-in-time features (history strictly before target_month)
    date_diff('day', r.first_txn_date, l.target_month)              as tenure_days,
    date_diff('day', r.transaction_date, l.target_month)            as days_since_last_txn,
    day(l.last_expire)                                              as expire_day_of_month,
    r.payment_method_id, r.current_plan_days, r.list_price as last_list_price, r.amount_paid as last_amount_paid,
    r.monthly_list_price, r.monthly_paid,
    r.monthly_list_price - r.prev_monthly_list_price                as price_change,
    r.is_auto_renew as last_auto_renew, r.is_cancel as last_is_cancel,
    r.is_discounted as last_discounted, r.is_free as last_free,
    r.n_txn, r.n_cancel, r.n_cancel_180d, r.n_txn_90d, r.n_discounted, r.n_free, r.n_manual,
    r.n_payment_methods, r.lifetime_paid,
    l.prior_churns, l.prior_renewal_cycles,
    m.city, m.age, m.gender, m.registered_via,
    date_diff('day', m.registered_on, l.target_month)               as days_since_registration
from labels l
join {{ ref('int_txn_running') }} r on r.msno = l.msno and r.seq = l.last_seq
left join {{ ref('stg_members') }} m on m.msno = l.msno
