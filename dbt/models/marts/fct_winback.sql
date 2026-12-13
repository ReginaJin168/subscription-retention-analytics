-- for every churned renewal decision: did the user ever come back, after how long, and with which payment method
with returns as (
    select p.target_month, p.msno,
           arg_min(t.transaction_date, t.transaction_date)    as return_date,
           arg_min(t.payment_method_id, t.transaction_date)   as return_payment_method
    from {{ ref('fct_renewal_panel') }} p
    join {{ ref('stg_transactions') }} t
      on t.msno = p.msno and not t.is_cancel and t.transaction_date > p.last_expire
    where p.is_churn
    group by all
)
select p.target_month, p.msno, p.churn_type, p.payment_method_id, p.revenue_at_risk, p.last_expire,
       r.return_date, r.return_payment_method,
       date_diff('day', p.last_expire, r.return_date) as days_to_return,
       date_diff('day', p.last_expire, date '2017-03-31') as days_observed
from {{ ref('fct_renewal_panel') }} p
left join returns r using (target_month, msno)
where p.is_churn
