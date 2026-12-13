/*
  Running (cumulative) history at every transaction, in the labeller's total order.
  A renewal candidate's features are this table's row at its last pre-cutoff transaction (last_seq),
  so every feature only uses transactions dated before the target month: point-in-time correct by construction.
*/
with ordered as (
    select t.*,
           row_number() over (
               partition by msno
               order by transaction_date, plan_signature desc, is_cancel,
                        case when is_cancel then -epoch(expire_date) else epoch(expire_date) end
           ) as seq
    from {{ ref('stg_transactions') }} t
),
w as (
    select
        msno, seq, transaction_date, expire_date, payment_method_id, plan_days, list_price, amount_paid,
        is_auto_renew, is_cancel, is_discounted, is_free,
        min(transaction_date) over u                              as first_txn_date,
        count(*) over u                                           as n_txn,
        count(*) filter (where is_cancel) over u                  as n_cancel,
        count(*) filter (where is_discounted) over u              as n_discounted,
        count(*) filter (where is_free) over u                    as n_free,
        count(*) filter (where not is_auto_renew) over u          as n_manual,
        sum(amount_paid) over u                                   as lifetime_paid,
        count(distinct payment_method_id) over u                  as n_payment_methods,
        count(*) filter (where is_cancel) over d180               as n_cancel_180d,
        count(*) over d90                                         as n_txn_90d,
        -- price of the last real (non-cancel, paid-plan) subscription, and of the one before it
        last_value(case when not is_cancel and plan_days > 0 then list_price * 30.0 / plan_days end ignore nulls) over u as monthly_list_price,
        last_value(case when not is_cancel and plan_days > 0 then amount_paid * 30.0 / plan_days end ignore nulls) over u as monthly_paid,
        last_value(case when not is_cancel and plan_days > 0 then plan_days end ignore nulls) over u                       as current_plan_days
    from ordered
    window u    as (partition by msno order by seq rows between unbounded preceding and current row),
           d180 as (partition by msno order by transaction_date range between interval 180 day preceding and current row),
           d90  as (partition by msno order by transaction_date range between interval 90 day preceding and current row)
)
select *,
       lag(monthly_list_price) over (partition by msno order by seq) as prev_monthly_list_price
from w
