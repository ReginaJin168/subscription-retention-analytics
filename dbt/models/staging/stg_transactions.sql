-- all subscription transactions: v1 (to 2017-02) and v2 (to 2017-03) overlap, so exact duplicates are removed
with unioned as (
    select * from {{ pq('transactions') }}
    union
    select * from {{ pq('transactions_v2') }}
)
select
    msno,
    payment_method_id,
    payment_plan_days                           as plan_days,
    plan_list_price                             as list_price,
    actual_amount_paid                          as amount_paid,
    is_auto_renew = 1                           as is_auto_renew,
    is_cancel = 1                               as is_cancel,
    {{ yyyymmdd('transaction_date') }}          as transaction_date,
    {{ yyyymmdd('membership_expire_date') }}    as expire_date,
    -- the official labeller orders same-day transactions by this string signature (descending)
    cast(plan_list_price as varchar) || cast(payment_plan_days as varchar) || cast(payment_method_id as varchar) as plan_signature,
    amount_paid > 0 and amount_paid < list_price as is_discounted,
    amount_paid = 0                             as is_free
from unioned
