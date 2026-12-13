-- all subscription transactions: v1 (to 2017-02) and v2 (to 2017-03) overlap, so exact duplicates are removed
with unioned as (
    select * from {{ pq('transactions') }}
    union
    select * from {{ pq('transactions_v2') }}
)
-- Logging gap: Mar-Oct 2015, ~860k ordinary paid renewals (mostly NT$149 auto-renew, expiry ~30 days out) were
-- recorded with plan_days = 0 and list_price = 0. Left as is they look like free/trial rows, carry no revenue and drop
-- out of the paid panel. Impute a 30-day plan at the paid price and flag it. plan_signature keeps the RAW values so the
-- official label ordering is unchanged.
, imputed as (
    select *,
           payment_plan_days = 0 and actual_amount_paid > 0 and is_cancel = 0 as is_plan_imputed
    from unioned
)
select
    msno,
    payment_method_id,
    case when is_plan_imputed then 30 else payment_plan_days end                as plan_days,
    case when is_plan_imputed then actual_amount_paid else plan_list_price end  as list_price,
    actual_amount_paid                          as amount_paid,
    is_plan_imputed,
    is_auto_renew = 1                           as is_auto_renew,
    is_cancel = 1                               as is_cancel,
    {{ yyyymmdd('transaction_date') }}          as transaction_date,
    {{ yyyymmdd('membership_expire_date') }}    as expire_date,
    -- the official labeller orders same-day transactions by this string signature (descending)
    cast(plan_list_price as varchar) || cast(payment_plan_days as varchar) || cast(payment_method_id as varchar) as plan_signature,
    actual_amount_paid > 0 and actual_amount_paid < plan_list_price and not is_plan_imputed as is_discounted,
    actual_amount_paid = 0                      as is_free
from imputed
