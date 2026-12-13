-- every paid, non-cancel transaction must have a plan length after staging (see the imputation note there)
select * from {{ ref('stg_transactions') }}
where not is_cancel and amount_paid > 0 and (plan_days is null or plan_days <= 0)
