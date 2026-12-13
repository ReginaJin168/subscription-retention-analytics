-- the last transaction used for features must be dated before the target month
select * from {{ ref('fct_renewal_panel') }} where days_since_last_txn < 1 or tenure_days < 1
