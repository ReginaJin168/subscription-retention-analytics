-- the re-implemented labels must match Kaggle's published February labels for >= 95% of shared users
{{ config(enabled=env_var('RET_FULL_DATA', '1') == '1') }}
with j as (
    select (m.is_churn = o.is_churn)::int as agree
    from {{ ref('int_expiry_labels') }} m
    join {{ ref('stg_official_labels') }} o using (msno, target_month)
    where m.target_month = date '2017-02-01'
)
select avg(agree) as agreement from j having avg(agree) < 0.95
