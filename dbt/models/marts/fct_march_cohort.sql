-- March 2017 expiries with Kaggle's corrected labels (train_v2) and listening behaviour before each user's expiry
with usage as (
    select f.msno,
           count(*)                                         as active_days,
           sum(u.total_secs) / 3600.0                        as hours_listened,
           sum(u.num_unq)                                    as unique_songs,
           sum(u.num_100 + u.num_985) / nullif(sum(u.num_25 + u.num_50 + u.num_75 + u.num_985 + u.num_100), 0) as completion_share,
           sum(u.total_secs) filter (where u.log_date >= f.last_expire - 7) / 3600.0 as hours_last_7d,
           date_diff('day', max(u.log_date), f.last_expire) as days_since_last_listen
    from {{ ref('int_renewal_features') }} f
    join {{ ref('stg_user_logs') }} u on u.msno = f.msno and u.log_date < f.last_expire   -- only behaviour before expiry
    where f.target_month = date '2017-03-01'
    group by f.msno, f.last_expire
)
select f.* exclude (is_churn, is_censored, churn_type, gap_days),
       o.is_churn as is_churn_official,
       date_diff('day', date '2017-03-01', f.last_expire) as days_observable_before_expiry,
       coalesce(u.active_days, 0) as active_days, coalesce(u.hours_listened, 0) as hours_listened,
       coalesce(u.unique_songs, 0) as unique_songs, u.completion_share,
       coalesce(u.hours_last_7d, 0) as hours_last_7d, u.days_since_last_listen
from {{ ref('int_renewal_features') }} f
join {{ ref('stg_official_labels') }} o on o.msno = f.msno and o.target_month = f.target_month
left join usage u on u.msno = f.msno
where f.target_month = date '2017-03-01'
