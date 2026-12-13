/*
  Re-implementation of Kaggle's WSDMChurnLabeller.scala, generalised to every target month M.
  1. History = all transactions dated before month M (the published script uses only month M-1, which misses
     members on long plans bought earlier; Kaggle's own label file includes them). Order them as the labeller
     does and take the last row's expire date.
  2. Users whose last expire date falls in month M are renewal candidates.
  3. Walk the transactions after the history cutoff in the same order: a cancellation can only pull the
     expire date earlier; the first non-cancel transaction gives gap = its date - (possibly earlier) expire date.
  4. Churn = no such transaction, or gap >= 30 days.
  Only future rows dated before last_expire + 30 days can change the label (the expire date only moves
  earlier), so the future scan is limited to that window, which keeps the join small and the result exact.
*/
with months as (
    select unnest(generate_series(date '{{ var("first_target_month") }}', date '{{ var("last_target_month") }}', interval 1 month))::date as target_month
),
ordered as (
    select t.*,
           -- total order equivalent to the labeller's comparator
           row_number() over (
               partition by msno
               order by transaction_date, plan_signature desc, is_cancel,
                        case when is_cancel then -epoch(expire_date) else epoch(expire_date) end
           ) as seq
    from {{ ref('stg_transactions') }} t
),
history_last as (
    select m.target_month, o.msno,
           arg_max(o.expire_date, o.seq)   as last_expire,
           arg_max(o.seq, o.seq)           as last_seq
    from months m
    join ordered o
      on o.transaction_date <  m.target_month
    group by all
),
candidates as (
    select * from history_last
    where last_expire >= target_month and last_expire < target_month + interval 1 month
),
future as (
    select c.target_month, c.msno, c.last_expire, o.seq, o.is_cancel, o.transaction_date, o.expire_date
    from candidates c
    join ordered o
      on o.msno = c.msno
     and o.transaction_date >= c.target_month                      -- after the history cutoff
     and o.transaction_date <  c.last_expire + interval 30 day
),
walked as (
    select *,
           least(last_expire,
                 coalesce(min(case when is_cancel then expire_date end) over (
                     partition by target_month, msno order by seq
                     rows between unbounded preceding and 1 preceding), last_expire)) as effective_expire
    from future
),
first_renewal as (
    select target_month, msno,
           arg_min(date_diff('day', effective_expire, transaction_date), seq) as gap_days,
           arg_min(transaction_date, seq)                                     as renewal_date
    from walked
    where not is_cancel
    group by all
)
select
    c.target_month,
    c.msno,
    c.last_expire,
    c.last_seq,
    r.renewal_date,
    r.gap_days,
    coalesce(r.gap_days < 30, false) = false as is_churn,
    -- not renewed yet, but the 30-day window runs past the end of the data: label unknown
    r.gap_days is null and c.last_expire + interval 30 day > date '{{ var("data_end") }}' as is_censored
from candidates c
left join first_renewal r using (target_month, msno)
