-- Kaggle's published labels: train = memberships expiring Feb 2017, train_v2 = March 2017
select msno, date '2017-02-01' as target_month, is_churn = 1 as is_churn from {{ pq('train') }}
union all
select msno, date '2017-03-01', is_churn = 1 from {{ pq('train_v2') }}
