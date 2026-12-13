-- the modelling panel: renewal decisions 2015-03 to 2017-02 whose 30-day outcome is fully observed
select * exclude (is_censored)
from {{ ref('int_renewal_features') }}
where target_month <= date '2017-02-01' and not is_censored
