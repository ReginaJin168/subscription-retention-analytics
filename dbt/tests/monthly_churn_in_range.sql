select * from {{ ref('fct_monthly_retention') }} where churn_rate not between 0.005 and 0.30
