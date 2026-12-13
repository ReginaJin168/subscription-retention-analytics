select * from {{ ref('fct_renewal_panel') }} where is_churn <> (churn_type is not null)
