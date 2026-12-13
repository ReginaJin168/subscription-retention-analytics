select msno, target_month, count(*) from {{ ref('fct_renewal_panel') }} group by all having count(*) > 1
