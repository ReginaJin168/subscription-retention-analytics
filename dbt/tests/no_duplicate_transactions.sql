select msno, transaction_date, plan_signature, is_cancel, expire_date, amount_paid, is_auto_renew, count(*)
from {{ ref('stg_transactions') }} group by all having count(*) > 1
