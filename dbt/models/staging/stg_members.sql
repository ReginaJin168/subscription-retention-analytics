select
    msno,
    city,
    case when bd between 10 and 80 then bd end    as age,          -- raw bd has 0s and impossible values
    coalesce(gender, 'unknown')                    as gender,
    registered_via,
    {{ yyyymmdd('registration_init_time') }}       as registered_on
from {{ pq('members_v3') }}
