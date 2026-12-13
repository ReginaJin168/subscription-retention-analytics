{% macro pq(name) -%}
read_parquet('{{ env_var("RET_PQ_DIR", "../data/parquet") }}/{{ name }}.parquet')
{%- endmacro %}
{% macro yyyymmdd(col) -%}
strptime(cast({{ col }} as varchar), '%Y%m%d')::date
{%- endmacro %}
