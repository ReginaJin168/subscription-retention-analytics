# One command per stage; `make all` reproduces every table and figure from the Kaggle files.
PY      := .venv/bin/python
DBT     := cd dbt && ../.venv/bin/dbt
export RET_DB      := $(CURDIR)/warehouse.duckdb
export RET_PQ_DIR  := $(CURDIR)/data/parquet

.PHONY: setup data dbt decomposition model causal passive pricing ltv policy report monitor test all dagster dashboard eval

setup:          ## create the environment
	uv venv --python 3.12 && uv pip install -e .

data:           ## download from Kaggle (needs accepted competition rules + ~/.kaggle/kaggle.json), convert to parquet
	cd data/raw && for f in train.csv.7z train_v2.csv.7z transactions.csv.7z transactions_v2.csv.7z members_v3.csv.7z user_logs_v2.csv.7z WSDMChurnLabeller.scala; do \
	  ../../.venv/bin/kaggle competitions download -c kkbox-churn-prediction-challenge -f $$f -p . -q; done
	$(PY) scripts/extract.py

dbt:            ## build the warehouse and run all data tests
	$(DBT) build --project-dir . --profiles-dir .

decomposition: ; $(PY) -m retention.decomposition
model:         ; $(PY) -m retention.model
causal:        ; $(PY) -m retention.causal
passive:       ; $(PY) -m retention.passive
pricing:       ; $(PY) -m retention.pricing
ltv:           ; $(PY) -m retention.ltv
policy:        ; $(PY) -m retention.policy
report:        ; $(PY) -m retention.report 2016-09 2016-10 2016-11 2016-12 2017-01 2017-02
eval:           ## AI analyst eval: calls the API (costs money). Provider and key come from .env (see .env.example)
	$(PY) -m retention.analyst_eval

monitor:        ## replay the monthly monitor over the post-training months
	for m in 2016-09-01 2016-10-01 2016-11-01 2016-12-01 2017-01-01 2017-02-01; do \
	  .venv/bin/dagster asset materialize -m retention.orchestration --select monthly_monitor --partition $$m; done

test:           ## unit + fixture tests (no Kaggle data needed)
	.venv/bin/pytest -q

dashboard:      ## Streamlit dashboard on the aggregate tables
	.venv/bin/streamlit run app/dashboard.py

dagster:        ## open the Dagster UI (asset graph, runs, checks, schedule)
	.venv/bin/dagster dev -m retention.orchestration

all: dbt decomposition model causal passive pricing ltv policy monitor report
