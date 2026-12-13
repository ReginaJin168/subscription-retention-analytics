import os, subprocess
from pathlib import Path
import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def build_fixture_warehouse(tmp: Path, transactions: list[tuple], select: str) -> duckdb.DuckDBPyConnection:
    """Write fixture parquet files with the real Kaggle schemas, run dbt on them, return a connection."""
    pq = tmp / "pq"; pq.mkdir()
    cols = ["msno","payment_method_id","payment_plan_days","plan_list_price","actual_amount_paid",
            "is_auto_renew","transaction_date","membership_expire_date","is_cancel"]
    tx = pd.DataFrame(transactions, columns=cols)
    tx.to_parquet(pq / "transactions.parquet")
    tx.iloc[:0].to_parquet(pq / "transactions_v2.parquet")
    users = sorted(tx.msno.unique())
    pd.DataFrame({"msno": users, "city": 1, "bd": 30, "gender": "female", "registered_via": 7,
                  "registration_init_time": 20140101}).to_parquet(pq / "members_v3.parquet")
    pd.DataFrame({"msno": users, "is_churn": 0}).to_parquet(pq / "train.parquet")
    pd.DataFrame({"msno": users, "is_churn": 0}).to_parquet(pq / "train_v2.parquet")
    pd.DataFrame({"msno": users[:1], "date": 20170301, "num_25": 1, "num_50": 0, "num_75": 0, "num_985": 0,
                  "num_100": 1, "num_unq": 2, "total_secs": 300.0}).to_parquet(pq / "user_logs_v2.parquet")
    env = {**os.environ, "RET_DB": str(tmp / "wh.duckdb"), "RET_PQ_DIR": str(pq), "RET_FULL_DATA": "0"}
    r = subprocess.run([str(ROOT / ".venv/bin/dbt"), "run", "--project-dir", str(ROOT / "dbt"),
                        "--profiles-dir", str(ROOT / "dbt"), "--select", select],
                       env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:]
    return duckdb.connect(str(tmp / "wh.duckdb"), read_only=True)
