import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DB = Path(os.environ.get("RET_DB", ROOT / "warehouse.duckdb"))
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"
ALERTS = ROOT / "outputs" / "alerts"
SEED = 42
DATA_END = "2017-03-31"
for d in (TABLES, FIGURES, ALERTS):
    d.mkdir(parents=True, exist_ok=True)
