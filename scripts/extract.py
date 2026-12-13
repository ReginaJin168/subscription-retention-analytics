"""Extract the KKBox .7z archives in data/raw and convert each CSV to Parquet in data/parquet."""
import sys
from pathlib import Path
import duckdb
import py7zr

ROOT = Path(__file__).resolve().parents[1]
RAW, PQ = ROOT / "data" / "raw", ROOT / "data" / "parquet"

def main(names: list[str]) -> None:
    PQ.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    for arc in sorted(RAW.glob("*.csv.7z")):
        stem = arc.name.removesuffix(".csv.7z")
        if names and stem not in names:
            continue
        out = PQ / f"{stem}.parquet"
        if out.exists():
            continue
        with py7zr.SevenZipFile(arc) as z:
            z.extractall(RAW)
        csv = next(RAW.rglob(f"{stem}.csv"))
        con.execute(f"copy (select * from read_csv('{csv}', header=true, auto_detect=true, sample_size=-1)) to '{out}' (format parquet)")
        csv.unlink()
        n = con.execute(f"select count(*) from '{out}'").fetchone()[0]
        print(f"{stem}: {n:,} rows", flush=True)

if __name__ == "__main__":
    main(sys.argv[1:])
