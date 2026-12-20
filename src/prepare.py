"""Подготовить локальный кеш без запуска Jupyter."""
import duckdb

from .features import CACHE, ROOT


def main():
    raw = ROOT / "data" / "all_data"
    CACHE.mkdir(exist_ok=True, parents=True)
    types = {"search_id": "VARCHAR", "item_id": "VARCHAR", "query": "VARCHAR",
             "title": "VARCHAR", "price": "DOUBLE", "user_logcat_median_view_price_7d": "DOUBLE"}
    with duckdb.connect(config={"threads": 2, "memory_limit": "1GB"}) as con:
        for part in ("train", "test"):
            source = raw / f"{part}.csv.gz"
            dest = CACHE / f"{part}.parquet"
            if dest.exists() and dest.stat().st_mtime >= source.stat().st_mtime:
                print("Using", dest.name)
                continue
            tmp = dest.with_suffix(".tmp.parquet")
            con.read_csv(str(source), dtype=types).write_parquet(str(tmp), compression="zstd")
            tmp.replace(dest)
            print("Created", dest.name)


if __name__ == "__main__":
    main()
