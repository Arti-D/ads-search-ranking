"""Предыдущие показы объявления в тот же день по его возрасту на момент показа."""
import duckdb

from .features import CACHE
from .candidates import build, DIR


def history_path(part, day):
    return DIR / f"prior_{part}_{day}.parquet"


def build_prior(part, day):
    # Один и тот же item_id может встретиться в нескольких выдачах. Для
    # сравнения используем исходную точность возраста. Отбрасываем равные
    # значения и близкие моменты (меньше минуты). В вычислении нет target.
    with duckdb.connect(config={"threads": 2, "memory_limit": "600MB"}) as con:
        con.read_parquet(str(CACHE / f"{part}.parquet")).create_view("ads")
        con.read_parquet(str(build(day, part))).create_view("candidates")
        con.execute("""
            create temp table repeated as
            select item_id from ads where day=? group by item_id having count(*) > 1
        """, [day])
        con.execute("""
            create temp table stats as
            select search_id, item_id,
                   count(*) over hist as prior_views,
                   avg(pctr) over hist as prior_pctr,
                   max(pctr) over hist as prior_peak,
                   item_age_days - max(item_age_days) over hist as since_last,
                   ln(1+price) - ln(1+avg(price) over hist) as price_change
            from ads semi join repeated using(item_id) where day=?
            window hist as (partition by item_id order by item_age_days
                            range between unbounded preceding and 0.000694444445 preceding)
        """, [day])
        out = con.sql("""
            select search_id, item_id, coalesce(prior_views,0)::float as prior_views,
                   prior_pctr::float as prior_pctr, prior_peak::float as prior_peak,
                   (c.pctr - prior_pctr)::float as prior_pctr_delta,
                   since_last::float as since_last, price_change::float as price_change
            from candidates c left join stats using (item_id, search_id)
            order by search_id, item_id
        """)
        out.write_parquet(str(history_path(part, day)), compression="zstd")
    print(part, day, "prior ready", flush=True)


if __name__ == "__main__":
    for part, days in [("train", range(5)), ("test", range(8, 13))]:
        for day in days:
            build_prior(part, day)
