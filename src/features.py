"""Чтение по дням. Внутри одной выдачи день всегда одинаковый."""

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "processed"
BASE = [
    "pctr", "price", "item_age_days", "category", "user_known", "user_history_present",
    "user_views_7d", "user_item_views_7d", "user_logcat_views_7d", "user_item_hours_since_view",
    "user_logcat_view_share_7d", "user_logcat_hours_since_view", "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]
TAILS = ["price", "item_age_days", "user_views_7d", "user_item_views_7d",
         "user_logcat_views_7d", "user_logcat_median_view_price_7d"]


def read_day(day, *, part="train", keys=False, grouped=False, text=False):
    """Возвращает данные в порядке строк исходного Parquet."""
    with duckdb.connect(config={"threads": 2, "memory_limit": "750MB"}) as con:
        con.read_parquet(str(CACHE / f"{part}.parquet")).create_view("ads")
        columns = [f"{name}::float as {name}" for name in BASE]
        if keys or grouped:
            columns.append("search_id")
        if keys:
            columns.append("item_id")
        if part == "train":
            columns.append("target::tinyint as target")
        query = f"select {', '.join(columns)} from ads where day=?"
        if text:
            query = text_query(", ".join(columns))
        df = con.execute(query, [day]).df()

    if df.empty:
        raise ValueError(f"В {part} нет дня {day}")
    df["category"] = df.category.astype("int32")
    if grouped:
        add_group_features(df)
        if not keys:
            df.drop(columns="search_id", inplace=True)
    return df


def text_query(columns):
    """Слова и числа сравниваем отдельно, чтобы различать, например, размеры шин."""
    return f"""
        with normalized as (
            select {columns},
                   replace(lower(coalesce(query, '')), 'ё', 'е') as q,
                   replace(lower(coalesce(title, '')), 'ё', 'е') as t
            from ads where day=?
        ), tokens as (
            select *,
                   list_distinct(regexp_extract_all(q, '[а-яa-z]+|[0-9]+')) as qw,
                   list_distinct(regexp_extract_all(t, '[а-яa-z]+|[0-9]+')) as tw
            from normalized
        ), matches as (
            select *,
                   len(list_intersect(qw, tw)) as matched,
                   len(list_intersect(list_transform(qw, x -> left(x, 4)),
                                      list_transform(tw, x -> left(x, 4)))) as prefixes,
                   list_filter(qw, x -> regexp_matches(x, '^[0-9]')) as numbers
            from tokens
        )
        select * exclude(q, t, qw, tw, matched, prefixes, numbers),
               length(q)::float as query_length, length(t)::float as title_length,
               (length(q)>0 and contains(t, q))::float as phrase,
               matched::float as common_tokens,
               (matched / nullif(len(qw), 0))::float as coverage,
               (matched / nullif(len(tw), 0))::float as precision_title,
               (prefixes / nullif(len(qw), 0))::float as prefix_coverage,
               (len(numbers) - len(list_intersect(numbers, tw)))::float as missing_numbers
        from matches
    """


def add_group_features(df):
    """Все статистики только по кандидатам текущей выдачи, без таргетов."""
    group = pd.factorize(df.search_id)[0]
    by = df.groupby(group, sort=False)
    df["size"] = by.pctr.transform("size").astype("float32")
    df["pctr_gap"] = by.pctr.transform("max") - df.pctr
    df["pctr_diff"] = df.pctr - by.pctr.transform("mean")
    df["pctr_std"] = by.pctr.transform("std").fillna(0)
    df["price_zero"] = (df.price == 0).astype("float32")
    df["user_price_dist"] = df.price_vs_user_logcat_median_7d.abs()
    for col in ("pctr", "price", "item_age_days"):
        df[col + "_rank"] = by[col].rank(pct=True, ascending=col != "pctr").astype("float32")
        if col != "pctr":
            gap = np.log1p(df[col]) - np.log1p(by[col].transform("median"))
            df[col + "_log_gap"] = gap
            df[col + "_distance"] = gap.abs()
