"""Сходство с запросом и другими кандидатами в пространстве E5."""
import duckdb
import numpy as np
import pandas as pd

from .encoder import E5
from .candidates import DIR, build


def feature_path(part, day):
    return DIR / f"e5_{part}_{day}.parquet"


def relative_features(df):
    grp = df.groupby("search_id", sort=False).e5
    mean = grp.transform("mean")
    std = grp.transform("std").fillna(0.)
    df["e5_gap"] = df.e5 - grp.transform("max")
    df["e5_spread"] = std
    df["e5_diff"] = df.e5 - mean
    df["e5_z"] = df.e5_diff / std.clip(lower=1e-5)
    df["e5_rank"] = grp.rank(ascending=False, pct=True).astype("float32")
    df["e5_vs_pctr"] = df.e5_rank - df.pctr_rank
    df["e5_vs_words"] = (df.e5_rank - df.groupby("search_id", sort=False).trigram_cos.rank(
        pct=True, ascending=False)).astype("float32")


def neighbor_features(vec, price, pctr, seen, similarity):
    # Строка матрицы — одно объявление, столбцы — кандидаты той же выдачи.
    n = len(vec)
    if n < 2:
        return np.full((n, 6), np.nan, dtype="f")
    cos = vec @ vec.T
    np.fill_diagonal(cos, -2.)
    nearest = np.argsort(-cos, axis=1)[:, :min(4, n-1)]
    neighbors = np.take_along_axis(cos, nearest, axis=1)
    affinity = np.where(seen[None, :] > 0, cos, -2.).max(axis=1)
    affinity[affinity < -1.] = np.nan
    return np.column_stack([
        neighbors[:, 0], neighbors.mean(axis=1), affinity,
        price - price[nearest].mean(axis=1),
        pctr[nearest].mean(axis=1), similarity - similarity[nearest].mean(axis=1)
    ])


def build_relevance(part, day, data):
    base = E5 / f"{part}_{day}"
    q = np.load(base.with_suffix(".student_q.npy"), mmap_mode="r")
    t = np.load(base.with_suffix(".student_t.npy"), mmap_mode="r")
    for field in ("q", "t"):
        data[field] = pd.factorize(data[field])[0]
    with duckdb.connect(config={"threads": 2, "memory_limit": "500MB"}) as con:
        con.read_parquet(str(build(day, part))).create_view("ads")
        con.register("lookup", data)
        df = con.sql("""
            select search_id, item_id, q, t, price, pctr_z, pctr_rank, trigram_cos, user_item_views_7d
            from lookup join ads using(search_id, item_id) order by search_id, item_id
        """).df()
        ids = df.search_id.to_numpy()
        edges = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1])+1, len(ids)]
        qi, ti = df.q.to_numpy(), df.t.to_numpy()
        price = np.log1p(df.price.to_numpy())
        pctr = df.pctr_z.fillna(0).to_numpy()
        seen = df.user_item_views_7d.to_numpy()
        values = np.empty((len(df), 7), dtype="f")
        for a,b in zip(edges, edges[1:]):
            vec = t[ti[a:b]].astype("f")
            query = q[qi[a:b]].astype("f")
            values[a:b, 0] = np.einsum("ij,ij->i", vec, query)
            values[a:b, 1:] = neighbor_features(vec, price[a:b], pctr[a:b], seen[a:b], values[a:b, 0])
        if not np.isfinite(values[:, 0]).all():
            raise ValueError("Некорректное сходство E5")
        drop = df.columns[2:]
        cols = ["e5", "near_max", "near_avg", "near_seen", "near_price_diff", "near_pctr", "near_e5_diff"]
        df[cols] = values
        relative_features(df)
        result = df.drop(columns=drop)
        con.from_df(result).write_parquet(str(feature_path(part, day)), compression="zstd")
    print(part, day, len(result), "E5 features", flush=True)


