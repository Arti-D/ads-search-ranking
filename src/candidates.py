"""Признаки одной выдачи. Кеш на диске позволяет сравнивать модели без повторной токенизации."""
import math
import re
from collections import Counter
from time import monotonic

import duckdb
import numpy as np
import pandas as pd

from .features import BASE, CACHE, add_group_features

DIR = CACHE / "candidates"
TOKEN = re.compile("[а-яa-z]+|[0-9]+")
BASIC_TEXT = ["query_length", "title_length", "phrase", "common_tokens", "coverage",
              "precision_title", "prefix_coverage", "missing_numbers"]
EXTRA = ["num_match", "extra_numbers", "word_start", "position", "unique_title",
         "trigram_cover", "trigram_cos", "tfidf_cos", "bm25", "word_support",
         "len_ratio", "exact", "unique_letters", "masked"]


def normalize(s):
    return s.lower().replace("ё", "е")


def trigrams(text):
    s = " " + " ".join(TOKEN.findall(text)) + " "
    return {s[i:i + 3] for i in range(len(s) - 2)}


def match_features(query, titles):
    """IDF считаем в текущей выдаче. Для TF используем частоты слов в заголовке."""
    q = normalize(query)
    tokens = TOKEN.findall(q)
    qw = set(tokens)
    qp = {x[:4] for x in qw}
    qn = {x for x in qw if x.isdigit()}
    q3 = trigrams(q)
    titles = [normalize(t) for t in titles]
    words = [Counter(TOKEN.findall(t)) for t in titles]
    freq = Counter(w for doc in words for w in doc)
    count = Counter(titles)
    n = len(titles)
    avg_len = max(1, sum(d.total() for d in words) / n)
    idf2 = {w: (1 + math.log((n + 1) / (freq[w] + 1))) ** 2 for w in freq.keys() | qw}
    bm_idf = {w: math.log((n + 1) / (freq[w] + .5)) for w in qw}
    qnorm = sum(idf2[x] for x in qw)
    out = []
    for t, doc in zip(titles, words):
        common = qw.intersection(doc)
        m = len(common)
        t3 = trigrams(t)
        hit = len(q3.intersection(t3))
        pos = t.find(q) if q else -1
        num = {x for x in doc if x.isdigit()}
        length = doc.total()
        norm = sum(idf2[w] * tf * tf for w, tf in doc.items())
        dot = sum(idf2[w] * doc[w] for w in common)
        k = 1.2 * (0.25 + 0.75 * length / avg_len)
        bm = sum(bm_idf[w] * doc[w] * 2.2 / (doc[w] + k) for w in common)
        out.append((
            len(q), len(t), pos >= 0, m, m / len(qw) if qw else np.nan,
            m / len(doc) if doc else np.nan,
            len(qp.intersection(w[:4] for w in doc)) / len(qw) if qw else np.nan,
            len(qn - num), len(qn & num), len(num - qn), bool(tokens and t.startswith(tokens[0])),
            pos, count[t] == 1, hit / max(1, len(q3)), hit / math.sqrt(max(1, len(q3) * len(t3))),
            dot / math.sqrt(max(1, norm * qnorm)), bm,
            sum(freq[w] - 1 for w in doc) / (max(1, n - 1) * max(1, len(doc))),
            len(t) / max(1, len(q)), bool(q and q == t), len(set(t)), "[скрыто]" in t,
        ))
    return out


def enrich(df):
    df["category"] = df.category.astype("int32")
    add_group_features(df)
    rows = []
    for group in df.groupby("search_id", sort=False).indices.values():
        sub = df.iloc[group]
        rows.extend(match_features(sub["query"].iat[0], sub.title))
    text = pd.DataFrame(np.asarray(rows, dtype="float32"), columns=BASIC_TEXT + EXTRA)
    df = pd.concat([df.drop(columns=["query", "title"]), text], axis=1)
    by = df.groupby("search_id", sort=False)
    for name in ("trigram_cos", "bm25", "tfidf_cos", "title_length", "user_price_dist",
                 "user_logcat_views_7d", "user_item_views_7d"):
        df[name + "_diff"] = df[name] - by[name].transform("mean")
    df["pctr_z"] = df.pctr_diff / df.pctr_std.replace(0, np.nan)
    df["price_frequency"] = df.groupby(["search_id", "price"], sort=False).price.transform("size").astype("float32")
    df["price_mod100"] = (df.price % 100 == 0).astype("float32")
    df["is_new"] = (df.item_age_days < 1).astype("float32")
    return df


def build(day, part):
    # Ранжируем только внутри одной выдачи. В train оставляем все строки
    # каждой выдачи с действием. Для test сохраняем и оцениваем все выдачи.
    DIR.mkdir(exist_ok=True, parents=True)
    file = DIR / f"{part}_{day}.parquet"
    source = CACHE / f"{part}.parquet"
    if file.exists() and file.stat().st_mtime >= source.stat().st_mtime:
        return file
    cols = ", ".join(f"{c}::float as {c}" for c in BASE)
    condition = ""
    if part == "train":
        cols += ", target::tinyint as target"
        condition = "and search_id in (select search_id from ads where day = $day and target > 0)"
    start = monotonic()
    with duckdb.connect(config={"threads": 2, "memory_limit": "750MB"}) as con:
        con.read_parquet(str(source)).create_view("ads")
        data = con.execute(f"""
            select search_id, item_id, coalesce(query, '') as query, coalesce(title, '') as title,
                   {cols}
            from ads where day = $day {condition}
            order by search_id, item_id
        """, {"day": day}).df()
        if data.empty or not data.search_id.is_monotonic_increasing:
            raise ValueError(f"Проверьте входные данные дня {day}")
        df = enrich(data)
        tmp = file.with_suffix(".tmp")
        con.from_df(df).write_parquet(str(tmp), compression="zstd")
        tmp.replace(file)
    print(f"{part} day {day}: {len(df):,} rows, {monotonic() - start:.1f}s", flush=True)
    return file


if __name__ == "__main__":
    for d in range(5):
        build(d, "train")
    for d in range(8, 13):
        build(d, "test")
