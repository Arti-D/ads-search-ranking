"""Сопоставление запроса с названием, кластер цен и относительные признаки."""
import argparse
import re
from collections import Counter
from functools import lru_cache
from time import monotonic

import duckdb
import numpy as np
import pandas as pd
from rapidfuzz import fuzz

from .candidates import DIR, TOKEN, build, normalize
from .features import CACHE

# Транслитерация плюс частые варианты написания марок. Исходный текст остаётся
# отдельным источником признаков. Числа не исправляем как опечатки.
TRANSLIT = str.maketrans(dict(zip("абвгдежзийклмнопрстуфхцчшщъыьэюя",
    "a b v g d e zh z i i k l m n o p r s t u f h ts ch sh sch _ y _ e yu ya".split())))
ALIASES = {
    "айфон": "iphone", "айфона": "iphone", "айпад": "ipad", "эпл": "apple", "макбук": "macbook",
    "самсунг": "samsung", "сяоми": "xiaomi", "ксиаоми": "xiaomi", "хуавей": "huawei",
    "хонор": "honor", "сони": "sony", "иксбокс": "xbox", "плейстейшен": "playstation",
    "тойота": "toyota", "тойоты": "toyota", "киа": "kia", "ауди": "audi", "бмв": "bmw",
    "мерседес": "mercedes", "форд": "ford", "ниссан": "nissan", "хендай": "hyundai",
    "хундай": "hyundai", "мазда": "mazda", "рено": "renault", "шкода": "skoda",
    "фольксваген": "volkswagen", "лада": "lada", "шевроле": "chevrolet",
    "найк": "nike", "адидас": "adidas", "рибок": "reebok", "гб": "gb", "тб": "tb",
    "плюс": "plus", "про": "pro", "макс": "max", "ультра": "ultra",
}
TEXT = ["fuzzy", "partial", "token_sort", "word_best", "weakest_word", "first_word",
        "last_word", "latin_match", "compact_hit", "number_fraction", "token_count",
        "digits_title", "punctuation", "capitals", "first_number_hit", "same_title",
        "peer_words", "peer_price", "peer_price_distance", "age_gap_sec", "age_neighbors",
        "age_density", "price_density", "price_end", "zero_tail", "similar_price_gap"]


@lru_cache(maxsize=60000)
def canonical(token):
    return ALIASES.get(token) or token.translate(TRANSLIT).replace("_", "")


def text_features(query, titles, prices, ages):
    words = TOKEN.findall(normalize(query))
    q = " ".join(words)
    cq = "".join(map(canonical, words))
    nums = [w for w in words if w.isdigit()]
    tokens = [TOKEN.findall(normalize(t)) for t in titles]
    docs = [" ".join(ts) for ts in tokens]
    same = Counter(docs)
    freq = Counter(w for ts in tokens for w in set(ts))
    n = len(titles)
    lp = np.log1p(prices.astype(float))
    # Плотность цен и расстояние до ближайшей публикации внутри выдачи.
    price_dist = np.abs(lp[:, None] - lp)
    age_dist = np.abs(ages[:, None] - ages) * 86400.
    np.fill_diagonal(age_dist, np.inf)
    np.fill_diagonal(price_dist, np.inf)
    nearest = np.min(age_dist, axis=1) if n > 1 else [np.nan]
    age_minute = (age_dist < 60).sum(axis=1)
    age_day = (age_dist < 86400).sum(axis=1)
    price_band = (price_dist < .1).sum(axis=1)
    price_min = np.min(price_dist, axis=1) if n > 1 else [np.nan]
    out = []
    for i, (ts, doc, raw) in enumerate(zip(tokens, docs, titles)):
        best = [int(w in ts) * 100 if w.isdigit() or len(w) < 3 else
                max((fuzz.ratio(w, t) for t in ts), default=0) for w in words] or [0]
        ct = "".join(map(canonical, ts))
        support = sum(freq[w]-1 for w in set(ts)) / (max(1, n-1) * max(1, len(set(ts))))
        same_idx = [j for j, t in enumerate(docs) if t == doc and j != i]
        diff = lp[i] - np.median(lp[same_idx]) if same_idx else np.nan
        p = int(prices[i])
        out.append((fuzz.ratio(q, doc), fuzz.partial_ratio(q, doc), fuzz.token_sort_ratio(q, doc),
                    sum(best)/len(best), min(best), best[0], best[-1], fuzz.partial_ratio(cq, ct),
                    bool(cq and cq in ct), sum(x in ts for x in nums)/max(1, len(nums)), len(ts),
                    sum(t.isdigit() for t in ts), len(re.findall(r"[^\w\s]", raw)),
                    sum(c.isupper() for c in raw)/max(1, len(raw)), bool(nums and nums[0] in ts),
                    same[doc], support, diff, abs(diff), nearest[i], age_minute[i], age_day[i],
                    price_band[i], p % 10, len(str(p)) - len(str(p).rstrip("0")), price_min[i]))
    return out


def path(part, day):
    return DIR / f"signals_{part}_{day}.parquet"


def build_signals(part, day):
    start = monotonic()
    with duckdb.connect(config={"threads": 2, "memory_limit": "500MB"}) as con:
        con.read_parquet(str(build(day, part))).create_view("candidates")
        con.read_parquet(str(CACHE / f"{part}.parquet")).create_view("ads")
        data = con.execute("""
            select search_id, item_id, coalesce(query, '') as q, coalesce(title, '') as t,
                   ads.price, ads.item_age_days
            from candidates inner join (select * from ads where day=?) ads using (search_id, item_id)
            order by search_id, item_id
        """, [day]).df()
        ids = data.search_id.to_numpy()
        edges = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1])+1, len(ids)]
        q, t = data.q.to_numpy(), data.t.to_numpy()
        prices, ages = data.price.to_numpy(), data.item_age_days.to_numpy()
        values = np.empty((len(data), len(TEXT)), "f")
        for a, b in zip(edges, edges[1:]):
            values[a:b] = text_features(q[a], t[a:b], prices[a:b], ages[a:b])
        result = pd.concat([data[["search_id", "item_id"]], pd.DataFrame(values, columns=TEXT)], axis=1)
        tmp = path(part, day).with_suffix(".tmp")
        con.from_df(result).write_parquet(str(tmp), compression="zstd")
        tmp.replace(path(part, day))
    print(part, day, len(data), round(monotonic()-start, 1), flush=True)


def extend(df, days, part, mode):
    if mode not in ("fuzzy", "context", "full", "robust"):
        raise ValueError(mode)
    with duckdb.connect(config={"threads": 2, "memory_limit": "500MB"}) as con:
        extra = con.read_parquet([str(path(part, day)) for day in days]).df()
    if not df.search_id.equals(extra.search_id) or not df.item_id.equals(extra.item_id):
        raise ValueError("Разный порядок кандидатов")
    for col in TEXT[:15] if mode == "fuzzy" else TEXT:
        df[col] = extra[col]
    if mode == "fuzzy":
        return
    by = df.groupby("search_id", sort=False)
    for col in ["word_best", "fuzzy", "latin_match", "peer_words", "price_log_gap", "user_price_dist",
                "title_length", "bm25", "trigram_cos", "semantic_cos", "global_cos", "topic_cos", "user_logcat_view_share_7d"]:
        s = by[col]
        df[col + "_relative"] = ((df[col] - s.transform("mean")) / s.transform("std").replace(0, np.nan)).fillna(0)
    df["pctr_median_gap"] = df.pctr - by.pctr.transform("median")
    df["pctr_min_gap"] = df.pctr - by.pctr.transform("min")
    df["pctr_span"] = by.pctr.transform("max") - by.pctr.transform("min")
    df["price_scatter"] = by.price_log_gap.transform("std")
    df["typical_user_gap"] = by.user_price_dist.transform("median")
    df["min_user_gap"] = df.user_price_dist - by.user_price_dist.transform("min")
    df["user_price_rank"] = by.user_price_dist.rank(pct=True).astype("float32")
    df["view_fraction"] = df.user_item_views_7d / (df.user_logcat_views_7d + 1)
    if mode == "robust":
        df.drop(columns=["user_views_7d", "user_logcat_views_7d", "user_logcat_views_7d_diff",
                         "user_logcat_hours_since_view", "user_item_hours_since_view", "view_fraction"], inplace=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", default="train", choices=["train", "test"])
    args = parser.parse_args()
    for d in (range(5) if args.part == "train" else range(8, 13)):
        build_signals(args.part, d)
