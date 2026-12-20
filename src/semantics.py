"""Локальные эмбеддинги из совместной встречаемости слов в заголовках."""
from array import array
from collections import Counter

import duckdb
import numpy as np
from scipy import sparse

from .candidates import DIR, TOKEN, build, normalize
from .features import CACHE

VECTORS = CACHE / "title_vectors.npz"


def terms(text):
    return {t[:5] if t.isalpha() else t for t in TOKEN.findall(normalize(text))}


def train_vectors(max_words=30000, dim=64):
    # Один и тот же словарь для всех экспериментов. Дни 0–1 доступны
    # в обоих фолдах. Не используем test, таргеты или тексты валидации.
    with duckdb.connect(config={"threads": 2, "memory_limit": "750MB"}) as con:
        con.read_parquet(str(CACHE / "train.parquet")).create_view("ads")
        q = "select distinct title from ads where day <= 1 and title is not null order by title"
        cursor = con.execute(q)
        freq = Counter()
        while batch := cursor.fetchmany(20000):
            for (title,) in batch:
                freq.update(terms(title))
        words = sorted(freq, key=lambda x: (-freq[x], x))[:max_words]
        vocab = {w: i for i, w in enumerate(words)}
        cursor = con.execute(q)
        ptr, indices = array("i", [0]), array("i")
        while batch := cursor.fetchmany(20000):
            for (title,) in batch:
                indices.extend(vocab[t] for t in terms(title) if t in vocab)
                ptr.append(len(indices))
    n = len(ptr) - 1
    counts = np.array([freq[w] for w in words], dtype=np.float32)
    matrix = sparse.csr_matrix((np.ones(len(indices), "f"), indices, ptr), shape=(n, len(words)))
    # Положительная взаимная информация подавляет частые слова.
    pairs = (matrix.T @ matrix).tocoo()
    pairs.data = np.maximum(0, np.log((pairs.data * n) / (counts[pairs.row] * counts[pairs.col])))
    pairs = pairs.tocsr()
    pairs.setdiag(0)
    pairs.eliminate_zeros()
    # Приближённое усечённое SVD разреженной матрицы через случайную проекцию.
    rng = np.random.default_rng(42)
    proj = rng.standard_normal((len(words), dim + 16), dtype=np.float32)
    for _ in range(3):
        proj, _ = np.linalg.qr(pairs @ proj)
    u, s, _ = np.linalg.svd(pairs @ proj, full_matrices=False)
    vectors = u[:, :dim] * np.sqrt(s[:dim])
    vectors /= np.maximum(1e-8, np.linalg.norm(vectors, axis=1, keepdims=True))
    np.savez(VECTORS, words=words, vectors=vectors, idf=1 + np.log(n / counts))
    print("SVD:", n, "titles,", len(words), "terms", flush=True)


def embed(texts, vocab, vectors, idf):
    indices, ptr = array("i"), array("i", [0])
    for text in texts:
        indices.extend(vocab[t] for t in terms(text) if t in vocab)
        ptr.append(len(indices))
    weights = sparse.csr_matrix((idf[indices], indices, ptr), shape=(len(texts), len(vocab)))
    norm = np.sqrt(np.asarray(weights.multiply(weights).sum(axis=1)).ravel())
    dense = weights @ vectors
    dense /= np.maximum(1e-8, np.linalg.norm(dense, axis=1, keepdims=True))
    return dense, weights, norm


def feature_file(part, day):
    return DIR / f"semantic_{part}_{day}.parquet"


def compute(part, day, vocab, vectors, idf):
    src = build(day, part)
    with duckdb.connect(config={"threads": 2, "memory_limit": "750MB"}) as con:
        con.read_parquet(str(src)).create_view("candidates")
        con.read_parquet(str(CACHE / f"{part}.parquet")).create_view("ads")
        data = con.execute("""
            select search_id, item_id, coalesce(query, '') as q, coalesce(title, '') as t
            from candidates inner join (select * from ads where day=?) using (search_id, item_id)
            order by search_id, item_id
        """, [day]).df()
        q, qw, qn = embed(data.pop("q"), vocab, vectors, idf)
        t, tw, tn = embed(data.pop("t"), vocab, vectors, idf)
        data["semantic_cos"] = np.einsum("ij,ij->i", q, t)
        data["global_cos"] = np.asarray(qw.multiply(tw).sum(axis=1)).ravel() / np.maximum(1e-8, tn * qn)
        data["title_idf_norm"] = tn
        data["query_idf_norm"] = qn
        group = data.groupby("search_id", sort=False)
        for col in ("semantic_cos", "global_cos", "title_idf_norm"):
            data[col + "_delta"] = data[col] - group[col].transform("mean")
        starts = np.flatnonzero(data.search_id.ne(data.search_id.shift()))
        centers = np.add.reduceat(t, starts, axis=0)
        centers /= np.maximum(1e-8, np.linalg.norm(centers, axis=1, keepdims=True))
        data["topic_cos"] = np.einsum("ij,ij->i", t, centers[group.ngroup().to_numpy()])
        con.from_df(data).write_parquet(str(feature_file(part, day)), compression="zstd")
    print(f"semantic {part} {day}: {len(data)}", flush=True)


def main():
    if not VECTORS.exists():
        train_vectors()
    with np.load(VECTORS) as f:
        vocab = {str(w): i for i, w in enumerate(f["words"])}
        vectors, idf = f["vectors"], f["idf"]
    for part, days in [("train", range(5)), ("test", range(8, 13))]:
        for day in days:
            compute(part, day, vocab, vectors, idf)


if __name__ == "__main__":
    main()
