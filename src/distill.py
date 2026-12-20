"""Приближение векторов заголовков E5 по подсловам. Только первый день, без весов действий."""
from array import array
import os

import numpy as np
from scipy import sparse
from tokenizers import Tokenizer

from .encoder import MODEL, E5, texts_for_day


def counts(texts, tokenizer):
    ids, ptr = array("i"), array("i", [0])
    for start in range(0, len(texts), 4096):
        rows = tokenizer.encode_batch(texts[start:start + 4096], add_special_tokens=False)
        for row in rows:
            ids.extend(set(row.ids))
            ptr.append(len(ids))
    return sparse.csr_matrix((np.ones(len(ids), "f"), ids, ptr),
                             shape=(len(texts), tokenizer.get_vocab_size()))


def weighted(matrix, idf):
    scaled = matrix.multiply(idf).tocsr()
    length = np.sqrt(np.asarray(scaled.multiply(scaled).sum(axis=1)).ravel())
    return scaled.multiply((1 / np.maximum(length, 1e-6))[:, None]).tocsr()


def ridge(x, y, penalty=2., steps=12):
    """Решаем (X.T X + λI) W = X.T Y методом сопряжённых градиентов по столбцам."""
    residual = x.T @ y
    w = np.zeros_like(residual)
    diag = np.asarray(x.multiply(x).sum(axis=0)).T + penalty
    p = residual / diag
    norm = (p * residual).sum(axis=0)
    for _ in range(steps):
        ap = x.T @ (x @ p) + penalty * p
        alpha = norm / np.maximum((p * ap).sum(axis=0), 1e-20)
        w += p * alpha
        residual -= ap * alpha
        z = residual / diag
        new = (z * residual).sum(axis=0)
        p = z + p * (new / np.maximum(norm, 1e-20))
        norm = new
    return w


def learn(tokenizer):
    titles = texts_for_day("train", 0).t.unique().tolist()
    targets = np.load(E5 / "train_0.t.npy").astype("f")
    if len(targets) != len(titles) or not np.isfinite(targets).all():
        raise ValueError("Проверьте кеш учителя")
    targets -= targets.mean(axis=0)
    # Сохраняем 128 главных компонент центрированных векторов учителя.
    _, basis = np.linalg.eigh(targets.T @ targets)
    y = targets @ basis[:, -128:]
    del targets
    matrix = counts(titles, tokenizer)
    frequency = matrix.getnnz(axis=0)
    idf = np.where(frequency >= 3, 1 + np.log(len(titles)/(1+frequency)), 0).astype("f")
    x = weighted(matrix, idf)
    keep = idf != 0
    model = np.zeros((len(idf), y.shape[1]), "f")
    model[keep] = ridge(x[:, keep], y)
    print("Teacher titles", len(titles), "subwords", keep.sum(), flush=True)
    return model, idf


def compact(texts, tokenizer, model, idf):
    vec = weighted(counts(texts, tokenizer), idf) @ model
    return vec / np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-8)


def build_day(part, day, tokenizer, model, idf):
    from .relevance import build_relevance
    data = texts_for_day(part, day)
    base = E5 / f"{part}_{day}"
    for field in ("q", "t"):
        texts = data[field].unique().tolist()
        vec = compact(texts, tokenizer, model, idf)
        np.save(base.with_suffix(f".student_{field}.npy"), vec.astype("float16"))
    build_relevance(part, day, data)


def main():
    os.environ.setdefault("RAYON_NUM_THREADS", "2")
    tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.enable_truncation(max_length=48)
    model, idf = learn(tokenizer)
    for part, days in [("train", range(5)), ("test", range(8, 13))]:
        for day in days:
            build_day(part, day, tokenizer, model, idf)


if __name__ == "__main__":
    main()
