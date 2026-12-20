"""NDCG@10 из задания. Один вес на каждую выдачу с действием."""

import numpy as np
import pandas as pd


class NDCG10:
    """Сохраняет идеальные DCG для повторной оценки на одних и тех же строках."""

    def __init__(self, frame):
        keys = frame[["search_id", "item_id"]].astype("string")
        if keys.isna().any().any() or keys.duplicated().any():
            raise ValueError("Нужны уникальные пары с непустыми идентификаторами")
        if not frame.target.isin([0, 1, 3]).all():
            raise ValueError("Неизвестный target")

        # Сначала сортируем по строковым ключам. Стабильная сортировка по скору
        # оставит меньший item_id первым при равенстве прогнозов.
        order = keys.reset_index(drop=True).sort_values(["search_id", "item_id"]).index.to_numpy()
        group, names = pd.factorize(keys.search_id.iloc[order])
        gains = frame.target.to_numpy(dtype=float)[order]
        active = np.bincount(group, weights=gains) > 0
        if not active.any():
            raise ValueError("Нет выдач с действием")
        keep = active[group]
        self.names = names[active]
        self.n = len(frame)
        self.order = order[keep]
        self.gains = gains[keep]
        sizes = np.bincount(group)[active]
        self.group = np.repeat(np.arange(len(sizes)), sizes)
        self.starts = np.cumsum(sizes) - sizes
        position = np.arange(len(self.group)) - self.starts[self.group] + 1
        self.discount = np.where(position <= 10, 1 / np.log2(position + 1), 0)
        self.idcg = self._dcg(self.gains)

    def _dcg(self, score):
        ranked = np.lexsort((-score, self.group))
        return np.add.reduceat(self.gains[ranked] * self.discount, self.starts)

    def per_search(self, scores):
        scores = np.asarray(scores, dtype=float)
        if scores.shape != (self.n,) or not np.isfinite(scores).all():
            raise ValueError("Для каждого показа нужен конечный скор")
        return pd.Series(self._dcg(scores[self.order]) / self.idcg, index=self.names)

    def __call__(self, scores):
        return self.per_search(scores).mean()
