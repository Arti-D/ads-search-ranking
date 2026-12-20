"""Сравнение прогнозов на одних и тех же выдачах, включая срез с контактами."""
import numpy as np
import pandas as pd

from .metrics import NDCG10
from .ranking import METHODS, STEPS, PRED, REPORTS, load


def standardized(scores, ids):
    """Масштабы логитов разных моделей приводим к одному внутри выдачи."""
    s = pd.Series(np.asarray(scores))
    group = s.groupby(np.asarray(ids), sort=False)
    sigma = group.transform("std").fillna(0)
    return ((s - group.transform("mean")) / sigma.clip(lower=1e-8)).to_numpy()


def compare_day(day):
    valid = load([day])
    metric = NDCG10(valid)
    groups = valid.groupby("search_id", sort=False)
    contact = groups.target.max().reindex(metric.names).eq(3)
    seen = groups.user_item_views_7d.max().reindex(metric.names).gt(0)
    raw = {"pctr": valid.pctr.to_numpy()}
    for method in METHODS:
        for step in STEPS:
            name = f"{method}_{step}"
            path = PRED / f"{name}_42_{day}.npy"
            if path.exists():
                raw[name] = np.load(path)
    blends = {
        "blend": ["extended_100", "yeti_400"],
        "blend_semantic": ["semantic_100", "semantic_yeti_400"],
        "blend_four": ["extended_100", "yeti_400", "semantic_100", "semantic_yeti_400"],
        "blend_three": ["semantic_100", "semantic_yeti_400", "softmax_220"],
    }
    for name, members in blends.items():
        if all(m in raw for m in members):
            raw[name] = np.mean([standardized(raw[m], valid.search_id) for m in members], axis=0)
    rows = []
    baseline = metric.per_search(raw["basic_100"])
    for name, score in raw.items():
        result = metric.per_search(score)
        diff = result - baseline
        rows.append(dict(day=day, model=name, searches=len(result), ndcg10=result.mean(),
                         delta_basic100=diff.mean(), paired_se=diff.sem(),
                         contact_searches=contact.sum(), ndcg_contact=result[contact].mean(),
                         unseen_searches=(~seen).sum(), ndcg_unseen=result[~seen].mean()))
    return pd.DataFrame(rows)


def main():
    report = pd.concat([compare_day(d) for d in (3, 4)], ignore_index=True)
    table = report.pivot(index="model", columns="day", values="ndcg10")
    weights = report.groupby("day").searches.first()
    table["overall"] = table.dot(weights) / weights.sum()
    print(table.sort_values("overall", ascending=False).round(7))
    REPORTS.mkdir(exist_ok=True, parents=True)
    report.to_csv(REPORTS / "ranking.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
