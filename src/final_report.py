"""Парные разности NDCG и сравнение со второй версией."""
import numpy as np
import pandas as pd

from .final_models import V3, REPORTS, reference
from .submit_final import RECIPE
from .ranking import load
from .metrics import NDCG10


def names(day):
    return {f.stem[:-2] for f in V3.glob(f"*_{day}.npy")}


def evaluate(day, variants, recipe=None):
    v = load([day])
    ref = reference(v, day)
    metric = NDCG10(v)
    old = metric.per_search(ref)
    groups = v.groupby("search_id", sort=False)
    contacts = groups.target.max().reindex(metric.names).eq(3)
    unseen = ~groups.user_item_views_7d.max().reindex(metric.names).gt(0)
    rows = []

    def record(label, scores):
        values = metric.per_search(scores)
        delta = values - old
        rows.append(dict(day=day, model=label, searches=len(old), ndcg10=values.mean(),
                         delta=delta.mean(), paired_se=delta.sem(),
                         contact=values[contacts].mean(), contact_n=contacts.sum(),
                         unseen=values[unseen].mean(), unseen_n=unseen.sum()))

    record("v2", ref)
    for name in sorted(variants):
        scores = np.load(V3 / f"{name}_{day}.npy")
        record(name, scores)
        record("mix_" + name, scores + ref)
    if recipe:
        average = np.mean([np.load(V3 / f"{m}_{day}.npy") for m in recipe], axis=0)
        record("new_models", average)
        record("v3", (average * len(recipe) + ref) / (len(recipe) + 1))
    return pd.DataFrame(rows)


def compare(recipe=None):
    common = names(3) & names(4)
    df = pd.concat([evaluate(day, common, recipe) for day in [3, 4]], ignore_index=True)
    table = df.pivot(index="model", columns="day", values="ndcg10")
    weights = df.groupby("day").searches.first()
    table["overall"] = table.dot(weights) / weights.sum()
    table["delta"] = table.overall - table.loc["v2", "overall"]
    print(table.sort_values("overall", ascending=False).round(7))
    df.to_csv(REPORTS / "final.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    compare(RECIPE)
