"""Парное сравнение с первой отправкой на общих выдачах валидации."""
import numpy as np
import pandas as pd

from .round2 import FOLDER, REPORTS, first_scores, load, NDCG10

SEEDS = (17, 41, 83)
REPEATS = {f"full_logloss_6_280_{s}": 1 / len(SEEDS) for s in SEEDS}
COMBOS = {
    "repeats": REPEATS,
    "v2": {"v1": .5, **{model: w / 2 for model, w in REPEATS.items()}},
}

def evaluate(day, variants, combos=None):
    v = load([day])[["search_id", "item_id", "target", "user_item_views_7d", "user_history_present"]]
    metric = NDCG10(v)
    ref = first_scores(v, day)
    base = metric.per_search(ref)
    groups = v.groupby("search_id", sort=False)
    contacts = groups.target.max().reindex(metric.names).eq(3)
    known = groups.user_item_views_7d.max().reindex(metric.names).gt(0)
    history = groups.user_history_present.max().reindex(metric.names).eq(1)
    rows = []

    def record(name, score):
        values = metric.per_search(score)
        delta = values - base
        rows.append(dict(day=day, model=name, ndcg10=values.mean(), searches=len(values),
                         delta=delta.mean(), paired_se=delta.sem(),
                         contact=values[contacts].mean(), contact_n=contacts.sum(),
                         no_history=values[~history].mean(), no_history_n=(~history).sum(),
                         unseen=values[~known].mean(), unseen_n=(~known).sum()))

    def get(name):
        return ref if name == "v1" else np.load(FOLDER / f"{name}_{day}.npy")

    record("v1", ref)
    for name in sorted(variants):
        scores = get(name)
        record(name, scores)
        record("mix_" + name, scores + ref)
    for name, members in (combos or {}).items():
        record(name, sum(weight * get(member) for member, weight in members.items()))
    return pd.DataFrame(rows)


def available(day):
    return {f.stem[:-2] for f in FOLDER.glob(f"*_{day}.npy")}


def comparison(combos=None):
    variants = available(3) & available(4)
    report = pd.concat([evaluate(d, variants, combos) for d in [3, 4]], ignore_index=True)
    table = report.pivot(index="model", columns="day", values="ndcg10")
    weights = report.groupby("day").searches.first()
    table["overall"] = table.dot(weights) / weights.sum()
    table["delta"] = table.overall - table.loc["v1", "overall"]
    table["min_delta"] = table[[3, 4]].sub(table.loc["v1", [3, 4]]).min(axis=1)
    print(table.sort_values("overall", ascending=False).round(7).to_string())
    return report


if __name__ == "__main__":
    comparison(COMBOS).to_csv(REPORTS / "round2.csv", index=False, float_format="%.9f")
