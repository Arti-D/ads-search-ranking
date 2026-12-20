"""Вторая серия экспериментов на тех же двух временных разбиениях."""
import argparse
import gc
import time
from itertools import product

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker, Pool

from .compare import standardized
from .metrics import NDCG10
from .ranking import KEYS, PRED, REPORTS, ideal_dcg, load, predict

FOLDER = PRED / "round2"
# Обе функции с явным top=10 запускаются на CPU.
LOSSES = {
    "ndcg": "YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition;permutations=5",
    "lambda": "LambdaMart:metric=NDCG;top=10;type=Base",
}
FIRST = ["extended_100", "yeti_400", "semantic_100", "semantic_yeti_400"]


def first_scores(frame, day):
    return np.mean([standardized(np.load(PRED / f"{m}_42_{day}.npy"), frame.search_id)
                    for m in FIRST], axis=0)


def classifier_params(iterations, seed, depth):
    return dict(iterations=iterations, learning_rate=.09, depth=depth, l2_leaf_reg=6,
                random_seed=seed, verbose=False, allow_writing_files=False, thread_count=5,
                one_hot_max_size=50, border_count=96)


def fit(train, loss, iterations, seed=17, depth=6, device="GPU"):
    y = train.target.to_numpy()
    ids = pd.factorize(train.search_id)[0]
    cols = [c for c in train if c not in KEYS + ["target"]]
    params = classifier_params(iterations, seed, depth)
    options = dict(cat_features=["category"], thread_count=4)
    if loss in LOSSES:
        model = CatBoostRanker(loss_function=LOSSES[loss], eval_metric="NDCG:top=10;type=Base", **params)
        options.update(label=y, group_id=ids)
    else:
        if device == "GPU":
            params.update(task_type="GPU", gpu_ram_part=.52, devices="0", pinned_memory_size="128mb")
        else:
            params.update(task_type="CPU", thread_count=2, rsm=.55)
        if loss == "yeti":
            model = CatBoostRanker(loss_function="YetiRank", **params)
            options.update(label=y, group_id=ids)
        elif loss in ("logloss", "weighted"):
            model = CatBoostClassifier(loss_function="Logloss", **params)
            weights = np.maximum(1, y).astype(float)
            if loss == "weighted":
                weights /= ideal_dcg(ids, y)[ids]
                weights /= weights.mean()
            options.update(label=(y > 0).astype("int8"), weight=weights)
        else:
            raise ValueError(loss)
    # Массивы столбцов уже лежат в памяти, не копируем всю матрицу для Pool.
    features = pd.DataFrame({c: train[c].to_numpy() for c in cols}, copy=False)
    model.fit(Pool(features, **options))
    return model


def dataset(days, part="train", mode="base"):
    data = load(days, part, semantic=True)
    if mode != "base":
        from .signals import extend
        extend(data, days, part, mode)
    return data


def run(day, mode, losses, seeds, depth):
    start = time.monotonic()
    train = dataset(range(day-1), mode=mode)
    valid = dataset([day], mode=mode)
    metric = NDCG10(valid)
    old = first_scores(valid, day)
    print(f"day {day} reference {metric(old):.7f}", flush=True)
    for seed, loss in product(seeds, losses):
        steps = (80, 160, 280) if loss != "yeti" else (250, 450, 650)
        model = fit(train, loss, max(steps), seed, depth)
        for step in steps:
            score = standardized(predict(model, valid, step), valid.search_id)
            name = f"{mode}_{loss}_{depth}_{step}_{seed}"
            np.save(FOLDER / f"{name}_{day}.npy", score)
            print(f"{day} {name}  solo {metric(score):.7f}  mix {metric(old+score):.7f}  "
                  f"{time.monotonic()-start:.1f}s", flush=True)
        del model
        gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--losses", nargs="+", default=["ndcg", "lambda"])
    parser.add_argument("--days", nargs="+", type=int, default=[4, 3])
    parser.add_argument("--mode", default="base")
    parser.add_argument("--seed", type=int, nargs="+", default=[17])
    parser.add_argument("--depth", type=int, default=6)
    args = parser.parse_args()
    FOLDER.mkdir(exist_ok=True, parents=True)
    for day in args.days:
        run(day, args.mode, args.losses, args.seed, args.depth)
