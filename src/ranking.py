"""Сравнение моделей на одинаковых выдачах, сохранение прогнозов для ансамбля."""
import argparse
import gc
import time

import duckdb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker, Pool

from .candidates import BASIC_TEXT, build
from .features import CACHE, ROOT
from .metrics import NDCG10
from .semantics import feature_file

KEYS = ["search_id", "item_id"]
REPORTS = ROOT / "reports"
PRED = CACHE / "predictions"
METHODS = ["basic", "extended", "softmax", "yeti", "semantic", "semantic_yeti"]
STEPS = (100, 220, 400)


def load(days, part="train", semantic=False):
    paths = [str(build(day, part)) for day in days]
    with duckdb.connect(config={"threads": 2, "memory_limit": "750MB"}) as con:
        df = con.read_parquet(paths).df()
        if semantic:
            sem = con.read_parquet([str(feature_file(part, d)) for d in days]).df()
            if not df[KEYS].equals(sem[KEYS]):
                raise ValueError("Ключи семантических признаков не совпадают с кандидатами")
            for col in sem.columns.difference(KEYS):
                df[col] = sem[col]
    # Соседние строки одной выдачи должны образовывать непрерывный блок.
    if df.search_id.ne(df.search_id.shift()).sum() != df.search_id.nunique():
        raise ValueError("Разрыв группы в кеше")
    return df


def ideal_dcg(groups, target):
    """IDCG для меток 0/1/3 через количество контактов и всех действий."""
    prefix = np.r_[0, np.cumsum(1 / np.log2(np.arange(2, 12)))]
    pos = np.bincount(groups[target > 0], minlength=groups.max()+1)
    contacts = np.bincount(groups[target == 3], minlength=len(pos))
    return prefix[pos.clip(max=10)] + 2 * prefix[contacts.clip(max=10)]


def columns(df, method):
    names = [c for c in df.columns if c not in KEYS + ["target"]]
    if method == "basic":
        return names[:names.index(BASIC_TEXT[-1]) + 1]
    if not method.startswith("semantic"):
        return names[:names.index("is_new") + 1]
    if "semantic_cos" not in names:
        raise ValueError("Сначала запустите python -m src.semantics")
    return names


def train_model(train, method, iterations, seed, device="GPU"):
    cols = columns(train, method)
    params = dict(iterations=iterations, depth=7, learning_rate=0.1, l2_leaf_reg=4,
                  one_hot_max_size=50, border_count=128, random_seed=seed, verbose=False,
                  allow_writing_files=False, task_type=device, thread_count=4)
    if device == "GPU":
        params.update(devices="0", gpu_ram_part=.55, pinned_memory_size="128mb")
    y = train.target.to_numpy()
    groups = pd.factorize(train.search_id)[0]
    group_idcg = ideal_dcg(groups, y)
    if not (group_idcg > 0).all():
        raise ValueError("Есть выдачи без действий")
    options = dict(cat_features=["category"], thread_count=4)
    if method in ("basic", "extended", "semantic"):
        model = CatBoostClassifier(loss_function="Logloss", **params)
        options.update(label=(y > 0).astype("int8"), weight=np.maximum(y, 1).astype(float))
    elif method in ("softmax", "yeti", "semantic_yeti"):
        # QuerySoftMax линейно взвешивает log-softmax по метке. Нормируем вклад
        # каждой группы на идеальный DCG. Для YetiRank сохраняем исходные веса.
        loss = "QuerySoftMax" if method == "softmax" else "YetiRank"
        model = CatBoostRanker(loss_function=loss, **params)
        options.update(group_id=groups, label=y / group_idcg[groups] if method == "softmax" else y)
    else:
        raise ValueError(method)
    model.fit(Pool(train[cols], **options))
    return model


def predict(model, data, step=0):
    options = dict(prediction_type="RawFormulaVal") if isinstance(model, CatBoostClassifier) else {}
    return model.predict(data[model.feature_names_], ntree_end=step, thread_count=4, **options)


def validate(day, methods, seed, device):
    start = time.monotonic()
    semantic = any(m.startswith("semantic") for m in methods)
    train = load(range(day - 1), semantic=semantic)
    valid = load([day], semantic=semantic)
    metric = NDCG10(valid)
    print(f"day {day}, train={len(train)}, validation={len(valid)}", flush=True)
    for method in methods:
        model = train_model(train, method, max(STEPS), seed, device)
        for step in STEPS:
            pred = predict(model, valid, step)
            np.save(PRED / f"{method}_{step}_{seed}_{day}.npy", pred)
            print(f"{method} {step}: {metric(pred):.7f} ({time.monotonic()-start:.1f}s)", flush=True)
        del model
        gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--days", nargs="+", type=int, choices=[3, 4], default=[4, 3])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["GPU", "CPU"], default="GPU")
    args = parser.parse_args()
    PRED.mkdir(exist_ok=True, parents=True)
    for day in args.days:
        validate(day, args.methods, args.seed, args.device)


if __name__ == "__main__":
    main()
