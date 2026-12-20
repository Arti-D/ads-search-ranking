"""Последняя итерация. Разбиения и метрика совпадают с первыми двумя версиями."""
import argparse
import gc
import time

import duckdb
import numpy as np
import pandas as pd

from .round2 import FOLDER, dataset, first_scores, fit, predict
from .round2_report import SEEDS
from .ranking import KEYS, PRED, REPORTS
from .compare import standardized
from .history import history_path
from .relevance import feature_path
from .metrics import NDCG10


V3 = PRED / "v3"


def reference(frame, day):
    first = first_scores(frame, day)
    second = np.mean([np.load(FOLDER / f"full_logloss_6_280_{s}_{day}.npy") for s in SEEDS], axis=0)
    return (first + second) / 2


def features(days, part="train", mode="both"):
    days = list(days)
    df = dataset(days, part, "full")
    blocks = []
    if mode in ("history", "both"):
        blocks.append(history_path)
    if mode in ("e5", "both"):
        blocks.append(feature_path)
    with duckdb.connect(config={"threads": 2, "memory_limit": "500MB"}) as con:
        for path in blocks:
            extra = con.read_parquet([str(path(part, d)) for d in days]).df()
            if not df[KEYS].equals(extra[KEYS]):
                raise ValueError(f"Разные кандидаты в {path.__name__}")
            for name in extra.columns.difference(KEYS):
                df[name] = extra[name]
    return df


def train_lightgbm(df, objective, iterations, seed):
    import lightgbm as lgb

    cols = [c for c in df.columns if c not in KEYS + ["target"]]
    groups = df.groupby("search_id", sort=False).size().to_numpy()
    x = pd.DataFrame({c: df[c].to_numpy() for c in cols}, copy=False)
    y = df.target.to_numpy()
    if objective == "rank_xendcg":
        # Для экспоненциального gain преобразуем 3 в 2, тогда 2**2-1 = 3.
        y = np.minimum(y, 2)
    train = lgb.Dataset(x, label=y, group=groups, categorical_feature=["category"])
    params = dict(objective=objective, metric="None", label_gain=[0, 1, 2, 3],
                  learning_rate=.055, num_leaves=19, max_depth=6, min_data_in_leaf=250,
                  lambda_l2=10, feature_fraction=.8, max_bin=48, num_threads=2,
                  force_col_wise=True, verbosity=-1, seed=seed)
    if objective == "lambdarank":
        params["lambdarank_truncation_level"] = 13
    return lgb.train(params, train, num_boost_round=iterations)


def score(model, df, kind, step):
    if kind in ("logloss", "yeti"):
        raw = predict(model, df, step)
    else:
        raw = model.predict(df[model.feature_name()], num_iteration=step, num_threads=2)
    return standardized(raw, df.search_id)


def train_model(train, kind, steps, seed):
    if kind in ("logloss", "yeti"):
        return fit(train, kind, steps, seed, depth=6, device="CPU")
    return train_lightgbm(train, kind, steps, seed)


def validate(day, mode, kinds, seeds):
    start = time.monotonic()
    valid = features([day], mode=mode)
    ref = reference(valid, day)
    metric = NDCG10(valid)
    print(f"day {day} V2 {metric(ref):.7f}", flush=True)
    train = features(range(day - 1), mode=mode)
    for kind in kinds:
        for seed in seeds:
            steps = (100, 200, 320) if kind != "yeti" else (300, 500)
            if kind == "logloss":
                steps = (160, 280, 400)
            model = train_model(train, kind, max(steps), seed)
            for step in steps:
                new = score(model, valid, kind, step)
                label = f"{mode}_{kind}_{step}_{seed}"
                np.save(V3 / f"{label}_{day}.npy", new)
                print(f"{day} {label}: {metric(new):.7f}, blend {metric(ref+new):.7f}, "
                      f"{time.monotonic()-start:.1f}s", flush=True)
            del model
            gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["base", "history", "e5", "both"], default="both")
    parser.add_argument("--kinds", nargs="+", choices=["lambdarank","rank_xendcg","logloss","yeti"],
                        default=["logloss"])
    parser.add_argument("--days", nargs="+", type=int, default=[3, 4], choices=[3, 4])
    parser.add_argument("--seeds", nargs="+", type=int, default=[17])
    args = parser.parse_args()
    V3.mkdir(exist_ok=True, parents=True)
    for day in args.days:
        validate(day, args.mode, args.kinds, args.seeds)
