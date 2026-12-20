"""Запуск из корня проекта через python -m src.validate."""

import argparse
import gc
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from .features import ROOT, TAILS, read_day
from .metrics import NDCG10


def fit_predict(train, valid, device, iterations):
    # Вес 3 у контакта. Оптимизируем взвешенную классификацию,
    # а сравниваем порядок объявлений по NDCG, без калибровки вероятностей.
    y = train.target.to_numpy()
    cols = [c for c in train if c != "target"]
    pool = Pool(train[cols], label=(y > 0).astype("int8"), weight=np.where(y == 3, 3., 1.),
                cat_features=["category"], thread_count=4)
    params = dict(devices="0", gpu_ram_part=0.55, pinned_memory_size="128mb") if device == "GPU" else {}
    model = CatBoostClassifier(
        loss_function="Logloss", task_type=device, iterations=iterations, learning_rate=0.10,
        depth=7, l2_leaf_reg=4, one_hot_max_size=50, border_count=128, random_seed=42,
        allow_writing_files=False, verbose=False, thread_count=4, **params,
    )
    model.fit(pool)
    return model.predict(valid[cols], prediction_type="RawFormulaVal", thread_count=4)


def run(day, variants, device="GPU", iterations=220):
    started = time.monotonic()
    scores = {}
    valid = read_day(day, keys=True)
    metric = NDCG10(valid)
    scores["pctr"] = metric.per_search(valid.pctr)
    scores["seen_first"] = metric.per_search(
        valid.pctr.astype(float) + 2 * (valid.user_item_views_7d > 0)
    )
    print(f"День {day}, NDCG@10 по {len(metric.names)} выдачам", flush=True)
    print(pd.DataFrame(scores).mean().round(7), flush=True)
    for mode in ("base", "grouped", "text"):
        selected = [v for v in variants if ("base" if v == "clipped" else v) == mode]
        if not selected:
            continue
        options = dict(grouped=mode != "base", text=mode == "text")
        if mode != "base":
            other = read_day(day, keys=True, **options)
            assert valid[["search_id", "item_id"]].equals(other[["search_id", "item_id"]])
            valid = other
        # День непосредственно перед валидацией исключён из-за окна метки в 24 часа.
        train = pd.concat([read_day(d, **options) for d in range(day - 1)], ignore_index=True)
        for variant in sorted(selected, key=lambda x: x == "clipped"):
            if variant == "clipped":
                for col in TAILS:
                    cap = train[col].quantile(0.999)
                    train[col] = train[col].clip(upper=cap)
                    valid[col] = valid[col].clip(upper=cap)
            pred = fit_predict(train, valid, device, iterations)
            scores[variant] = metric.per_search(pred)
            print(f"{variant} {scores[variant].mean():.7f} ({time.monotonic()-started:.1f} с)", flush=True)
        del train
        gc.collect()
    return pd.DataFrame(scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["GPU", "CPU"], default="GPU")
    parser.add_argument("--days", nargs="+", type=int, choices=[3, 4], default=[4, 3])
    parser.add_argument("--iterations", type=int, default=220)
    parser.add_argument("--variants", nargs="+", choices=["base", "clipped", "grouped", "text"],
                        default=["base", "clipped", "grouped", "text"])
    parser.add_argument("--output", default="validation.csv")
    args = parser.parse_args()
    output = ROOT / "reports"
    output.mkdir(exist_ok=True)
    rows = []
    for day in args.days:
        result = run(day, args.variants, args.device, args.iterations)
        for name, values in result.items():
            delta = values - result.seen_first
            rows.append(dict(day=day, model=name, searches=len(result), ndcg10=values.mean(),
                             vs_seen=delta.mean(), paired_se=delta.sem(),
                             device=args.device, iterations=args.iterations))
        pd.DataFrame(rows).to_csv(output / args.output, float_format="%.9f", index=False)


if __name__ == "__main__":
    main()
