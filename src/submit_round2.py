"""Сборка второй версии. Файлы первой версии используются только для чтения."""
import argparse
import gc
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from .compare import standardized
from .round2 import dataset, fit, predict
from .round2_report import SEEDS
from .submission import KEYS, MODELS, OUTPUT, pack_and_verify, save_csv

V2_MODELS = MODELS / "v2"


def model_file(seed):
    return V2_MODELS / f"full_logloss_6_280_{seed}.cbm"


def train_all(device="GPU"):
    V2_MODELS.mkdir(parents=True, exist_ok=True)
    train = dataset(range(5), mode="full")
    print(f"v2 train {train.shape}", flush=True)
    for seed in SEEDS:
        model = fit(train, "logloss", 280, seed=seed, depth=6, device=device)
        model.save_model(str(model_file(seed)))
        print("saved", model_file(seed).name, flush=True)
        del model
        gc.collect()


def scores():
    models = [CatBoostClassifier().load_model(str(model_file(seed))) for seed in SEEDS]
    parts = []
    for day in range(8, 13):
        test = dataset([day], "test", "full")
        pred = [standardized(predict(model, test), test.search_id) for model in models]
        part = test[KEYS].copy()
        part["new"] = np.mean(pred, axis=0)
        print(f"v2 test {day}: {len(part)} rows", flush=True)
        parts.append(part)
        del test
    return pd.concat(parts, ignore_index=True)


def combine(new, previous):
    # В первой версии компоненты стандартизованы до усреднения.
    # Повторная стандартизация итогового score изменила бы веса моделей.
    result = previous.merge(new, on=KEYS, how="outer", validate="one_to_one", sort=False)
    result["score"] = (result.score + result.pop("new")) * .5
    if not np.isfinite(result.score).all():
        raise ValueError("Разные пары или отсутствуют прогнозы")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, default=OUTPUT / "submission.csv")
    parser.add_argument("--output", type=Path, default=OUTPUT / "v2")
    parser.add_argument("--reuse-models", action="store_true")
    parser.add_argument("--device", choices=["GPU", "CPU"], default="GPU")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    csv_path = args.output / "submission.csv"
    packed = args.output / "submission-top10.txt"
    if not args.previous.exists():
        raise FileNotFoundError(args.previous)
    if csv_path.exists() or packed.exists():
        raise FileExistsError("Укажите другую папку с помощью --output")
    if not args.reuse_models:
        train_all(args.device)
        gc.collect()
    new = scores()
    previous = pd.read_csv(args.previous, dtype={k: str for k in KEYS}, float_precision="round_trip")
    result = combine(new, previous)
    del previous, new
    save_csv(result, csv_path)
    del result
    gc.collect()
    pack_and_verify(csv_path, packed)


if __name__ == "__main__":
    main()
