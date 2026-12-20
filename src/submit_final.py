"""Сборка последней версии с проверкой полного CSV и компактного top-10."""
import argparse
import gc
from pathlib import Path

import pandas as pd
import numpy as np
import lightgbm as lgb
from catboost import CatBoostClassifier

from .final_models import features, score, train_model
from .submission import KEYS, MODELS, OUTPUT, pack_and_verify, save_csv

ITERATIONS = 400
SEED = 17
MODEL = MODELS / "v3" / f"both_logloss_{ITERATIONS}_{SEED}.cbm"
RANK_STEPS = 200
RANK_MODEL = MODEL.parent / f"history_lambdarank_{RANK_STEPS}_{SEED}.txt"
RECIPE = [MODEL.stem, RANK_MODEL.stem]


def train_final():
    train = features(range(5))
    print("Final train", train.shape, flush=True)
    model = train_model(train, "logloss", ITERATIONS, SEED)
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(MODEL))
    print("Saved", MODEL.name, flush=True)
    del train, model
    gc.collect()
    train = features(range(5), mode="history")
    ranker = train_model(train, "lambdarank", RANK_STEPS, SEED)
    ranker.save_model(str(RANK_MODEL))
    print("Saved", RANK_MODEL.name, flush=True)


def final_scores():
    model = CatBoostClassifier().load_model(str(MODEL))
    ranker = lgb.Booster(model_file=str(RANK_MODEL))
    parts = []
    for day in range(8, 13):
        test = features([day], "test")
        part = test[KEYS].copy()
        part["new"] = score(model, test, "logloss", ITERATIONS)
        part["new"] += score(ranker, test, "lambdarank", RANK_STEPS)
        parts.append(part)
        print(f"Test {day}: {len(part)} rows", flush=True)
        del test
    return pd.concat(parts, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, default=OUTPUT / "v2" / "submission.csv")
    parser.add_argument("--output", type=Path, default=OUTPUT / "v3")
    parser.add_argument("--reuse-model", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    csv_path = args.output / "submission.csv"
    packed = args.output / "submission-top10.txt"
    if not args.previous.exists():
        raise FileNotFoundError(args.previous)
    if csv_path.exists() or packed.exists():
        raise FileExistsError("Укажите другой путь через --output")
    if not args.reuse_model:
        train_final()
        gc.collect()
    new = final_scores()
    prev = pd.read_csv(args.previous, dtype={k: str for k in KEYS}, float_precision="round_trip")
    blended = prev.merge(new, on=KEYS, how="outer", validate="one_to_one")
    blended["score"] = (blended.score + blended.pop("new")) / 3
    if not np.isfinite(blended.score).all():
        raise ValueError("Разные пары или отсутствуют прогнозы")
    del new, prev
    save_csv(blended, csv_path)
    del blended
    gc.collect()
    pack_and_verify(csv_path, packed)


if __name__ == "__main__":
    main()
