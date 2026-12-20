"""Обучение на всех доступных днях, прогноз и проверка официального формата."""
import argparse
import base64
import gc
import subprocess
import sys
import zlib
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker

from .compare import standardized
from .features import ROOT
from .ranking import KEYS, load, predict, train_model

RAW = ROOT / "data" / "all_data"
MODELS = ROOT / "models"
OUTPUT = ROOT / "submissions"
ENSEMBLES = {
    "blend": [("extended", 100), ("yeti", 400)],
    "blend_semantic": [("semantic", 100), ("semantic_yeti", 400)],
    "blend_four": [("extended", 100), ("yeti", 400), ("semantic", 100), ("semantic_yeti", 400)],
    "blend_three": [("semantic", 100), ("semantic_yeti", 400), ("softmax", 220)],
}


def fit(members, device):
    semantic = any(name.startswith("semantic") for name, _ in members)
    train = load(range(5), semantic=semantic)
    print(f"Training: {len(train):,} rows, {train.search_id.nunique():,} active groups")
    MODELS.mkdir(exist_ok=True, parents=True)
    for name, step in members:
        model = train_model(train, name, step, seed=42, device=device)
        model.save_model(str(MODELS / f"{name}_{step}.cbm"))
        print(name, step, "saved", flush=True)
        del model
        gc.collect()


def forecast(members):
    models = []
    for name, step in members:
        model = CatBoostRanker() if name in ("yeti", "semantic_yeti", "softmax") else CatBoostClassifier()
        model.load_model(str(MODELS / f"{name}_{step}.cbm"))
        models.append(model)
    semantic = any(name.startswith("semantic") for name, _ in members)
    parts = []
    for day in range(8, 13):
        test = load([day], "test", semantic=semantic)
        scores = [standardized(predict(model, test), test.search_id) for model in models]
        part = test[KEYS].copy()
        part["score"] = np.mean(scores, axis=0)
        parts.append(part)
        print(f"Test day {day}: {len(part):,} rows", flush=True)
        del test
    return pd.concat(parts, ignore_index=True)


def save_csv(scores, path):
    sample = pd.read_csv(RAW / "sample_submission.csv", usecols=KEYS, dtype=str, keep_default_na=False)
    aligned = sample.merge(scores, on=KEYS, how="left", sort=False, validate="one_to_one")
    if len(scores) != len(sample) or not np.isfinite(aligned.score).all():
        raise ValueError("Набор пар или значения прогнозов некорректны")
    aligned.to_csv(path, index=False, mode="x", encoding="utf-8")


def verify(csv_path, packed):
    # Проверяем результат упаковки независимо от pandas-сортировки организаторов.
    header, fingerprint, payload = packed.read_text(encoding="ascii").splitlines()
    ref = (RAW / "packed_sample_submission.csv").read_text(encoding="ascii").splitlines()
    if [header, fingerprint] != ref[:2]:
        raise ValueError("Формат или набор кандидатов отличается от эталона")
    with duckdb.connect(config={"threads": 2, "memory_limit": "750MB"}) as con:
        con.read_csv(str(csv_path), dtype={"search_id": "VARCHAR", "item_id": "VARCHAR",
                                           "score": "DOUBLE"}).create_view("scores")
        largest = con.sql("select max(n) from (select count(*) n from scores group by search_id)").fetchone()[0]
        if largest > 256:
            raise ValueError("Ожидался однобайтовый формат данного соревнования")
        expected = con.sql("""
            select row_number() over (partition by search_id order by item_id) - 1 as idx
            from scores
            qualify row_number() over (partition by search_id order by score desc, item_id) <= 10
            order by search_id, score desc, item_id
        """).fetchnumpy()["idx"]
    actual = np.frombuffer(zlib.decompress(base64.b64decode(payload, validate=True)), dtype="u1")
    if not np.array_equal(expected, actual):
        raise ValueError("После распаковки получен другой порядок top-10")
    print(f"Verified {len(expected):,} positions, {packed.stat().st_size:,} bytes")


def pack_and_verify(csv_path, packed):
    subprocess.run([sys.executable, "-X", "utf8", str(RAW / "pack_submission.py"), str(csv_path),
                    "--candidates", str(RAW / "test.csv.gz"), "--output", str(packed)], check=True)
    verify(csv_path, packed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ensemble", choices=ENSEMBLES, default="blend_four")
    parser.add_argument("--device", choices=["GPU", "CPU"], default="GPU")
    parser.add_argument("--reuse-models", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    csv_path = args.output / "submission.csv"
    packed = args.output / "submission-top10.txt"
    if csv_path.exists() or packed.exists():
        raise FileExistsError("Для нового сабмита укажите другую папку через --output")
    members = ENSEMBLES[args.ensemble]
    if not args.reuse_models:
        fit(members, args.device)
        gc.collect()
    save_csv(forecast(members), csv_path)
    gc.collect()
    pack_and_verify(csv_path, packed)


if __name__ == "__main__":
    main()
