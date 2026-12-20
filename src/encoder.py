"""Локальное кодирование текста. Скачивание весов выполняется отдельно, без данных конкурса."""
import argparse
import hashlib
import os
import time
from pathlib import Path
from urllib.request import urlretrieve

import duckdb
import numpy as np
import pandas as pd

from .features import CACHE, ROOT
from .candidates import build

MODEL = ROOT / "models" / "e5"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
HASHES = {
    "onnx/model.onnx": "ca456c06b3a9505ddfd9131408916dd79290368331e7d76bb621f1cba6bc8665",
    "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
}
E5 = CACHE / "e5"
BINS = (12, 16, 24, 32, 48)


def weights(download=False):
    MODEL.mkdir(exist_ok=True, parents=True)
    for name, digest in HASHES.items():
        dest = MODEL / Path(name).name
        if not dest.exists() and download:
            url = f"https://huggingface.co/intfloat/multilingual-e5-small/resolve/{REVISION}/{name}"
            urlretrieve(url, dest)
        with dest.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Контрольная сумма не совпала: {dest}")


class Encoder:
    def __init__(self, device):
        import onnxruntime as rt
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
        self.tok.no_padding()
        self.tok.enable_truncation(max_length=max(BINS))
        self.pad = self.tok.token_to_id("<pad>")
        options = rt.SessionOptions()
        options.enable_mem_pattern = False
        options.enable_cpu_mem_arena = False
        options.intra_op_num_threads = 3
        options.log_severity_level = 3
        provider = ("DmlExecutionProvider", {"device_id": str(device)}) if device >= 0 else "CPUExecutionProvider"
        self.model = rt.InferenceSession(str(MODEL / "model.onnx"), options, providers=[provider])
        print("Encoder:", self.model.get_providers(), "device", device)

    def batch(self, tokens, width):
        ids = np.full((len(tokens), width), self.pad, dtype=np.int64)
        for i, t in enumerate(tokens):
            ids[i, :len(t)] = t
        mask = (ids != self.pad).astype(np.int64)
        hidden = self.model.run(None, {"input_ids": ids, "attention_mask": mask,
                                      "token_type_ids": np.zeros_like(ids)})[0]
        # Среднее без паддинга с последующей L2-нормализацией.
        vectors = np.einsum("ijk,ij->ik", hidden, mask.astype("f"))
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8)

    def encode(self, texts, prefix, output):
        buckets = {k: [] for k in BINS}

        def emit(width):
            idx, tokens = zip(*buckets[width])
            output[list(idx)] = self.batch(tokens, width)
            buckets[width].clear()

        for start in range(0, len(texts), 4096):
            batch = self.tok.encode_batch([prefix + t for t in texts[start:start+4096]])
            for i, row in enumerate(batch, start):
                width = next(k for k in BINS if len(row.ids) <= k)
                buckets[width].append((i, row.ids))
                if len(buckets[width]) == 192:
                    emit(width)
        for k in BINS:
            if buckets[k]:
                emit(k)


def texts_for_day(part, day):
    with duckdb.connect(config={"threads": 2, "memory_limit": "500MB"}) as con:
        con.read_parquet(str(build(day, part))).create_view("candidates")
        con.read_parquet(str(CACHE / f"{part}.parquet")).create_view("ads")
        return con.execute("""
            select search_id, item_id, coalesce(query, '') as q, coalesce(title, '') as t
            from candidates inner join (select * from ads where day=?) using (search_id, item_id)
            order by search_id, item_id
        """, [day]).df()


def encode_day(encoder, part, day):
    start = time.monotonic()
    E5.mkdir(parents=True, exist_ok=True)
    base = E5 / f"{part}_{day}"
    df = texts_for_day(part, day)
    for field, prefix in [("q", "query: "), ("t", "passage: ")]:
        inv, unique = pd.factorize(df.pop(field))
        df[field] = inv.astype("i")
        path = base.with_suffix(f".{field}.npy")
        if not path.exists():
            tmp = path.with_suffix(".tmp")
            vec = np.lib.format.open_memmap(tmp, mode="w+", dtype="float16", shape=(len(unique), 384))
            encoder.encode(unique.tolist(), prefix, vec)
            vec.flush()
            del vec
            tmp.replace(path)
        print(part, day, field, len(unique), round(time.monotonic()-start, 1), flush=True)
    with duckdb.connect() as con:
        tmp = base.with_suffix(".tmp")
        con.from_df(df).write_parquet(str(tmp))
        tmp.replace(base.with_suffix(".parquet"))


if __name__ == "__main__":
    os.environ.setdefault("RAYON_NUM_THREADS", "2")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=-1, help="Номер адаптера DirectML или -1 для CPU")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    weights(args.download)
    enc = Encoder(args.device)
    # Учитель нужен только для словаря заголовков первого дня.
    encode_day(enc, "train", 0)
