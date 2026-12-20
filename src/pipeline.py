"""Воспроизведение решения из исходных файлов. Шаги выполняются последовательно."""
import argparse
import os
import subprocess
import sys

from .features import ROOT


def stages(version, device, download, encoder_device):
    yield ["prepare"]
    yield ["candidates"]
    yield ["semantics"]
    yield ["submission", "--device", device]
    if version == 1:
        return
    yield ["signals"]
    yield ["signals", "--part", "test"]
    yield ["submit_round2", "--device", device]
    if version == 2:
        return
    yield ["history"]
    yield ["encoder", "--device", str(encoder_device)] + (["--download"] if download else [])
    yield ["distill"]
    yield ["submit_final"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", type=int, choices=[1, 2, 3], default=3)
    parser.add_argument("--device", choices=["GPU", "CPU"], default="CPU",
                        help="Устройство для первых двух этапов CatBoost")
    parser.add_argument("--encoder-device", type=int, default=-1,
                        help="Индекс DirectML для E5 в Windows или -1 для CPU")
    parser.add_argument("--download", action="store_true", help="Загрузить веса E5 с Hugging Face")
    parser.add_argument("--plan", action="store_true", help="Вывести команды без запуска")
    args = parser.parse_args()
    steps = list(stages(args.version, args.device, args.download, args.encoder_device))
    if not args.plan:
        raw = ROOT / "data" / "all_data"
        for name in ["train.csv.gz", "test.csv.gz", "sample_submission.csv",
                     "pack_submission.py", "packed_sample_submission.csv"]:
            if not (raw / name).is_file():
                raise FileNotFoundError(raw / name)
        for folder in ("", "v2", "v3")[:args.version]:
            path = ROOT / "submissions" / folder
            if (path / "submission.csv").exists() or (path / "submission-top10.txt").exists():
                raise FileExistsError(f"Для полного запуска используйте чистую копию проекта. Занято {path}")
        if args.version == 3 and not args.download:
            from .encoder import weights
            weights()
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="1")
    for step, *options in steps:
        cmd = [sys.executable, "-X", "utf8", "-u", "-m", "src." + step, *options]
        print(" ".join(cmd), flush=True)
        if not args.plan:
            subprocess.run(cmd, check=True, env=env, cwd=ROOT)


if __name__ == "__main__":
    main()
