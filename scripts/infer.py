"""CLI entry point for inference / Kaggle submission generation.

Example:
    python -m scripts.infer \
        --ckpt weights/best.pt \
        --rescore weights/best_rescore_params.json \
        --test-csv data/test.csv \
        --data-dir data \
        --out submission.csv
"""
import argparse
import json
from pathlib import Path

import torch

from src.config import CFG
from src.dataset import read_manifest
from src.inference import run_inference


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="Path to best.pt")
    p.add_argument("--rescore", default=None, help="Path to best_rescore_params.json")
    p.add_argument("--test-csv", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out", default="submission.csv")
    p.add_argument("--device", default=None)
    p.add_argument("--batch-size", type=int, default=12)
    args = p.parse_args()

    cfg = CFG(data_dir=args.data_dir, test_csv=args.test_csv)
    test_df = read_manifest(args.test_csv, args.data_dir, has_target=False)

    if args.rescore is not None and Path(args.rescore).exists():
        with open(args.rescore, "r") as f:
            rescore_params = json.load(f)
    else:
        from src.rescore import DEFAULT_RESCORE_PARAMS
        rescore_params = DEFAULT_RESCORE_PARAMS

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    sub = run_inference(
        test_df=test_df,
        cfg=cfg,
        ckpt_path=args.ckpt,
        rescore_params=rescore_params,
        out_csv=args.out,
        device=device,
        batch_size=args.batch_size,
    )
    print(f"wrote {len(sub)} predictions to {args.out}")


if __name__ == "__main__":
    main()
