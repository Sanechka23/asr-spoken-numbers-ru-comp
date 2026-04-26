"""CLI entry point for training.

Example:
    python -m scripts.train --data-dir ./data --out-dir ./runs/tiny_conformer
"""
import argparse

import torch

from src.config import CFG
from src.train import fit


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data")
    p.add_argument("--train-csv", default=None)
    p.add_argument("--dev-csv", default=None)
    p.add_argument("--out-dir", default="runs/tiny_conformer")
    p.add_argument("--epochs", type=int, default=45)
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    cfg = CFG(
        data_dir=args.data_dir,
        train_csv=args.train_csv or f"{args.data_dir}/train.csv",
        dev_csv=args.dev_csv or f"{args.data_dir}/dev.csv",
        test_csv=f"{args.data_dir}/test.csv",
        out_dir=args.out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    fit(cfg, device=device)


if __name__ == "__main__":
    main()
