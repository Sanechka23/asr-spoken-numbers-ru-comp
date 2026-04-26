from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .config import CFG
from .dataset import TestDataset, collate_test
from .losses import greedy_decode
from .model import TinyConformerStructuredCTC
from .rescore import rescore_item
from .tokenizer import WordTokenizer, parse_number_words_ru


def load_checkpoint(ckpt_path: str, cfg: CFG, tokenizer: WordTokenizer, device: str = "cpu"):
    ckpt = torch.load(ckpt_path, map_location=device)
    model = TinyConformerStructuredCTC(cfg, tokenizer.vocab_size).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt


@torch.inference_mode()
def collect_test_cache(
    model: torch.nn.Module,
    loader: DataLoader,
    tokenizer: WordTokenizer,
    device: str = "cpu",
) -> List[dict]:
    model.eval()
    items: List[dict] = []

    for batch in tqdm(loader, desc="collect test cache", leave=False):
        x = batch["x"].to(device)
        x_len = batch["x_len"].to(device)

        out = model(x, x_len)

        logp = F.log_softmax(out["ctc_logits"], dim=-1).float().cpu()
        lens = out["ctc_lengths"].cpu()
        high_lp = F.log_softmax(out["high_logits"], dim=-1).float().cpu()
        low_lp = F.log_softmax(out["low_logits"], dim=-1).float().cpu()
        digit_lp = F.log_softmax(out["digit_logits"], dim=-1).float().cpu()

        texts = greedy_decode(out, tokenizer)

        for i in range(len(batch["filename"])):
            L = int(lens[i])
            parsed = parse_number_words_ru(texts[i])

            items.append({
                "filename": batch["filename"][i],
                "greedy_text": texts[i],
                "greedy_number": parsed,
                "logp": logp[i, :L].numpy(),
                "high_lp": high_lp[i].numpy(),
                "low_lp": low_lp[i].numpy(),
                "digit_lp": digit_lp[i].numpy(),
            })

    return items


def predict_cache(cache: List[dict], params: dict, tokenizer: WordTokenizer, device: str = "cpu") -> pd.DataFrame:
    rows = []
    for item in tqdm(cache, desc="predict", leave=False):
        r = rescore_item(item, tokenizer=tokenizer, device=device, **params)
        rows.append({
            "filename": item["filename"],
            "transcription": str(int(r["pred"])),
        })
    return pd.DataFrame(rows)


def run_inference(
    test_df: pd.DataFrame,
    cfg: CFG,
    ckpt_path: str,
    rescore_params: dict,
    out_csv: str = "submission.csv",
    device: str = "cpu",
    batch_size: int = 12,
) -> pd.DataFrame:
    tokenizer = WordTokenizer()
    model, _ = load_checkpoint(ckpt_path, cfg, tokenizer, device=device)

    ds = TestDataset(test_df, cfg)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=collate_test,
        pin_memory=(device == "cuda"),
    )

    cache = collect_test_cache(model, loader, tokenizer, device=device)
    submission = predict_cache(cache, rescore_params, tokenizer, device=device)
    submission = submission[["filename", "transcription"]]

    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(out_csv, index=False)
    return submission
