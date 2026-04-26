import math
import random
from dataclasses import asdict
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .audio import SpecAugment
from .config import CFG
from .dataset import NumbersDataset, collate_fn, read_manifest
from .losses import MultiTaskLoss, cer, greedy_decode, hmean
from .model import TinyConformerStructuredCTC, count_params
from .tokenizer import WordTokenizer, parse_number_words_ru


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_loaders(cfg: CFG, tokenizer: WordTokenizer) -> Tuple[DataLoader, DataLoader, pd.DataFrame, pd.DataFrame]:
    train_df = read_manifest(cfg.train_csv, cfg.data_dir, has_target=True, split_name="train", quarantine_dir=cfg.out_dir)
    dev_df = read_manifest(cfg.dev_csv, cfg.data_dir, has_target=True, split_name="dev")

    train_speakers = set(train_df["spk_id"].unique())
    dev_df["domain"] = dev_df["spk_id"].apply(lambda s: "inD" if s in train_speakers else "ooD")

    train_ds = NumbersDataset(train_df, cfg, tokenizer, train=True)
    dev_ds = NumbersDataset(dev_df, cfg, tokenizer, train=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )
    dev_loader = DataLoader(
        dev_ds,
        batch_size=cfg.eval_batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )
    return train_loader, dev_loader, train_df, dev_df


def build_optimizer(model, cfg: CFG, total_steps: int):
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    warmup = max(100, int(0.08 * total_steps))

    def schedule(step):
        if step < warmup:
            return step / max(1, warmup)
        p = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * p))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    return optimizer, scheduler


@torch.inference_mode()
def evaluate_greedy(model, loader, criterion, tokenizer, cfg, device):
    model.eval()
    rows = []
    losses = []

    if device == "cuda":
        torch.cuda.empty_cache()

    for batch in tqdm(loader, desc="eval greedy", leave=False):
        x = batch["x"].to(device, non_blocking=True)
        x_len = batch["x_len"].to(device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=cfg.amp and device == "cuda"):
            out = model(x, x_len)
            loss_dict = criterion(out, batch, device)

        losses.append(float(loss_dict["loss"].detach().cpu()))
        texts = greedy_decode(out, tokenizer)

        high_pred = out["high_logits"].argmax(-1).detach().cpu().numpy() + 1
        low_pred = out["low_logits"].argmax(-1).detach().cpu().numpy()
        digit_pred = out["digit_logits"].argmax(-1).detach().cpu().numpy()

        for i, txt in enumerate(texts):
            parsed = parse_number_words_ru(txt)
            pred = "" if parsed is None else str(parsed)
            true = str(batch["number"][i])

            rows.append({
                "filename": batch["filename"][i],
                "spk_id": batch["spk_id"][i],
                "domain": batch["domain"][i],
                "true": true,
                "greedy_text": txt,
                "greedy_pred": pred,
                "cer": cer(pred, true),
                "high_pred": int(high_pred[i]),
                "low_pred": int(low_pred[i]),
                "digits_pred": "".join(map(str, digit_pred[i].tolist())),
            })

    if device == "cuda":
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    by_domain = df.groupby("domain")["cer"].mean().to_dict()

    cer_ind = float(by_domain.get("inD", np.nan))
    cer_ood = float(by_domain.get("ooD", np.nan))

    if not np.isnan(cer_ind) and not np.isnan(cer_ood):
        official_proxy = hmean(cer_ind, cer_ood)
        max_domain_cer = max(cer_ind, cer_ood)
    else:
        official_proxy = float(df["cer"].mean())
        max_domain_cer = float(df["cer"].mean())

    return {
        "loss": float(np.mean(losses)),
        "cer": float(df["cer"].mean()),
        "cer_inD": cer_ind,
        "cer_ooD": cer_ood,
        "hmean": float(official_proxy),
        "max_domain_cer": float(max_domain_cer),
        "invalid_rate": float((df["greedy_pred"] == "").mean()),
    }, df


def train_one_epoch(model, loader, optimizer, scheduler, criterion, specaug, cfg, device, epoch):
    model.train()
    specaug.train()

    scaler = torch.cuda.amp.GradScaler(enabled=cfg.amp and device == "cuda")
    meters = {"loss": [], "ctc": [], "high": [], "low": [], "digits": []}

    pbar = tqdm(loader, desc=f"train {epoch}", leave=False)
    for batch in pbar:
        x = batch["x"].to(device)
        x_len = batch["x_len"].to(device)

        if cfg.use_specaug:
            x = specaug(x, x_len)

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=cfg.amp and device == "cuda"):
            out = model(x, x_len)
            loss_dict = criterion(out, batch, device)
            loss = loss_dict["loss"]

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        for k in meters:
            meters[k].append(float(loss_dict[k].detach().cpu()))

        pbar.set_postfix({k: float(np.mean(v[-50:])) for k, v in meters.items()})

    return {k: float(np.mean(v)) for k, v in meters.items()}


def save_ckpt(path, model, cfg, tokenizer, epoch, metrics):
    torch.save({
        "model": model.state_dict(),
        "cfg": asdict(cfg),
        "epoch": epoch,
        "metrics": metrics,
        "tokenizer": tokenizer.id2tok,
    }, path)


def fit(cfg: CFG, device: str = "cuda"):
    seed_everything(cfg.seed)
    Path(cfg.out_dir).mkdir(parents=True, exist_ok=True)

    tokenizer = WordTokenizer()
    print("vocab_size:", tokenizer.vocab_size)

    train_loader, dev_loader, _, _ = build_loaders(cfg, tokenizer)

    model = TinyConformerStructuredCTC(cfg, tokenizer.vocab_size).to(device)
    n_params = count_params(model)
    print(f"params: {n_params} ({n_params/1e6:.2f}M)")
    assert n_params <= 5_000_000, "Model exceeds 5M parameter limit"

    criterion = MultiTaskLoss(cfg, tokenizer.blank_id)
    specaug = SpecAugment(cfg).to(device)

    total_steps = cfg.epochs * len(train_loader)
    optimizer, scheduler = build_optimizer(model, cfg, total_steps)

    best = float("inf")
    history = []

    for epoch in range(1, cfg.epochs + 1):
        tr = train_one_epoch(model, train_loader, optimizer, scheduler, criterion, specaug, cfg, device, epoch)
        if device == "cuda":
            torch.cuda.empty_cache()
        ev, ev_df = evaluate_greedy(model, dev_loader, criterion, tokenizer, cfg, device)

        rec = {
            "epoch": epoch,
            **{f"train_{k}": v for k, v in tr.items()},
            **{f"dev_{k}": v for k, v in ev.items()},
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(rec)

        print(
            f"epoch={epoch:03d} loss={ev['loss']:.4f} cer={ev['cer']:.5f} "
            f"inD={ev['cer_inD']:.5f} ooD={ev['cer_ooD']:.5f} invalid={ev['invalid_rate']:.4f}"
        )

        pd.DataFrame(history).to_csv(Path(cfg.out_dir) / "history.csv", index=False)

        select_score = max(ev["cer_inD"], ev["cer_ooD"])
        if select_score < best:
            best = select_score
            save_ckpt(Path(cfg.out_dir) / "best.pt", model, cfg, tokenizer, epoch, ev)
            ev_df.to_csv(Path(cfg.out_dir) / "best_greedy_dev.csv", index=False)
            print("saved best:", best)

    return pd.DataFrame(history)
