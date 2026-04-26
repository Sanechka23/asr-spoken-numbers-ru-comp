import random
from pathlib import Path
from typing import Optional

import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from .audio import (
    LogMelExtractor,
    add_white_noise,
    load_audio,
    random_gain,
    random_packet_loss,
    speed_perturb,
)
from .config import CFG
from .tokenizer import WordTokenizer, number_to_words_ru


MIN_TARGET = 1000
MAX_TARGET = 999_999


def read_manifest(
    path: str,
    data_dir: str,
    has_target: bool = True,
    split_name: str = "",
    quarantine_dir: Optional[str] = None,
) -> pd.DataFrame:
    df = pd.read_csv(path).copy()
    df["filepath"] = df["filename"].apply(lambda x: str(Path(data_dir) / x))

    if has_target:
        df["transcription"] = df["transcription"].astype(int)

        bad = df[
            (df["transcription"] < MIN_TARGET) | (df["transcription"] > MAX_TARGET)
        ].copy()

        if len(bad) > 0:
            print(f"[{split_name}] out-of-range rows: {len(bad)}")

        if split_name == "train":
            if len(bad) > 0 and quarantine_dir is not None:
                qpath = Path(quarantine_dir) / "train_out_of_range_quarantine.csv"
                qpath.parent.mkdir(parents=True, exist_ok=True)
                bad.to_csv(qpath, index=False)
                print(f"saved quarantine to {qpath}")

            df = df[
                (df["transcription"] >= MIN_TARGET) & (df["transcription"] <= MAX_TARGET)
            ].reset_index(drop=True)

        if split_name == "dev":
            assert len(bad) == 0, "Dev contains out-of-range targets."

        df["spoken"] = df["transcription"].apply(number_to_words_ru)
        df["high"] = df["transcription"] // 1000
        df["low"] = df["transcription"] % 1000
        df["digits6"] = df["transcription"].apply(lambda x: f"{int(x):06d}")
        for i in range(6):
            df[f"d{i}"] = df["digits6"].str[i].astype(int)

    return df


class NumbersDataset(Dataset):
    def __init__(self, df: pd.DataFrame, cfg: CFG, tokenizer: WordTokenizer, train: bool):
        self.df = df.reset_index(drop=True)
        self.cfg = cfg
        self.tokenizer = tokenizer
        self.train = train
        self.extractor = LogMelExtractor(cfg)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        wav = load_audio(row["filepath"], self.cfg.target_sr)

        if self.train:
            if self.cfg.use_speed:
                wav = speed_perturb(wav, self.cfg.target_sr, random.choice(self.cfg.speed_values))

            if self.cfg.use_wave_aug:
                wav = random_gain(wav, self.cfg.gain_db)

                if random.random() < self.cfg.noise_prob:
                    wav = add_white_noise(wav, snr_db=random.uniform(5, 25))

                if random.random() < self.cfg.packet_loss_prob:
                    wav = random_packet_loss(wav, self.cfg.target_sr)

            wav = wav.clamp(-1.0, 1.0)

        feat = self.extractor(wav)

        y = torch.tensor(self.tokenizer.encode(row["spoken"]), dtype=torch.long)

        return {
            "x": feat,
            "x_len": feat.shape[0],
            "y": y,
            "y_len": len(y),
            "number": int(row["transcription"]),
            "high": int(row["high"]) - 1,
            "low": int(row["low"]),
            "digits": torch.tensor([int(row[f"d{i}"]) for i in range(6)], dtype=torch.long),
            "filename": row["filename"],
            "spk_id": row["spk_id"],
            "domain": row.get("domain", "train"),
        }


def collate_fn(batch):
    x = pad_sequence([b["x"] for b in batch], batch_first=True, padding_value=0.0)
    x_len = torch.tensor([b["x_len"] for b in batch], dtype=torch.long)

    y = torch.cat([b["y"] for b in batch])
    y_len = torch.tensor([b["y_len"] for b in batch], dtype=torch.long)

    high = torch.tensor([b["high"] for b in batch], dtype=torch.long)
    low = torch.tensor([b["low"] for b in batch], dtype=torch.long)
    digits = torch.stack([b["digits"] for b in batch])

    return {
        "x": x,
        "x_len": x_len,
        "y": y,
        "y_len": y_len,
        "high": high,
        "low": low,
        "digits": digits,
        "number": [b["number"] for b in batch],
        "filename": [b["filename"] for b in batch],
        "spk_id": [b["spk_id"] for b in batch],
        "domain": [b["domain"] for b in batch],
    }


class TestDataset(Dataset):
    def __init__(self, df: pd.DataFrame, cfg: CFG):
        self.df = df.reset_index(drop=True)
        self.cfg = cfg
        self.extractor = LogMelExtractor(cfg)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        wav = load_audio(row["filepath"], self.cfg.target_sr)
        feat = self.extractor(wav)

        return {
            "x": feat,
            "x_len": feat.shape[0],
            "filename": row["filename"],
        }


def collate_test(batch):
    x = pad_sequence([b["x"] for b in batch], batch_first=True, padding_value=0.0)
    x_len = torch.tensor([b["x_len"] for b in batch], dtype=torch.long)

    return {
        "x": x,
        "x_len": x_len,
        "filename": [b["filename"] for b in batch],
    }
