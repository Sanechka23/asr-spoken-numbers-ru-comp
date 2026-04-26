import math
import random

import torch
import torch.nn as nn
import torchaudio

from .config import CFG


def load_audio(path: str, target_sr: int) -> torch.Tensor:
    try:
        wav, sr = torchaudio.load(path)
        wav = wav.mean(dim=0)
    except Exception:
        import librosa
        arr, sr = librosa.load(path, sr=None, mono=True)
        wav = torch.tensor(arr, dtype=torch.float32)

    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)

    wav = wav.float()
    wav = wav - wav.mean()

    peak = wav.abs().max()
    if peak > 0:
        wav = wav / peak.clamp_min(1e-6)

    return wav


def speed_perturb(wav: torch.Tensor, sr: int, speed: float) -> torch.Tensor:
    if abs(speed - 1.0) < 1e-6:
        return wav
    tmp_sr = int(sr * speed)
    wav = torchaudio.functional.resample(wav, sr, tmp_sr)
    wav = torchaudio.functional.resample(wav, tmp_sr, sr)
    return wav


def add_white_noise(wav: torch.Tensor, snr_db: float) -> torch.Tensor:
    sig_power = wav.pow(2).mean().clamp_min(1e-8)
    noise = torch.randn_like(wav)
    noise_power = noise.pow(2).mean().clamp_min(1e-8)
    scale = torch.sqrt(sig_power / (10 ** (snr_db / 10) * noise_power))
    return wav + scale * noise


def random_packet_loss(wav: torch.Tensor, sr: int, max_chunks: int = 5, max_ms: int = 80) -> torch.Tensor:
    wav = wav.clone()
    n_chunks = random.randint(1, max_chunks)
    max_len = int(sr * max_ms / 1000)

    for _ in range(n_chunks):
        if len(wav) <= max_len + 1:
            continue
        L = random.randint(int(0.02 * sr), max_len)
        start = random.randint(0, len(wav) - L)
        wav[start:start + L] = 0.0

    return wav


def random_gain(wav: torch.Tensor, max_db: float) -> torch.Tensor:
    db = random.uniform(-max_db, max_db)
    return wav * (10 ** (db / 20))


class LogMelExtractor(nn.Module):
    def __init__(self, cfg: CFG):
        super().__init__()
        win_length = int(cfg.target_sr * cfg.win_ms / 1000)
        hop_length = int(cfg.target_sr * cfg.hop_ms / 1000)
        n_fft = 2 ** math.ceil(math.log2(win_length))

        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=cfg.target_sr,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            f_min=cfg.f_min,
            f_max=cfg.f_max,
            n_mels=cfg.n_mels,
            power=2.0,
        )
        self.db = torchaudio.transforms.AmplitudeToDB(stype="power", top_db=80)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        feat = self.db(self.mel(wav))
        feat = feat.transpose(0, 1)

        mean = feat.mean(dim=0, keepdim=True)
        std = feat.std(dim=0, keepdim=True).clamp_min(1e-5)
        feat = (feat - mean) / std

        return feat


class SpecAugment(nn.Module):
    def __init__(self, cfg: CFG):
        super().__init__()
        self.cfg = cfg

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return x

        x = x.clone()
        B, T, Freq = x.shape

        for b in range(B):
            valid_T = int(lengths[b])

            for _ in range(self.cfg.freq_masks):
                f = random.randint(0, self.cfg.freq_mask_max)
                f0 = random.randint(0, max(0, Freq - f))
                x[b, :valid_T, f0:f0 + f] = 0

            for _ in range(self.cfg.time_masks):
                t = random.randint(0, self.cfg.time_mask_max)
                t0 = random.randint(0, max(0, valid_T - t))
                x[b, t0:t0 + t, :] = 0

        return x
