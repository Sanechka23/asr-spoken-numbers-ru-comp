from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import CFG
from .tokenizer import WordTokenizer


class MultiTaskLoss(nn.Module):
    def __init__(self, cfg: CFG, blank_id: int):
        super().__init__()
        self.cfg = cfg
        self.ctc = nn.CTCLoss(blank=blank_id, zero_infinity=True)

    def forward(self, out, batch, device):
        log_probs = F.log_softmax(out["ctc_logits"], dim=-1).transpose(0, 1)

        ctc_loss = self.ctc(
            log_probs,
            batch["y"].to(device),
            out["ctc_lengths"],
            batch["y_len"].to(device),
        )

        high_loss = F.cross_entropy(out["high_logits"], batch["high"].to(device))
        low_loss = F.cross_entropy(out["low_logits"], batch["low"].to(device))

        digits = batch["digits"].to(device)
        digit_logits = out["digit_logits"]
        digit_loss = torch.stack([
            F.cross_entropy(digit_logits[:, i, :], digits[:, i]) for i in range(6)
        ]).mean()

        loss = (
            ctc_loss
            + self.cfg.lambda_high * high_loss
            + self.cfg.lambda_low * low_loss
            + self.cfg.lambda_digits * digit_loss
        )

        return {
            "loss": loss,
            "ctc": ctc_loss.detach(),
            "high": high_loss.detach(),
            "low": low_loss.detach(),
            "digits": digit_loss.detach(),
        }


def edit_distance(a: str, b: str) -> int:
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (ca != cb))
            prev = cur
    return dp[-1]


def cer(pred, true) -> float:
    pred, true = str(pred), str(true)
    if len(true) == 0:
        return 0.0 if len(pred) == 0 else 1.0
    return edit_distance(pred, true) / len(true)


def hmean(a: float, b: float, eps: float = 1e-12) -> float:
    return 2 * a * b / (a + b + eps)


def greedy_decode(out, tokenizer: WordTokenizer) -> List[str]:
    ids = out["ctc_logits"].argmax(dim=-1).detach().cpu().tolist()
    lens = out["ctc_lengths"].detach().cpu().tolist()
    texts: List[str] = []
    for seq, L in zip(ids, lens):
        texts.append(tokenizer.decode_ctc_ids(seq[:L]))
    return texts
