import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import CFG


def conv_out_len(L, kernel: int = 3, stride: int = 2, padding: int = 1, dilation: int = 1):
    return torch.div(
        L + 2 * padding - dilation * (kernel - 1) - 1,
        stride,
        rounding_mode="floor",
    ) + 1


class Conv2dSubsampling(nn.Module):
    def __init__(self, n_mels: int, d_model: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 1, 100, n_mels)
            out = self.conv(dummy)
            _, C, _, F2 = out.shape
            self.proj = nn.Linear(C * F2, d_model)

    def forward(self, x, lengths):
        x = x.unsqueeze(1)
        x = self.conv(x)
        B, C, T, Freq = x.shape
        x = x.transpose(1, 2).contiguous().view(B, T, C * Freq)
        x = self.proj(x)
        lengths = conv_out_len(lengths)
        lengths = conv_out_len(lengths)
        return x, lengths


class FeedForward(nn.Module):
    def __init__(self, d_model, ff_mult, dropout):
        super().__init__()
        hidden = d_model * ff_mult
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class ConformerConvModule(nn.Module):
    def __init__(self, d_model, kernel_size, dropout):
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.pw1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.dw = nn.Conv1d(
            d_model, d_model,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=d_model,
        )
        self.bn = nn.BatchNorm1d(d_model)
        self.pw2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, key_padding_mask=None):
        y = self.ln(x).transpose(1, 2)
        y = self.pw1(y)
        a, b = y.chunk(2, dim=1)
        y = a * torch.sigmoid(b)
        y = self.dw(y)
        y = self.bn(y)
        y = F.silu(y)
        y = self.pw2(y)
        y = self.drop(y)
        return y.transpose(1, 2)


class ConformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, ff_mult, conv_kernel, dropout):
        super().__init__()
        self.ff1 = FeedForward(d_model, ff_mult, dropout)
        self.ln_attn = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.drop_attn = nn.Dropout(dropout)
        self.conv = ConformerConvModule(d_model, conv_kernel, dropout)
        self.ff2 = FeedForward(d_model, ff_mult, dropout)
        self.final_ln = nn.LayerNorm(d_model)

    def forward(self, x, key_padding_mask):
        x = x + 0.5 * self.ff1(x)
        y = self.ln_attn(x)
        y, _ = self.attn(y, y, y, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + self.drop_attn(y)
        x = x + self.conv(x, key_padding_mask)
        x = x + 0.5 * self.ff2(x)
        return self.final_ln(x)


class AttentiveStatsPool(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, x, lengths):
        B, T, D = x.shape
        mask = torch.arange(T, device=x.device)[None, :] < lengths[:, None]

        logits = self.attn(x).squeeze(-1)
        mask_value = -1e4 if logits.dtype == torch.float16 else -1e9
        logits = logits.masked_fill(~mask, mask_value)

        w = torch.softmax(logits.float(), dim=-1).to(x.dtype).unsqueeze(-1)

        mean = (x * w).sum(dim=1)
        var = ((x - mean[:, None, :]) ** 2 * w).sum(dim=1).clamp_min(1e-5)
        std = var.sqrt()

        return torch.cat([mean, std], dim=-1)


class TinyConformerStructuredCTC(nn.Module):
    def __init__(self, cfg: CFG, vocab_size: int):
        super().__init__()

        self.subsample = Conv2dSubsampling(cfg.n_mels, cfg.d_model)

        self.layers = nn.ModuleList([
            ConformerBlock(
                d_model=cfg.d_model,
                n_heads=cfg.n_heads,
                ff_mult=cfg.ff_mult,
                conv_kernel=cfg.conv_kernel,
                dropout=cfg.dropout,
            )
            for _ in range(cfg.n_layers)
        ])

        self.ctc_head = nn.Linear(cfg.d_model, vocab_size)

        self.pool = AttentiveStatsPool(cfg.d_model)
        self.aux = nn.Sequential(
            nn.Linear(cfg.d_model * 2, 256),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
        )

        self.high_head = nn.Linear(256, 999)
        self.low_head = nn.Linear(256, 1000)
        self.digit_heads = nn.ModuleList([nn.Linear(256, 10) for _ in range(6)])

    def forward(self, x, lengths):
        x, lengths = self.subsample(x, lengths)

        B, T, _ = x.shape
        key_padding_mask = torch.arange(T, device=x.device)[None, :] >= lengths[:, None]

        for layer in self.layers:
            x = layer(x, key_padding_mask)

        ctc_logits = self.ctc_head(x)

        pooled = self.pool(x, lengths)
        aux = self.aux(pooled)

        high_logits = self.high_head(aux)
        low_logits = self.low_head(aux)
        digit_logits = torch.stack([h(aux) for h in self.digit_heads], dim=1)

        return {
            "ctc_logits": ctc_logits,
            "ctc_lengths": lengths,
            "high_logits": high_logits,
            "low_logits": low_logits,
            "digit_logits": digit_logits,
        }


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
