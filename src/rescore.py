from typing import List, Tuple

import numpy as np
import torch

from .tokenizer import WordTokenizer


def topk_numpy(arr: np.ndarray, k: int) -> np.ndarray:
    k = min(k, len(arr))
    idx = np.argpartition(-arr, k - 1)[:k]
    idx = idx[np.argsort(-arr[idx])]
    return idx


def digit_beam_candidates(digit_lp: np.ndarray, per_pos_topk: int = 4, beam_size: int = 1000) -> set:
    beams = [("", 0.0)]
    for pos in range(6):
        idx = topk_numpy(digit_lp[pos], per_pos_topk)
        new = []
        for prefix, score in beams:
            for d in idx:
                new.append((prefix + str(int(d)), score + float(digit_lp[pos, d])))
        new.sort(key=lambda x: x[1], reverse=True)
        beams = new[:beam_size]

    out = set()
    for s, _ in beams:
        n = int(s)
        if 1000 <= n <= 999_999:
            out.add(n)
    return out


def make_candidates(
    item,
    top_high: int = 40,
    top_low: int = 40,
    digit_pos_topk: int = 4,
    digit_beam_size: int = 1000,
) -> List[int]:
    candidates = set()

    high_idx = topk_numpy(item["high_lp"], top_high) + 1
    low_idx = topk_numpy(item["low_lp"], top_low)

    for h in high_idx:
        for l in low_idx:
            n = int(h) * 1000 + int(l)
            if 1000 <= n <= 999_999:
                candidates.add(n)

    candidates.update(
        digit_beam_candidates(
            item["digit_lp"],
            per_pos_topk=digit_pos_topk,
            beam_size=digit_beam_size,
        )
    )

    if item.get("greedy_number") is not None:
        candidates.add(int(item["greedy_number"]))

    return sorted(candidates)


def batch_ctc_score_one_sample(
    logp_np: np.ndarray,
    target_ids_list: List[Tuple[int, ...]],
    blank_id: int = 0,
    device: str = "cpu",
    chunk_size: int = 2048,
) -> np.ndarray:
    """Exact CTC log-probability per target sequence using vectorized forward."""
    logp = torch.tensor(logp_np, dtype=torch.float32, device=device)
    T, V = logp.shape

    all_scores = []
    neg = -1e9

    for start in range(0, len(target_ids_list), chunk_size):
        chunk = target_ids_list[start:start + chunk_size]
        N = len(chunk)

        U = torch.tensor([len(t) for t in chunk], dtype=torch.long, device=device)
        Umax = int(U.max().item())
        Smax = 2 * Umax + 1

        ext = torch.full((N, Smax), blank_id, dtype=torch.long, device=device)
        valid = torch.zeros((N, Smax), dtype=torch.bool, device=device)

        for i, target in enumerate(chunk):
            s_len = 2 * len(target) + 1
            valid[i, :s_len] = True
            if len(target) > 0:
                ext[i, 1:s_len:2] = torch.tensor(target, dtype=torch.long, device=device)

        alpha = torch.full((N, Smax), neg, dtype=torch.float32, device=device)

        emit0 = logp[0][ext]
        alpha[:, 0] = emit0[:, 0]
        if Smax > 1:
            alpha[:, 1] = emit0[:, 1]
        alpha = alpha.masked_fill(~valid, neg)

        skip_allowed = torch.zeros((N, Smax), dtype=torch.bool, device=device)
        if Smax > 2:
            skip_allowed[:, 2:] = (
                valid[:, 2:]
                & (ext[:, 2:] != blank_id)
                & (ext[:, 2:] != ext[:, :-2])
            )

        for t in range(1, T):
            stay = alpha
            prev1 = torch.full_like(alpha, neg)
            prev1[:, 1:] = alpha[:, :-1]
            prev2 = torch.full_like(alpha, neg)
            if Smax > 2:
                prev2[:, 2:] = alpha[:, :-2]
                prev2 = prev2.masked_fill(~skip_allowed, neg)

            stacked = torch.stack([stay, prev1, prev2], dim=0)
            alpha_new = torch.logsumexp(stacked, dim=0)

            emit = logp[t][ext]
            alpha = alpha_new + emit
            alpha = alpha.masked_fill(~valid, neg)

        last = 2 * U
        last_minus = last - 1

        rows = torch.arange(N, device=device)
        s1 = alpha[rows, last]
        s2 = alpha[rows, last_minus]
        score = torch.logsumexp(torch.stack([s1, s2], dim=0), dim=0)

        all_scores.append(score.detach().cpu())

    return torch.cat(all_scores).numpy()


def aux_score_numbers(nums: List[int], item, w_hl: float = 0.5, w_digit: float = 0.1) -> np.ndarray:
    high_lp = item["high_lp"]
    low_lp = item["low_lp"]
    digit_lp = item["digit_lp"]

    scores = []
    for n in nums:
        high = n // 1000
        low = n % 1000
        digits = [int(c) for c in f"{n:06d}"]

        s_hl = 0.5 * (float(high_lp[high - 1]) + float(low_lp[low]))
        s_d = float(np.mean([float(digit_lp[i, d]) for i, d in enumerate(digits)]))
        scores.append(w_hl * s_hl + w_digit * s_d)

    return np.array(scores, dtype=np.float32)


def rescore_item(
    item,
    tokenizer: WordTokenizer,
    device: str = "cpu",
    top_high: int = 40,
    top_low: int = 40,
    digit_pos_topk: int = 4,
    digit_beam_size: int = 1000,
    ctc_weight: float = 1.0,
    ctc_len_power: float = 0.5,
    w_hl: float = 0.5,
    w_digit: float = 0.1,
) -> dict:
    nums = make_candidates(
        item,
        top_high=top_high,
        top_low=top_low,
        digit_pos_topk=digit_pos_topk,
        digit_beam_size=digit_beam_size,
    )

    target_ids = [tokenizer.number_to_token_ids(n) for n in nums]
    ctc_scores = batch_ctc_score_one_sample(
        item["logp"],
        target_ids,
        blank_id=tokenizer.blank_id,
        device=device,
    )

    lens = np.array([len(t) for t in target_ids], dtype=np.float32)
    ctc_norm = ctc_scores / np.power(lens, ctc_len_power)

    aux = aux_score_numbers(nums, item, w_hl=w_hl, w_digit=w_digit)
    final = ctc_weight * ctc_norm + aux

    best_i = int(np.argmax(final))
    return {
        "pred": int(nums[best_i]),
        "n_candidates": len(nums),
        "score": float(final[best_i]),
        "ctc_score": float(ctc_scores[best_i]),
        "aux_score": float(aux[best_i]),
    }


DEFAULT_RESCORE_PARAMS = {
    "top_high": 40,
    "top_low": 40,
    "digit_pos_topk": 4,
    "digit_beam_size": 1000,
    "ctc_weight": 1.0,
    "ctc_len_power": 0.5,
    "w_hl": 0.5,
    "w_digit": 0.1,
}
