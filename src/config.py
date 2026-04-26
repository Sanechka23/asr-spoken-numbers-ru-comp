from dataclasses import dataclass, asdict
from typing import Tuple


@dataclass
class CFG:
    seed: int = 42

    data_dir: str = "data"
    train_csv: str = "data/train.csv"
    dev_csv: str = "data/dev.csv"
    test_csv: str = "data/test.csv"
    sample_submission: str = "data/sample_submission.csv"

    target_sr: int = 16000

    n_mels: int = 80
    win_ms: float = 25.0
    hop_ms: float = 10.0
    f_min: float = 20.0
    f_max: float = 7600.0

    batch_size: int = 48
    num_workers: int = 0
    epochs: int = 45
    eval_batch_size: int = 12

    lr: float = 2.0e-3
    weight_decay: float = 1.0e-4
    grad_clip: float = 5.0
    amp: bool = True

    d_model: int = 176
    n_layers: int = 6
    n_heads: int = 4
    ff_mult: int = 3
    conv_kernel: int = 31
    dropout: float = 0.12

    lambda_high: float = 0.15
    lambda_low: float = 0.15
    lambda_digits: float = 0.10

    use_speed: bool = True
    speed_values: Tuple[float, ...] = (0.9, 1.0, 1.1)
    use_wave_aug: bool = True
    gain_db: float = 6.0
    noise_prob: float = 0.35
    packet_loss_prob: float = 0.25

    use_specaug: bool = True
    freq_masks: int = 2
    time_masks: int = 2
    freq_mask_max: int = 10
    time_mask_max: int = 35

    out_dir: str = "runs/tiny_conformer"


def cfg_to_dict(cfg: CFG) -> dict:
    return asdict(cfg)
