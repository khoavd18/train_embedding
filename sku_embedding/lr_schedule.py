"""Learning-rate schedule helpers for training, fine-tuning and resuming."""

from __future__ import annotations

import math

DEFAULT_BACKBONE_LR = 1e-4
DEFAULT_HEAD_LR = 1e-3
DEFAULT_MIN_LR_RATIO = 0.05
LR_SCHEDULERS = ("none", "cosine")


def cosine_lr_multiplier(
    epoch_index: int,
    *,
    epochs: int,
    head_epochs: int,
    min_lr_ratio: float,
) -> float:
    """Hold 1.0 during head warm-up, then cosine-decay across unfrozen epochs down to min_lr_ratio."""
    epoch_1based = int(epoch_index) + 1
    if epoch_1based <= head_epochs:
        return 1.0
    unfrozen_epochs = max(1, int(epochs) - int(head_epochs))
    if unfrozen_epochs <= 1:
        return 1.0
    progress = min(1.0, max(0.0, (epoch_1based - head_epochs - 1) / (unfrozen_epochs - 1)))
    return float(min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))
