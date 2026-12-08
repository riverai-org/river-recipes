"""The learning-rate schedule: linear warmup, then cosine decay to a floor, or a constant rate."""

from __future__ import annotations

import math

SCHEDULES = ("cosine", "constant")


def lr_at(
    step: int, *, total_steps: int, peak: float, warmup_steps: int, min_lr_ratio: float, schedule: str = "cosine"
) -> float:
    """The learning rate of zero-based ``step``.

    Warmup rises linearly and reaches ``peak`` on step ``warmup_steps - 1``. ``cosine`` then decays to
    ``min_lr_ratio * peak`` over the remaining steps; ``constant`` stays at ``peak``.
    """
    if schedule not in SCHEDULES:
        raise ValueError(f"unknown lr schedule {schedule!r}; one of {SCHEDULES}")
    if step < warmup_steps:
        return peak * (step + 1) / max(1, warmup_steps)
    if schedule == "constant":
        return peak
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return peak * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)
