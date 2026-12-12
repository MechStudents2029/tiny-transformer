"""Learning-rate schedule: linear warmup, then cosine decay to a floor."""

import math


def cosine_lr(step, total_steps, base_lr, warmup, min_ratio=0.1):
    """LR for 0-indexed `step`.

    warmup:  lr = base_lr * (step + 1) / warmup        for step < warmup
    decay:   lr = base_lr * (r + (1 - r) * (1 + cos(pi * t)) / 2),
             t = (step - warmup) / (total_steps - warmup) in [0, 1), r = min_ratio
    """
    if step < warmup:
        return base_lr * (step + 1) / warmup
    t = (step - warmup) / max(1, total_steps - warmup)
    return base_lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * t)))
