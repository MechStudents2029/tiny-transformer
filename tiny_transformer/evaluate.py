"""Exact loss over a whole split (as opposed to the random-window estimate used during training)."""

import numpy as np


def full_split_loss(model, ids, block_size, batch_size=32):
    """Mean next-char cross-entropy over every non-overlapping block_size window of `ids`.

    Each window predicts block_size characters with between 0 and block_size - 1
    characters of context, which is the same mix the model was trained on.
    """
    n = (len(ids) - 1) // block_size
    starts = np.arange(n) * block_size
    offs = np.arange(block_size)
    total = 0.0
    for i in range(0, n, batch_size):
        s = starts[i:i + batch_size]
        x, y = ids[s[:, None] + offs], ids[s[:, None] + offs + 1]
        total += model.loss(x, y)[0] * len(s)
    return float(total / n)
