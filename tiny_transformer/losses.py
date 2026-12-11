"""Softmax cross-entropy on logits, fused with its gradient."""

import numpy as np


def log_softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=axis, keepdims=True))


def cross_entropy(logits, targets):
    """Mean cross-entropy over all positions and its gradient wrt logits.

    logits: (..., V), targets: (...) int.  With p = softmax(z) and one-hot y,
    L = -mean(log p_y) and dL/dz = (p - y) / N, where N = number of positions.
    Returns (loss, dlogits).
    """
    V = logits.shape[-1]
    z = logits.reshape(-1, V)
    t = targets.reshape(-1)
    n = z.shape[0]
    logp = log_softmax(z)
    loss = -logp[np.arange(n), t].mean()
    d = np.exp(logp)
    d[np.arange(n), t] -= 1.0
    d /= n
    return float(loss), d.reshape(logits.shape)
