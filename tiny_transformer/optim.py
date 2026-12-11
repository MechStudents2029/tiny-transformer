"""Adam (Kingma & Ba, 2015) with optional decoupled weight decay (AdamW)."""

import numpy as np


class Adam:
    """
    m = b1 m + (1 - b1) g
    v = b2 v + (1 - b2) g^2
    p -= lr * ( m / (1 - b1^t) ) / ( sqrt(v / (1 - b2^t)) + eps )  [+ lr * wd * p]
    Weight decay (decoupled, as in AdamW) applies to 2-D arrays only (weight
    matrices and embedding tables), never to biases or LayerNorm gains/shifts.
    """

    def __init__(self, named_params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        self.params = [(n, p, g) for n, p, g in named_params]
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.m = [np.zeros_like(p) for _, p, _ in self.params]
        self.v = [np.zeros_like(p) for _, p, _ in self.params]
        self.t = 0

    def step(self):
        self.t += 1
        bc1 = 1.0 - self.b1**self.t
        bc2 = 1.0 - self.b2**self.t
        for (_, p, g), m, v in zip(self.params, self.m, self.v):
            m *= self.b1
            m += (1.0 - self.b1) * g
            v *= self.b2
            v += (1.0 - self.b2) * g * g
            if self.weight_decay and p.ndim == 2:
                p -= self.lr * self.weight_decay * p
            p -= self.lr * (m / bc1) / (np.sqrt(v / bc2) + self.eps)


def clip_grad_norm(named_params, max_norm):
    """Scale all grads so their global L2 norm is <= max_norm. Returns the pre-clip norm."""
    grads = [g for _, _, g in named_params]
    norm = float(np.sqrt(sum(float((g * g).sum()) for g in grads)))
    if norm > max_norm:
        for g in grads:
            g *= max_norm / (norm + 1e-12)
    return norm
