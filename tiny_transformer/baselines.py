"""Count-based baselines the transformer has to beat (cross-entropy in nats/char)."""

import numpy as np


def unigram_loss(train_ids, eval_ids, vocab_size, alpha=1.0):
    """Predict every char from its overall frequency (add-alpha smoothed)."""
    counts = np.bincount(train_ids, minlength=vocab_size).astype(float) + alpha
    logp = np.log(counts / counts.sum())
    return float(-logp[eval_ids].mean())


def bigram_loss(train_ids, eval_ids, vocab_size, alpha=1.0):
    """Predict each char from the previous one: p(b | a) from add-alpha smoothed counts.

    Evaluated on eval_ids[1:] given eval_ids[:-1] (the first char has no context).
    """
    counts = np.full((vocab_size, vocab_size), alpha, dtype=float)
    np.add.at(counts, (train_ids[:-1], train_ids[1:]), 1.0)
    logp = np.log(counts / counts.sum(axis=1, keepdims=True))
    return float(-logp[eval_ids[:-1], eval_ids[1:]].mean())
