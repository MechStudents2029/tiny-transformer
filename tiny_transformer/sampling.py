"""Next-token sampling: temperature, top-k and top-p (nucleus) truncation.

All functions work on logits of shape (..., V) and return probabilities of the
same shape (rows sum to 1), so the pieces can be tested independently:

    p = probs_from_logits(logits, temperature=0.8, top_k=20, top_p=0.95)

Order of operations (same as most LLM samplers): divide by the temperature,
then mask everything outside the top k, then renormalise and keep the smallest
prefix of the sorted distribution whose mass reaches top_p.
"""

import numpy as np


def _softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def top_k_mask(logits, k):
    """Logits with everything below the k-th largest set to -inf (ties at the k-th value are kept)."""
    V = logits.shape[-1]
    if k is None or k >= V:
        return logits
    if k < 1:
        raise ValueError("top_k must be >= 1")
    kth = np.partition(logits, V - k, axis=-1)[..., V - k:V - k + 1]
    return np.where(logits < kth, -np.inf, logits)


def top_p_filter(probs, p):
    """Keep the smallest set of most-likely tokens whose total probability is >= p, renormalised.

    The most likely token is always kept, so p -> 0 becomes greedy decoding.
    """
    if p is None or p >= 1.0:
        return probs
    if p <= 0.0:
        raise ValueError("top_p must be in (0, 1]")
    order = np.argsort(-probs, axis=-1, kind="stable")
    sorted_p = np.take_along_axis(probs, order, axis=-1)
    # mass strictly before each token; keep a token if that mass is still < p
    before = np.cumsum(sorted_p, axis=-1) - sorted_p
    keep_sorted = before < p
    keep = np.zeros_like(keep_sorted)
    np.put_along_axis(keep, order, keep_sorted, axis=-1)
    out = np.where(keep, probs, 0.0)
    return out / out.sum(axis=-1, keepdims=True)


def probs_from_logits(logits, temperature=1.0, top_k=None, top_p=None):
    """Sampling distribution after temperature, top-k and top-p. temperature == 0 means argmax."""
    logits = np.asarray(logits, dtype=np.float64)
    if temperature < 0:
        raise ValueError("temperature must be >= 0")
    if temperature == 0:
        out = np.zeros_like(logits)
        np.put_along_axis(out, logits.argmax(axis=-1)[..., None], 1.0, axis=-1)
        return out
    probs = _softmax(top_k_mask(logits / temperature, top_k))
    return top_p_filter(probs, top_p)


def sample(logits, rng, temperature=1.0, top_k=None, top_p=None):
    """Draw one token id per row of (B, V) logits. Returns an int array of shape (B,)."""
    p = probs_from_logits(np.atleast_2d(logits), temperature, top_k, top_p)
    # inverse-CDF sampling: one uniform per row, vectorised over the batch
    cdf = np.cumsum(p, axis=-1)
    u = rng.random((p.shape[0], 1)) * cdf[:, -1:]
    idx = (cdf <= u).sum(axis=-1)
    # never land on a zero-probability token because of float round-off at the end of the CDF
    last_nonzero = p.shape[-1] - 1 - np.argmax(p[:, ::-1] > 0, axis=-1)
    return np.minimum(idx, last_nonzero)


def entropy(probs):
    """Shannon entropy in nats along the last axis (0 log 0 = 0)."""
    probs = np.asarray(probs, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(probs > 0, -probs * np.log(probs), 0.0)
    return terms.sum(axis=-1)
