"""Per-head attention statistics and a compact JSON export of attention maps.

Attention probabilities come from ``TinyTransformer.forward(idx, return_attn=True)``:
one array ``P`` of shape (B, H, T, T) per layer, with ``P[b, h, i, j]`` the weight
query position ``i`` puts on key position ``j`` (zero for ``j > i``, rows sum to 1).

Every statistic is a per-row quantity averaged over sequences and over query rows
``i >= 1`` (row 0 can only attend to itself, so it carries no information). Each
"mass" statistic comes with the value the same rows would get under *uniform*
causal attention (``1 / (i + 1)`` on every allowed key), so a head can be compared
with a head that ignores content and position entirely.
"""

import numpy as np

WHITESPACE = (" ", "\n")
EXPORT_FORMAT = "tiny-transformer-attention/1"

# Thresholds used by describe_head. A label is only given when a statistic clears
# its threshold; otherwise the head is reported as having no clear pattern.
POSITION_THRESHOLD = 0.5     # mass on one fixed relative position (self, previous, first)
CONTENT_MIN_MASS = 0.3       # mass on a character class (same char, whitespace, word start)
CONTENT_MIN_RATIO = 2.0      # ... and at least this many times the uniform baseline
BROAD_ENTROPY = 0.8          # entropy / ln(i + 1), 1.0 = uniform over the visible prefix


def _rows(T):
    return np.arange(1, T)  # query rows that are averaged


def row_entropy(P, eps=1e-12):
    """Entropy in nats of every attention row: (..., T, T) -> (..., T)."""
    return -(P * np.log(np.maximum(P, eps))).sum(axis=-1)


def mean_distance(P):
    """Expected look-back sum_j P[i, j] (i - j) of every row: (..., T, T) -> (..., T)."""
    T = P.shape[-1]
    dist = np.arange(T)[:, None] - np.arange(T)[None, :]
    return (P * np.maximum(dist, 0)).sum(axis=-1)


def offset_profile(P, max_offset=8):
    """Mean weight on the key exactly d characters back, for d = 0..max_offset.

    P: (N, H, T, T). For each d the mean is over sequences and query rows i >= max(d, 1)
    (rows where key i - d exists). Returns (H, max_offset + 1).
    """
    N, H, T, _ = P.shape
    prof = np.zeros((H, max_offset + 1))
    for d in range(max_offset + 1):
        i = np.arange(max(d, 1), T)
        prof[:, d] = P[:, :, i, i - d].mean(axis=(0, 2))
    return prof


def mass_on(P, keys):
    """Weight each row puts on a set of keys.

    P: (N, H, T, T). keys: boolean (N, T, T), keys[n, i, j] = key j counts for query i.
    Returns (N, H, T).
    """
    return (P * keys[:, None, :, :]).sum(axis=-1)


def uniform_mass(keys):
    """mass_on for uniform causal attention: (allowed keys counted) / (i + 1). (N, T)."""
    T = keys.shape[-1]
    causal = np.tril(np.ones((T, T), dtype=bool))
    return (keys & causal).sum(axis=-1) / np.arange(1, T + 1)


def key_masks(ids, chars):
    """Boolean (N, T, T) key sets used by head_stats, from token ids (N, T)."""
    ids = np.asarray(ids)
    N, T = ids.shape
    i = np.arange(T)[:, None]
    j = np.arange(T)[None, :]
    ws_ids = [k for k, c in enumerate(chars) if c in WHITESPACE]
    is_ws = np.isin(ids, ws_ids)                                   # (N, T)
    after_ws = np.zeros_like(is_ws)
    after_ws[:, 1:] = is_ws[:, :-1]
    shape = (N, T, T)
    return {
        "self": np.broadcast_to(i == j, shape),
        "prev": np.broadcast_to(j == i - 1, shape),
        "first": np.broadcast_to((j == 0) & (i >= j), shape),
        "same_char": (ids[:, :, None] == ids[:, None, :]) & (j < i)[None],
        "whitespace": np.broadcast_to(is_ws[:, None, :], shape) & (j <= i)[None],
        "after_whitespace": np.broadcast_to(after_ws[:, None, :], shape) & (j <= i)[None],
    }


def head_stats(attn, ids, chars):
    """Per-layer, per-head statistics.

    attn: list over layers of (N, H, T, T) attention probabilities for token ids (N, T).
    Returns a list (layers) of lists (heads) of dicts. Mass statistics are paired with
    "<name>_uniform", the value under uniform causal attention on the same rows.
    """
    ids = np.asarray(ids)
    T = ids.shape[1]
    r = _rows(T)
    masks = key_masks(ids, chars)
    log_ctx = np.log(np.arange(1, T + 1))[r]                       # ln(i + 1)
    baselines = {k: float(uniform_mass(m)[:, r].mean()) for k, m in masks.items()}
    out = []
    for P in attn:
        H = P.shape[1]
        ent = row_entropy(P)[:, :, r]                              # (N, H, R)
        dist = mean_distance(P)[:, :, r]
        peak = P.max(axis=-1)[:, :, r]
        masses = {k: mass_on(P, m)[:, :, r] for k, m in masks.items()}
        layer = []
        for h in range(H):
            s = {
                "entropy": float(ent[:, h].mean()),
                "entropy_norm": float((ent[:, h] / log_ctx).mean()),
                "distance": float(dist[:, h].mean()),
                "distance_uniform": float((r / 2).mean()),
                "max_weight": float(peak[:, h].mean()),
            }
            for k in masks:
                s[k] = float(masses[k][:, h].mean())
                s[k + "_uniform"] = baselines[k]
            layer.append(s)
        out.append(layer)
    return out


def describe_head(s):
    """Labels a head only from its measured statistics (see the thresholds above).

    If s has an "offsets" list (offset_profile for this head), a fixed offset d >= 2
    with mean weight >= POSITION_THRESHOLD is labelled too."""
    labels = []
    for key, name in (("prev", "previous character"), ("self", "current character"),
                      ("first", "first position")):
        if s[key] >= POSITION_THRESHOLD:
            labels.append(f"{name} ({s[key]:.2f})")
    for d, w in enumerate(s.get("offsets", [])):
        if d >= 2 and w >= POSITION_THRESHOLD:   # d = 0, 1 are "self" and "prev" above
            labels.append(f"{d} characters back ({w:.2f})")
    for key, name in (("same_char", "same character"), ("whitespace", "whitespace"),
                      ("after_whitespace", "word starts")):
        base = s[key + "_uniform"]
        if s[key] >= CONTENT_MIN_MASS and s[key] >= CONTENT_MIN_RATIO * base:
            labels.append(f"{name} ({s[key]:.2f} vs {base:.2f} uniform)")
    if s["entropy_norm"] >= BROAD_ENTROPY:
        labels.append(f"broad, near-uniform (normalised entropy {s['entropy_norm']:.2f})")
    return labels or ["no clear pattern"]


def export_maps(text, attn, scale=1000):
    """One prompt's attention as JSON-ready data.

    attn: list over layers of (H, T, T) (a single sequence). Weights are stored as
    integers round(P * scale) to keep the file small (divide by scale to recover them,
    error <= 0.5 / scale), and only the causal part is kept: maps[layer][head][i] is
    the list of i + 1 weights on keys 0..i.
    """
    maps = []
    for P in attn:
        q = np.rint(np.asarray(P, dtype=np.float64) * scale).astype(np.int64)
        maps.append([[q[h, i, :i + 1].tolist() for i in range(q.shape[1])] for h in range(q.shape[0])])
    return {"text": text, "tokens": list(text), "maps": maps}


def expand_map(rows, scale=1000):
    """Inverse of the causal-row storage: list of integer rows -> dense (T, T) float array."""
    T = len(rows)
    P = np.zeros((T, T))
    for i, row in enumerate(rows):
        P[i, :len(row)] = np.asarray(row) / scale
    return P


def average_stats(parts):
    """Weighted mean of head_stats results: parts is a list of (weight, stats)."""
    total = sum(w for w, _ in parts)
    first = parts[0][1]
    return [[{k: sum(w * st[l][h][k] for w, st in parts) / total for k in first[l][h]}
             for h in range(len(first[l]))] for l in range(len(first))]
