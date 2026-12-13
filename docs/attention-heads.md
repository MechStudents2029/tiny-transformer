# Attention heads of the Day 2 model

What each of the 8 attention heads (2 layers × 4 heads) of
`checkpoints/day2_shakespeare.npz` does, measured on the Tiny Shakespeare
validation split. Every number here comes from

```bash
python scripts/head_stats.py checkpoints/day2_shakespeare.npz --json results/day3_head_stats.json
python scripts/export_attention.py checkpoints/day2_shakespeare.npz --stats results/day3_head_stats.json
```

run on Dec 13, 2026 (Python 3.13.5, NumPy 2.5.5, 8-vCPU Intel Xeon, CPU only;
the statistics pass takes about 2.2 s). Raw output:
[`results/day3_head_stats.log`](../results/day3_head_stats.log) and
[`.json`](../results/day3_head_stats.json).

## What an attention map is

For one head in one layer, with head dimension `D = C / H = 16` and a sequence
of `T` characters, the layer computes queries, keys and values `Q, K, V ∈ ℝ^{T×D}`
from the (layer-normed) residual stream and then

```
S = Q Kᵀ / √D + M          M[i, j] = 0 if j ≤ i, −∞ if j > i
P = softmax(S)  row-wise
O = P V
```

`P` is the attention map: `P[i, j]` is how much query position `i` reads from
key position `j`. Three properties follow from the definition and are tested
in `tests/test_attention.py`:

- every row is a probability distribution: `P[i, j] ≥ 0` and `Σ_j P[i, j] = 1`;
- the causal mask makes everything above the diagonal exactly zero
  (`exp(−∞) = 0`), so row `i` is a distribution over the `i + 1` keys `0..i`;
- row 0 is always `[1]`: the first character can only attend to itself.

`TinyTransformer.forward(idx, return_attn=True)` returns `(logits, attn)`,
where `attn[l]` is a `(B, H, T, T)` copy of layer `l`'s `P`. The logits are
bit-for-bit the same as `forward(idx)` (tested).

A map is not the whole story of what a head does: `O = P V` is then mixed by
the output projection and added to the residual stream, so a head can attend
somewhere and write very little. The statistics below describe *where* heads
look, not *what* they move.

## How the statistics are computed

The validation split (last 10% of the text, 111,540 characters) is cut into
its 1,742 non-overlapping 64-character windows, the same windows as
`scripts/evaluate.py`. For every window, layer, head and query row `i ≥ 1`
(row 0 carries no information) the script computes the per-row quantities
below and averages them over all 1,742 × 63 = 109,746 rows. Code:
`tiny_transformer/attention.py`.

| statistic | per row `i` |
|---|---|
| entropy (nats) | `−Σ_j P[i,j] ln P[i,j]` |
| entropy / ln(i+1) | entropy divided by its maximum for that row (1 = uniform over the visible prefix, 0 = one-hot) |
| mean look-back | `Σ_j P[i,j] (i − j)`, in characters |
| max weight | `max_j P[i,j]` |
| self | `P[i, i]` |
| prev char | `P[i, i−1]` |
| first pos | `P[i, 0]`, the first character of the window |
| same char | `Σ P[i,j]` over `j < i` with the same character as position `i` |
| whitespace | `Σ P[i,j]` over `j ≤ i` where character `j` is a space or newline |
| word start | `Σ P[i,j]` over `j ≤ i` where character `j − 1` is a space or newline |

Each mass statistic has a **uniform baseline**: the value the same rows would
get if the head spread its weight evenly, `1 / (i + 1)` on every visible key.
A head that puts 0.39 on whitespace is only interesting if uniform attention
would put much less there (0.19 in this text: 18.9% of validation characters
are spaces or newlines).

Labels are assigned by `describe_head` with fixed thresholds, never by eye:

- a fixed position (self, previous char, first position, or `d ≥ 2`
  characters back from the offset profile below) gets a label if its mass is ≥ 0.5;
- a character class (same char, whitespace, word start) gets a label if its
  mass is ≥ 0.3 **and** at least 2× its uniform baseline;
- normalised entropy ≥ 0.8 is labelled broad / near-uniform;
- anything else is reported as **no clear pattern**.

The thresholds are a choice; the full table is given so other cut-offs can be applied.

## Measured statistics

| head | entropy (nats) | entropy / ln(i+1) | mean look-back | max weight | self | prev char | first pos | same char | whitespace | word start | label |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 1.242 | 0.410 | 2.57 | 0.557 | 0.082 | 0.151 | 0.028 | 0.043 | 0.336 | 0.156 | no clear pattern |
| L0H1 | 1.419 | 0.465 | 3.24 | 0.500 | 0.069 | 0.184 | 0.031 | 0.026 | 0.315 | 0.181 | no clear pattern |
| L0H2 | 0.347 | 0.115 | 1.06 | 0.911 | 0.077 | 0.888 | 0.016 | 0.024 | 0.197 | 0.189 | previous character (0.89) |
| L0H3 | 0.784 | 0.261 | 2.30 | 0.719 | 0.015 | 0.247 | 0.027 | 0.026 | 0.235 | 0.193 | 2 characters back (0.65) |
| L1H0 | 1.851 | 0.591 | 5.62 | 0.425 | 0.116 | 0.153 | 0.036 | 0.029 | 0.139 | 0.178 | no clear pattern |
| L1H1 | 1.781 | 0.570 | 7.24 | 0.454 | 0.113 | 0.128 | 0.050 | 0.027 | 0.216 | 0.381 | word starts (0.38 vs 0.18 uniform) |
| L1H2 | 1.560 | 0.495 | 5.04 | 0.504 | 0.208 | 0.197 | 0.026 | 0.065 | 0.386 | 0.145 | whitespace (0.39 vs 0.19 uniform) |
| L1H3 | 1.706 | 0.547 | 4.96 | 0.462 | 0.163 | 0.169 | 0.033 | 0.037 | 0.220 | 0.167 | no clear pattern |
| uniform | – | 1.000 | 16.00 | – | 0.059 | 0.059 | 0.059 | 0.048 | 0.190 | 0.179 | (reference) |

## Observations

Only what the table supports:

- **L0H2 is a previous-character head.** It puts 0.888 of its weight on
  position `i − 1`, 14.9× the uniform 0.059, with mean look-back 1.06 characters
  and the lowest entropy of all heads (0.347 nats, 0.115 of the maximum). It is
  the only head that clears a positional threshold.
- **Layer 0 is local.** All four layer-0 heads have mean look-back between
  1.06 and 3.24 characters, against 16.0 for uniform attention over a window
  of 64.
- **L0H0 and L0H1** lean towards whitespace (0.336 and 0.315 vs 0.190
  uniform, 1.77× and 1.66×) but stay under the 2× rule. The offset profile
  shows they spread over 2–3 characters back (0.627 and 0.551 on `i − 2` and
  `i − 3` combined) without a single offset reaching 0.5: no clear pattern.
- **L0H3 looks two characters back.** It is peaked (max weight 0.719,
  normalised entropy 0.261), and the first table alone doesn't say where:
  self 0.015 (the lowest of all heads), previous character 0.247. The offset
  profile below does: 0.652 of its weight is on position `i − 2`, 12.5× the
  uniform 0.052. Together with L0H2 (`i − 1`), layer 0 has one head for each of
  the two preceding characters.
- **Layer 1 is broader and looks further back.** Its heads have higher
  entropy (1.560–1.851 nats vs 0.347–1.419 in layer 0) and mean look-back
  4.96–7.24 characters.
- **L1H1 attends to word starts**: 0.381 of its weight on characters that
  follow a space or newline, 2.13× uniform, and it has the longest look-back
  (7.24).
- **L1H2 attends to whitespace**: 0.386 on spaces and newlines, 2.03× uniform.
  It also has the most weight on the current character of any head (0.208).
- **L1H0 and L1H3**: no clear pattern.
- **No head is an attention sink on the first position**: first-position mass
  is 0.016–0.050 for every head, *below* the uniform 0.059.
- **No head copies earlier occurrences of the same character**: the largest
  same-character mass is 0.065 (L1H2) against 0.048 uniform.

## Offset profile

`offset_profile` averages `P[i, i − d]`, the weight on the key exactly `d`
characters back, over every query row where that key exists (`i ≥ max(d, 1)`).
It refines "mean look-back", which can't tell a head that always looks 2 back
from one that splits its weight between 1 and 3 back. Same 1,742 windows:

| head | d=0 | d=1 | d=2 | d=3 | d=4 | d=5 | d=6 | d=7 | d=8 |
|---|---|---|---|---|---|---|---|---|---|
| L0H0 | 0.082 | 0.151 | 0.298 | 0.330 | 0.106 | 0.018 | 0.006 | 0.005 | 0.006 |
| L0H1 | 0.069 | 0.184 | 0.294 | 0.257 | 0.092 | 0.028 | 0.013 | 0.012 | 0.013 |
| L0H2 | 0.077 | **0.888** | 0.025 | 0.000 | 0.000 | 0.000 | 0.002 | 0.002 | 0.000 |
| L0H3 | 0.015 | 0.247 | **0.652** | 0.062 | 0.001 | 0.000 | 0.001 | 0.003 | 0.004 |
| L1H0 | 0.116 | 0.153 | 0.152 | 0.105 | 0.079 | 0.065 | 0.055 | 0.048 | 0.042 |
| L1H1 | 0.113 | 0.128 | 0.098 | 0.084 | 0.071 | 0.062 | 0.058 | 0.052 | 0.046 |
| L1H2 | 0.208 | 0.197 | 0.113 | 0.073 | 0.058 | 0.051 | 0.046 | 0.039 | 0.034 |
| L1H3 | 0.163 | 0.169 | 0.146 | 0.109 | 0.068 | 0.053 | 0.047 | 0.044 | 0.037 |
| uniform | 0.059 | 0.059 | 0.052 | 0.048 | 0.044 | 0.042 | 0.040 | 0.038 | 0.036 |

Layer 0 puts almost nothing beyond 4 characters back (every layer-0 head has
≤ 0.028 at each of `d = 5..8`). Layer 1's profiles decay slowly: at `d = 8` they
are still 0.034–0.046, about the uniform 0.036, so a large share of their
weight sits further back. That is why their mean look-back is 5–7 characters;
for L1H1 and L1H2 the first table shows where much of it goes (word starts and
whitespace).

Caveats: one checkpoint, one seed, character-level text; windows start at
arbitrary characters, so early rows see little context (every row `i ≥ 1` is
weighted equally); the labels depend on the thresholds above.

## Heatmaps

One figure per prompt, rows = query position, columns = key position, colour
= weight from 0 to 1 (written by `scripts/export_attention.py` when matplotlib
is installed). The same maps are in
[`results/day3_attention.json`](../results/day3_attention.json) for the browser demo.

![ROMEO prompt](attention/prompt0.png)
![First Citizen prompt](attention/prompt1.png)
![To be prompt](attention/prompt2.png)
