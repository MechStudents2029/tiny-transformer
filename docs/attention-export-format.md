# Attention export format (`tiny-transformer-attention/1`)

The file the Day 4 browser demo reads: [`results/day3_attention.json`](../results/day3_attention.json),
written by `scripts/export_attention.py` and checked against the checkpoint in CI
(every stored weight within 1/1000 of a fresh export). Plain JSON, no binary
blobs, so it can be fetched and used directly in JavaScript.

## Top level

| key | type | value in the committed file |
|---|---|---|
| `format` | string | `"tiny-transformer-attention/1"` |
| `checkpoint` | string | `"checkpoints/day2_shakespeare.npz"` |
| `n_layer` | int | 2 |
| `n_head` | int | 4 |
| `block_size` | int | 64 (longest prompt the model accepts) |
| `scale` | int | 1000 (weights are stored as `round(p × scale)`) |
| `prompts` | array | 3 entries, below |
| `head_stats` | array, optional | `head_stats[layer][head]`, the objects from `results/day3_head_stats.json` |

## One prompt

| key | type | meaning |
|---|---|---|
| `text` | string | the prompt, e.g. `"ROMEO:\nWhat light through yonder window breaks?"` (47 characters) |
| `tokens` | array of strings | one character per position, `tokens.length == T` |
| `maps` | `int[n_layer][n_head][T][*]` | causal rows: `maps[l][h][i]` has `i + 1` integers, the weights query `i` puts on keys `0..i` |

Only the lower triangle is stored because the causal mask makes everything
above the diagonal exactly 0. That stores `T(T + 1)/2` instead of `T²` weights per head
(80,784 bytes in total for three
prompts of 47, 60 and 42 characters, 8 heads each).

Each stored row sums to `scale` up to rounding: the error per weight is at most
`0.5 / scale`, so a row of length `i + 1` sums to within `0.5 (i + 1)` of 1000
(tested). The first rows of layer 0, head 2 for the ROMEO prompt:

```
[1000]
[970, 30]
[6, 975, 19]
[0, 16, 964, 21]
```

Row 0 is always `[1000]` (the first character can only attend to itself);
from row 1 on, nearly all of this head's weight is one step left of the
diagonal: it is the previous-character head of
[docs/attention-heads.md](attention-heads.md).

## Head statistics

Each `head_stats[l][h]` object has `layer`, `head`, the statistics defined in
[docs/attention-heads.md](attention-heads.md#how-the-statistics-are-computed)
(`entropy`, `entropy_norm`, `distance`, `max_weight`, `self`, `prev`, `first`,
`same_char`, `whitespace`, `after_whitespace`), a `<name>_uniform` baseline for
`distance` and every mass, `offsets` (mean weight `d = 0..8` characters back)
and `labels` (strings from `describe_head`, `["no clear pattern"]` if none apply).

## Decoding in JavaScript

```js
const data = await (await fetch("day3_attention.json")).json();
const { scale } = data;

// dense T×T matrix for one head, zeros above the diagonal
function denseMap(prompt, layer, head) {
  const rows = prompt.maps[layer][head];
  const T = rows.length;
  return rows.map((row, i) =>
    Array.from({ length: T }, (_, j) => (j <= i ? row[j] / scale : 0)));
}

const P = denseMap(data.prompts[0], 0, 2);
console.log(P[5].slice(0, 6), data.head_stats?.[0][2].labels);
```

## Compatibility

Readers should check `format`. A change that breaks this layout gets a new
suffix (`/2`); adding keys does not.
