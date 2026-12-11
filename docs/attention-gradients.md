# Backprop through causal self-attention, step by step

This is the derivation behind `CausalSelfAttention.backward` in
[`tiny_transformer/layers.py`](../tiny_transformer/layers.py), written out
one step at a time with the shapes at each step. One head and one sequence;
batch and head axes are just leading dimensions that every matmul broadcasts over.

## Setup

| symbol | shape | meaning |
|---|---|---|
| `X` | T × C | input to the layer (after LayerNorm) |
| `W_qkv`, `b_qkv` | C × 3C, 3C | fused query/key/value projection |
| `Q, K, V` | T × D | one head's slice, `D = C / H` |
| `S` | T × T | scores |
| `P` | T × T | attention probabilities (rows sum to 1) |
| `O` | T × D | head output |
| `W_o`, `b_o` | C × C, C | output projection after concatenating heads |

Forward:

```
[Q | K | V] = X W_qkv + b_qkv                  (split columns, then split into heads)
S = Q Kᵀ / √D + M,   M[i, j] = −∞ for j > i
P = softmax_rows(S)
O = P V
Y = concat_heads(O) W_o + b_o
```

The backward pass receives `dY = ∂L/∂Y` (T × C) and has to return `dX`, plus
gradients for `W_qkv, b_qkv, W_o, b_o`.

## 1. Output projection

A plain linear layer: `dW_o = concat(O)ᵀ dY`, `db_o = Σ_t dY[t]`,
`d concat(O) = dY W_oᵀ`. Split the result back into heads to get `dO` (T × D).

## 2. `O = P V`

For a matrix product `O = A B`: `dA = dO Bᵀ` and `dB = Aᵀ dO`. Check the shapes:

```
dP = dO Vᵀ      (T×D)(D×T) = T×T   ✓
dV = Pᵀ dO      (T×T)(T×D) = T×D   ✓
```

Read `dV` as follows. Value vector `v_j` contributed `P[i, j] v_j` to every
output `o_i` that attended to it, so it collects `Σ_i P[i, j] do_i`. With
causality, `v_j` only receives gradient from positions `i ≥ j`.

## 3. Row-wise softmax

Take one row: `p = softmax(s)`, with `p_j = e^{s_j} / Σ_k e^{s_k}`.

```
∂p_j/∂s_k = p_j (δ_jk − p_k)
```

Derivation: for `k = j`, the quotient rule gives `p_j − p_j²`. For `k ≠ j`,
only the denominator depends on `s_k`, which gives `−p_j p_k`.

As a matrix, `J = diag(p) − p pᵀ`, which is symmetric. Then

```
ds = Jᵀ dp = p ⊙ dp − p (pᵀ dp) = p ⊙ (dp − ⟨p, dp⟩)
```

Applied to every row at once:

```
dS = P ⊙ (dP − rowsum(P ⊙ dP))
```

This is O(T²) per head, the same cost as the forward pass. Building `J`
explicitly would cost O(T³). The test suite checks this formula against the
explicit Jacobian.

Two properties come straight out of the formula:

- **Each row of `dS` sums to zero.** `Σ_k ds_k = ⟨p, dp⟩ − ⟨p, dp⟩ Σ_k p_k = 0`.
  Softmax is invariant to adding a constant to a row, so the gradient has no
  component along `(1, …, 1)`.
- **Masked entries get zero gradient.** `P[i, j] = 0` for `j > i`, so
  `dS[i, j] = 0`. The backward pass needs no explicit mask: the multiplication
  by `P` already applies it. It also doesn't matter whether the mask is `−∞`
  or a very large negative number, as long as `P` ends up being exactly 0.

## 4. Scores `S = Q Kᵀ / √D`

Another matrix product, with a constant factor:

```
dQ = dS K / √D        (T×T)(T×D) = T×D   ✓
dK = dSᵀ Q / √D       (T×T)(T×D) = T×D   ✓
```

Causality again: `dK[j]` collects `Σ_i dS[i, j] q_i` only over `i ≥ j`.
A key is only "asked about" by later or equal queries.

## 5. Back through the fused projection

Merge the heads of `dQ, dK, dV`, concatenate them into `d[Q | K | V]`
(T × 3C) and backprop through the linear layer:
`dW_qkv = Xᵀ d[Q|K|V]`, `db_qkv = Σ_t d[Q|K|V][t]`, `dX = d[Q|K|V] W_qkvᵀ`.

## Why the key bias has zero gradient

The key slice of `b_qkv` adds the same vector `b_k` to every key, so
`S[i, j]` changes by `q_i · b_k / √D`. That amount depends on the row `i`
but not on the column `j`. Since rows of `dS` sum to zero:

```
db_k = Σ_j dK[j] = (1/√D) Σ_j Σ_i dS[i, j] q_i = (1/√D) Σ_i q_i (Σ_j dS[i, j]) = 0
```

Up to round-off, the analytic gradient is exactly 0. A finite-difference
estimate gives something like 1e-12, so an entry-wise relative error
`|a − n| / (|a| + |n|)` comes out near 1 even though both values are correct.
That is why `gradcheck.rel_error` uses a norm over the whole tensor,
`‖a − n‖ / (‖a‖ + ‖n‖)`. `test_key_bias_gradient_is_zero` checks the zero
directly. (PyTorch's `nn.MultiheadAttention` keeps this bias anyway; GPT-2's
fused `c_attn` has it too. It is harmless, it just never learns.)

## Why scale by √D

If `q` and `k` have i.i.d. entries with mean 0 and variance 1, then
`Var(q·k) = Σ_d Var(q_d k_d) = D`. Without the scale, scores grow like `√D`
and the softmax gets close to one-hot. Near a one-hot `p`, `J = diag(p) − ppᵀ`
is close to the zero matrix, so `dS ≈ 0` and attention stops learning.
Dividing by `√D` keeps the scores at unit variance at initialisation.

## Cost

Per head, the forward pass does two T×T×D matmuls (`QKᵀ` and `PV`). The
backward pass does four (`dP`, `dV`, `dQ`, `dK`) plus elementwise work on
T×T. It keeps `P` (T×T per head) from the forward pass, which is also what
`TinyTransformer.attention_maps()` returns for visualisation.
