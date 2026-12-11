# tiny-transformer

[![CI](https://github.com/MechStudents2029/tiny-transformer/actions/workflows/ci.yml/badge.svg)](https://github.com/MechStudents2029/tiny-transformer/actions/workflows/ci.yml)
![Python 3.10 | 3.12](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A decoder-only (GPT-style) transformer written from scratch in Python + NumPy,
built to understand attention end to end. No PyTorch, no autograd: every
layer's backward pass is derived by hand (below) and checked against central
finite differences, layer by layer and for the whole model.

Dependencies: `numpy` (runtime) and `pytest` (tests). That's it.

## What's in it

| module | contents |
|---|---|
| `tiny_transformer/layers.py` | `Linear`, `Embedding` (scatter-add backward), sinusoidal positions, `LayerNorm`, `GELU`, `CausalSelfAttention` (multi-head, causal mask), `MLP`, pre-norm `Block` with residuals |
| `tiny_transformer/model.py` | `Config`, `TinyTransformer`: forward, backward, loss, autoregressive `generate`, `attention_maps`, `state_dict` |
| `tiny_transformer/losses.py` | log-softmax and fused softmax cross-entropy (`dZ = (p − y) / N`) |
| `tiny_transformer/optim.py` | `Adam` (bias-corrected, optional decoupled weight decay), global-norm gradient clipping |
| `tiny_transformer/gradcheck.py` | central-difference gradients, per-module and full-model checks |
| `tiny_transformer/data.py` | Tiny Shakespeare downloader, char tokenizer, contiguous train/val split, random-window batches |
| `tiny_transformer/baselines.py` | unigram and bigram cross-entropy baselines |
| `scripts/` | `download_data.py`, `train.py`, `gradcheck_report.py` |

## Architecture

```
idx (B, T) ints
  │
  ├─ token embedding  W_tok[idx]            (B, T, C)
  ├─ + position embedding  W_pos[0..T-1]    (learned, or fixed sinusoidal)
  │
  ├─ N × Block ───────────────────────────────────────────────┐
  │     x = x + Attn(LN1(x))    causal multi-head attention   │
  │     x = x + MLP(LN2(x))     Linear(C,4C) → GELU → Linear  │
  │ ◄─────────────────────────────────────────────────────────┘
  │
  ├─ final LayerNorm
  └─ Linear(C, V) → logits (B, T, V) → softmax cross-entropy vs idx shifted by one
```

Default training config: 2 layers, 4 heads, C = 64, context T = 64,
vocabulary V = 65 characters → 112,577 parameters.

## The math

Notation: one head, one sequence. `Q, K, V ∈ ℝ^{T×D}`, `dX` means ∂L/∂X.

### Scaled dot-product attention, forward

```
S = Q Kᵀ / √D + M          M[i, j] = 0 if j ≤ i, −∞ if j > i   (causal mask)
P = softmax(S)  row-wise    P[i, j] = exp(S[i, j]) / Σ_k exp(S[i, k])
O = P V
```

Why `√D`: if the entries of `q` and `k` are independent with mean 0 and
variance 1, `q·k` has variance `D`. Dividing by `√D` keeps scores at unit
variance so the softmax doesn't saturate into a one-hot (whose gradient is
~0) as the head dimension grows.

The mask is added *before* the softmax: `exp(−∞) = 0`, so position `i` puts
zero weight on every `j > i` and each row still sums to 1. The diagonal is
never masked, so no row is all `−∞`.

### Attention, backward

Step-by-step version with shapes: [docs/attention-gradients.md](docs/attention-gradients.md).

`O = P V` is a matrix product, so

```
dV = Pᵀ dO          dP = dO Vᵀ
```

Softmax Jacobian, for one row `p = softmax(s)`:

```
∂p_j / ∂s_k = p_j (δ_jk − p_k)      i.e.  J = diag(p) − p pᵀ
```

`J` is symmetric, so `ds = J dp = p ⊙ dp − p (pᵀ dp)`, applied to every row:

```
dS = P ⊙ (dP − rowsum(dP ⊙ P))
```

This never builds the `T×T` Jacobian per row. Masked entries have `P = 0`,
so `dS = 0` there: no gradient flows to future positions, with no extra
masking in the backward pass. Then, through `S = Q Kᵀ / √D`:

```
dQ = dS K / √D        dK = dSᵀ Q / √D
```

Multi-head: `Q, K, V` come from one `Linear(C, 3C)`, split into `H` heads of
`D = C / H`; the head outputs are concatenated and mixed by `Linear(C, C)`.
Backward reverses the reshapes and concatenates `dQ, dK, dV` into the
gradient of the fused projection.

A consequence worth knowing: the **key bias gets exactly zero gradient**.
`b_k` adds `q_i · b_k` to every score in row `i`, the same constant across
the row, and softmax is shift-invariant. There is a test for it.

### Layer norm, backward

Forward over the feature axis (size `C`): `μ = mean(x)`, `σ² = var(x)`,
`x̂ = (x − μ) / √(σ² + ε)`, `y = γ ⊙ x̂ + β`.

```
dγ = Σ_positions dy ⊙ x̂        dβ = Σ_positions dy
g  = dy ⊙ γ
dx = ( g − mean(g) − x̂ ⊙ mean(g ⊙ x̂) ) / √(σ² + ε)
```

The two subtracted terms come from `μ` and `σ` depending on every input: the
gradient is projected so it has zero mean and (for ε = 0) is orthogonal to
`x̂`. This is the backward-pass version of the forward invariance: shifting
or scaling a layer norm's input doesn't change its output, so the gradient
has no component in those directions.

### The rest

- Linear `Y = XW + b`: `dW = Xᵀ dY`, `db = Σ dY`, `dX = dY Wᵀ` (leading axes flattened)
- Embedding: scatter-add of `dY` rows into the table rows that were looked up
  (repeated tokens accumulate)
- GELU (tanh form): `y = ½x(1 + tanh u)`, `u = √(2/π)(x + 0.044715x³)`,
  `y' = ½(1 + tanh u) + ½x(1 − tanh²u)·√(2/π)(1 + 3·0.044715x²)`
- Residual `y = x + f(x)`: `dx = dy + f'(x)ᵀ dy` — an identity path through every block
- Softmax cross-entropy on logits: `dZ = (softmax(Z) − Y) / N`, via log-softmax with max-shift
- Adam: `m ← β₁m + (1−β₁)g`, `v ← β₂v + (1−β₂)g²`, `θ ← θ − lr · m̂ / (√v̂ + ε)`
  with bias corrections `m̂ = m/(1−β₁ᵗ)`, `v̂ = v/(1−β₂ᵗ)`

## Quickstart

```bash
git clone https://github.com/MechStudents2029/tiny-transformer
cd tiny-transformer
pip install -e ".[test]"
pytest -q                                  # offline, ~3 s
python scripts/gradcheck_report.py         # per-layer and full-model gradient errors
python scripts/download_data.py            # Tiny Shakespeare, ~1.1 MB, into ./data (gitignored)
python scripts/train.py --steps 3000 --eval-every 500 --json runs/day1.json
```

## Measured results

Measured on Dec 11, 2026 (Python 3.13.5, NumPy 2.5.5, 8-vCPU Intel Xeon, CPU
only). Raw output: [`results/day1_shakespeare.log`](results/day1_shakespeare.log)
and [`.json`](results/day1_shakespeare.json).

**Gradient checks** — `python scripts/gradcheck_report.py`. Float64, central
differences with ε = 1e-5, every entry of every parameter tensor and the
input. Relative error per tensor is `‖a − n‖ / (‖a‖ + ‖n‖)`; the table shows
the worst tensor. Tests require `< 1e-7`.

| module | tensors checked | max rel. error (tensor) |
|---|---|---|
| Linear | 3 | 1.00e-11 (x) |
| LayerNorm | 3 | 3.64e-11 (x) |
| GELU | 1 | 1.76e-11 (x) |
| CausalSelfAttention (2 heads) | 5 | 3.65e-11 (x) |
| MLP | 5 | 3.74e-11 (fc.W) |
| Block (pre-norm, residual) | 13 | 4.36e-11 (attn.qkv.W) |
| full model + CE loss (learned pos, 1927 params) | 30 | 3.23e-10 (blocks.0.attn.proj.b) |
| full model + CE loss (sinusoidal pos, 1879 params) | 29 | 1.68e-10 (blocks.1.ln1.beta) |

**Tiny Shakespeare, character level** — `python scripts/train.py --steps 3000
--eval-every 500 --json runs/day1.json`. 1,115,394 characters, 65 distinct;
first 90% (1,003,854 chars) for training, last 10% (111,540) for
validation. Model: 2 layers, 4 heads, C = 64, T = 64, 112,577 parameters,
float32. Adam lr 3e-3, 100 warmup steps then cosine decay to 3e-4, batch 32
windows × 64 chars, gradient clipping at global norm 1.0, no weight decay,
seed 0. Train/val loss = mean over the same 20 random batches (40,960
predicted characters) each time. Loss is cross-entropy in nats per character.

| step | 0 | 500 | 1000 | 1500 | 2000 | 2500 | 3000 |
|---|---|---|---|---|---|---|---|
| train loss | 4.1885 | 2.0072 | 1.7520 | 1.6516 | 1.5907 | 1.5522 | 1.5348 |
| val loss | 4.1874 | 2.0910 | 1.9232 | 1.8227 | 1.7876 | 1.7461 | **1.7255** |

Against baselines on the same validation text (fit on the training split,
add-one smoothing):

| predictor | val loss (nats/char) |
|---|---|
| uniform over 65 chars (`ln 65`) | 4.1744 |
| unigram (character frequencies) | 3.3473 |
| bigram (previous character) | 2.4819 |
| **tiny-transformer, untrained (step 0)** | 4.1874 |
| **tiny-transformer, 3000 steps** | **1.7255** |

What the numbers say: at initialisation the loss is 4.1874, within 0.013 of
`ln 65` = 4.1744 — the logits start near zero, so the model is close to
uniform, which is the sanity check that init and loss are wired correctly.
After 3000 steps (131.0 s, 43.7 ms/step including evaluations) the
validation loss is 0.76 nats/char below the bigram model, so it is using more
than the previous character. The train–val gap grows from 0.08 at step 500 to
0.19 at step 3000: some memorisation, and the validation text is a different
part of the play collection than the training text.

Sample after 3000 steps (prompt `ROMEO:`, temperature 1.0, seed 0, 300 new
characters, unedited):

```
ROMEO:
Ha! which Aubody go been your hath myself.

SICINIUS:
Confence!
Let God whensellent thumbly
Would thee.

It that three here friender'd thring:
Is those shem the know to hundry, with speak,
And yongue comforthlem: I withou as man!
But servy with robmany, hollow the lan
at thy husblreel, make me; who
```

It has learned the format (speaker names in caps followed by a colon, line
lengths, punctuation) and many real words; the sentences don't mean anything yet.

## Limitations

- CPU NumPy only, single process: ~44 ms per step at this size, so models stay small.
- One training run, one seed; no checkpoints yet, and the sample is from the final weights.
- Character-level tokens only (65-symbol vocabulary), no BPE.
- No dropout, no KV cache for generation (each new character re-runs the full context).
- Validation loss is estimated on 20 random windows, not the full validation split.

## Roadmap

- **Day 1 (this):** model core, hand-written backprop for every layer, gradient
  checks, Adam, a short CPU training run with baselines.
- **Day 2:** train longer, sampling with temperature and top-k, save/load checkpoints.
- **Day 3:** export attention maps per layer/head for visualisation.
- **Day 4:** in-browser demo on Vercel that generates text and shows the attention heads.

## License

MIT
