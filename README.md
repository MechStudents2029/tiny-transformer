# tiny-transformer

[![CI](https://github.com/MechStudents2029/tiny-transformer/actions/workflows/ci.yml/badge.svg)](https://github.com/MechStudents2029/tiny-transformer/actions/workflows/ci.yml)
![Python 3.10 | 3.12](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Live demo: [tiny-transformer-beige.vercel.app](https://tiny-transformer-beige.vercel.app)**: the trained model running in your
browser (TypeScript, no server). Type a prompt, generate with temperature / top-k / top-p,
and look at any attention head over the generated text.

[![The demo after generating 300 characters from "ROMEO:" (T = 0.8, top-k 20, top-p 0.95), with layer 0 head 2, the previous-character head, selected](docs/demo.png)](https://tiny-transformer-beige.vercel.app)

A decoder-only (GPT-style) transformer written from scratch in Python + NumPy,
built to understand attention end to end. No PyTorch, no autograd: every
layer's backward pass is derived by hand (below) and checked against central
finite differences, layer by layer and for the whole model.

Dependencies: `numpy` (runtime) and `pytest` (tests). That's it. (`matplotlib`
is optional, only for the Day 3 attention heatmap PNGs.)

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
| `tiny_transformer/sampling.py` | temperature, top-k and top-p (nucleus) truncation, inverse-CDF sampling, entropy |
| `tiny_transformer/schedule.py` | linear warmup + cosine decay learning rate |
| `tiny_transformer/checkpoint.py` | save/load weights + config + vocabulary in one pickle-free `.npz` |
| `tiny_transformer/evaluate.py` | exact loss over a whole split (every non-overlapping window) |
| `tiny_transformer/attention.py` | per-head attention statistics (entropy, look-back, mass on self / previous / same / whitespace characters vs a uniform baseline), threshold-based head labels, compact JSON export of maps |
| `scripts/` | `download_data.py`, `train.py`, `generate.py`, `evaluate.py`, `gradcheck_report.py`, `head_stats.py`, `export_attention.py`, `export_web.py` |
| `checkpoints/day2_shakespeare.npz` | the Day 2 model, float16 weights, 217 KB |
| `results/day3_attention.json` | per-layer, per-head attention maps for 3 prompts + measured head stats, 81 KB (input for the Day 4 demo) |
| `web/` | the browser demo: TypeScript forward pass (`src/model.ts`), sampler (`src/sampling.ts`), attention heatmaps, vitest parity tests against NumPy |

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

# Day 2: generate from the committed checkpoint (no training or data needed)
python scripts/generate.py checkpoints/day2_shakespeare.npz --prompt "ROMEO:" --temperature 0.8 --top-k 20
python scripts/generate.py checkpoints/day2_shakespeare.npz --temperature 0     # greedy
python scripts/evaluate.py checkpoints/day2_shakespeare.npz                    # full val split loss

# Day 3: attention maps and per-head statistics
python scripts/export_attention.py checkpoints/day2_shakespeare.npz            # JSON (+ PNGs if matplotlib)
python scripts/head_stats.py checkpoints/day2_shakespeare.npz                  # needs ./data (validation split)
```

In code: `logits, attn = model.forward(idx, return_attn=True)` gives one
`(B, H, T, T)` array of attention probabilities per layer; the logits are
identical to `model.forward(idx)`.

## In-browser demo (Day 4)

[tiny-transformer-beige.vercel.app](https://tiny-transformer-beige.vercel.app) is a static Vite + TypeScript page: no backend, no ML
library, no API calls. It downloads 332 KB in total (225 KB of weights, the 81 KB Day 3
attention file, 22 KB of HTML/CSS/JS) and computes every forward pass in the tab.

**Weights.** `scripts/export_web.py` turns `checkpoints/day2_shakespeare.npz` into
`web/public/model/day2_shakespeare.bin`, every parameter as raw little-endian float16
concatenated in a fixed order (225,154 bytes = 2 × 112,577), plus a JSON manifest with the
config, the 65-character vocabulary and `{name, shape, offset, size}` per tensor. The
checkpoint already stores float16, so the conversion is lossless and byte-for-byte
reproducible (pytest regenerates it and compares). The browser decodes each half to a
float64 with a 10-line bit decoder.

**Forward pass** (`web/src/model.ts`): the same operations as `tiny_transformer/model.py`
in the same order, in float64 (plain JavaScript numbers):

```
x = W_tok[ids] + W_pos[0..T-1]                       (T, 64)
2 × { h = LN1(x);  q,k,v = split(h W_qkv + b_qkv)    4 heads of 16
      P = softmax(q kᵀ / 4) over keys j ≤ i          causal: the loop stops at j = i
      x += concat_h(P v) W_proj + b_proj
      x += GELU_tanh(LN2(x) W_fc + b_fc) W_mp + b_mp }
logits = LN_f(x) W_head + b_head                     (T, 65)
```

Generation crops the text to the last 64 characters and re-runs the whole window for
each new character. There's no KV cache: with learned absolute positions, every cached key
would change once the window slides. The sampler (`web/src/sampling.ts`) follows
`tiny_transformer/sampling.py`: divide by T, keep the top k, softmax, keep the smallest
prefix whose mass reaches p, then an inverse-CDF draw. A seeded PRNG (mulberry32) means the
same seed and settings give the same text in the browser. It isn't NumPy's generator, so
sampled text differs from `generate.py`, but greedy output is identical.

**Attention panel.** After generating, the page runs one more forward pass with the
attention maps kept and draws the (T × T) map of the chosen layer/head on a canvas,
with thumbnails of all 8 heads. Clicking a character shows where that query looks. The
three Day 3 prompts can also be selected, decoded from `results/day3_attention.json`
(precomputed by NumPy). Each head is labelled with its Day 3 statistics over 1,742
validation windows (e.g. L0H2: "previous character (0.89)").

**Parity with NumPy (measured).** `scripts/export_web.py` also writes
`web/test/fixtures/parity.json` from a float64 NumPy model holding the same float16
weights. `web/test/parity.test.ts` (vitest, in CI) checks:

| check | result |
|---|---|
| all 47 × 65 = 3,055 logits for `"ROMEO:\nWhat light through yonder window breaks?"` | max abs difference 4.4e-14 (limit 1e-9) |
| all 8 attention maps for that prompt | max abs difference 2.4e-15 (limit 1e-12) |
| last-position logits vs the float32 NumPy model that `generate.py` uses | max abs difference 3.6e-6 |
| sampling distributions, 5 temperature / top-k / top-p settings | max abs difference < 1e-9, identical support |
| greedy continuations (80 chars after `"ROMEO:"`, 40 after the prompt above) | identical text |

Where the remaining 1e-14 comes from (summation order, libm), and how it compares with
the float32 model's 1e-5: [docs/browser-inference.md](docs/browser-inference.md).

**Speed (measured).** In headless Chrome on the dev box (8-core Xeon, no GPU), 500
characters at T = 0.8, top-k 20, top-p 0.95 took 15.4 ms of compute per character, about
65 characters/s. The float32 NumPy model takes 0.98 ms per character on the same machine:
NumPy's matrix products use BLAS, and the TypeScript loops are plain scalar code. In the
same run the page was ready (weights fetched and decoded) 358 ms after navigation.

Run it locally:

```bash
python scripts/export_web.py                 # regenerate web/public/model/* and the parity fixture
cd web && npm ci
npm test                                     # vitest: TS forward pass vs NumPy
npm run dev                                  # http://localhost:5173
npm run build && npm run preview &           # then, with google-chrome installed:
node scripts/check-demo.mjs http://localhost:4173/ 500   # headless smoke test + timing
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

### Day 2: a longer run, a checkpoint, and sampling

Measured on Dec 12, 2026, same machine and environment as Day 1. Raw output:
[`results/day2_shakespeare.log`](results/day2_shakespeare.log) and
[`.json`](results/day2_shakespeare.json); samples in
[`results/day2_samples.log`](results/day2_samples.log).

```bash
python scripts/train.py --steps 10000 --eval-every 1000 --warmup 200 --lr 3e-3 --min-lr-ratio 0.1 \
    --temperatures 0,0.5,0.8,1.0 --checkpoint checkpoints/day2_shakespeare.npz \
    --json results/day2_shakespeare.json
```

Same model as Day 1 (2 layers, 4 heads, C = 64, T = 64, **112,577 parameters**,
float32, seed 0, batch 32 × 64) and the same 20 evaluation batches, so the rows
are directly comparable. Only the length changes: **10,000 steps** (3.3× Day 1)
with 200 warmup steps and cosine decay from 3e-3 to 3e-4. Training took
**493.1 s** on CPU (49.3 ms/step including evaluations).

| step | 0 | 1000 | 2000 | 3000 | 4000 | 5000 | 6000 | 7000 | 8000 | 9000 | 10000 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| train loss | 4.1885 | 1.7452 | 1.5947 | 1.5384 | 1.4869 | 1.4564 | 1.4343 | 1.4051 | 1.3866 | 1.3742 | 1.3685 |
| val loss | 4.1874 | 1.9226 | 1.7905 | 1.7354 | 1.6939 | 1.6706 | 1.6498 | 1.6222 | 1.6078 | 1.6089 | **1.6020** |

| predictor | val loss (nats/char) |
|---|---|
| bigram | 2.4819 |
| Day 1, 3000 steps (20-batch estimate) | 1.7255 |
| **Day 2, 10,000 steps (20-batch estimate)** | **1.6020** |
| Day 2, 10,000 steps, **entire** validation split (1,742 windows × 64 chars) | 1.6001 |
| Day 2 checkpoint reloaded with float16 weights (`scripts/evaluate.py`) | 1.6000 |

What changed: val loss dropped by 0.12 nats/char against Day 1 (1.7255 →
1.6020), and the 20-batch estimate agrees with the full-split number to 0.002.
At step 3000 the Day 2 run is slightly *worse* than Day 1's final number (1.7354
vs 1.7255): with a 10,000-step cosine its learning rate is still 2.5e-3 there,
while Day 1 had already decayed to 3e-4. The second half of the run, as the
rate falls from 1.7e-3 to 3e-4, still takes val loss down by 0.069. The train–val gap widened to 0.23 (from 0.19), and val
loss moved only 0.006 over the last 2000 steps, so this model size is close to
done; more steps alone will not buy much.

The checkpoint stores the weights as float16 plus the config and the 65-character
vocabulary in one `.npz` (217,036 bytes, no pickle, so it can be parsed from
JavaScript for the Day 4 browser demo). Rounding to float16 changed the full
validation loss by less than 0.0001.

**Samples from the checkpoint.** Prompt `ROMEO:`, seed 0, 200 new characters,
unedited (`scripts/generate.py ... --show-entropy`). "Entropy" is the mean
entropy in nats of the distribution actually sampled from at each step.

Temperature 0 (greedy), entropy 0: it falls into a loop within two lines.

```
ROMEO:
What she was the seas that shall be so should be
The seat of the seat of the seat of the seats of the seas
That thou shalt be so be so be so should be
The strength to the seat of the seat of the seas
```

Temperature 0.5, entropy 0.82:

```
ROMEO:
Ha' then thou comest thou, the could since of the did country
The world the world of the world.

QUEEN ELIZABETH:
I am dispatience, or thou so long the sensel of your sons,
That the statued of your l
```

Temperature 0.8 with top-k 20 and top-p 0.95, entropy 1.00:

```
ROMEO:
Ha! who woe, thou hast thou shalt country,
Is not for for a carents and whereof.

POMPEY:
Yet, as they do temper think it shall be the strength
Was than every herself, if he sire, and counterfell to 
```

Temperature 1.0, no truncation, entropy 1.35:

```
ROMEO:
Ha! who, takes you all thyself and love,
Shame as excellenance himself:
You's is not substrayst with thee was ardennes
Into frienderer'd withal was take his senses.

ROMEO:
Whose that alone monur tru
```

Temperature 1.5, entropy 1.78: invented words ("gyzion", "espijesty", "MERSET").

All eight settings are in `results/day2_samples.log`. Same weights, only the
sampler changes: low temperature gives real words in loops, high temperature
gives variety and misspellings, and truncation (top-k / top-p) cuts the
low-probability tail that causes most misspellings while keeping most of the
variety. The training-run samples in the JSON use the float32 weights before
saving, so the T = 0.8 and T = 1.0 samples there match these for the first
40–100 characters and then diverge, presumably where float16 rounding shifts
a probability across the random draw.

### Day 3: what the attention heads do

Measured on Dec 13, 2026, same machine and environment. Full write-up with the
definitions, the thresholds and heatmaps: **[docs/attention-heads.md](docs/attention-heads.md)**.
Raw output: [`results/day3_head_stats.log`](results/day3_head_stats.log) and
[`.json`](results/day3_head_stats.json).

`scripts/head_stats.py` runs the Day 2 checkpoint over all 1,742 validation
windows, collects every head's attention map `P = softmax(QKᵀ/√D + M)` and
averages per-row statistics over 109,746 query rows (2.2 s). Each mass is
compared with what uniform causal attention would give on the same rows.

| head | entropy (nats) | mean look-back (chars) | prev char | whitespace | word start | label (from thresholds) |
|---|---|---|---|---|---|---|
| L0H0 | 1.242 | 2.57 | 0.151 | 0.336 | 0.156 | no clear pattern |
| L0H1 | 1.419 | 3.24 | 0.184 | 0.315 | 0.181 | no clear pattern |
| L0H2 | 0.347 | 1.06 | **0.888** | 0.197 | 0.189 | previous character |
| L0H3 | 0.784 | 2.30 | 0.247 | 0.235 | 0.193 | 2 characters back (0.652 on `i − 2`) |
| L1H0 | 1.851 | 5.62 | 0.153 | 0.139 | 0.178 | no clear pattern |
| L1H1 | 1.781 | 7.24 | 0.128 | 0.216 | **0.381** | word starts |
| L1H2 | 1.560 | 5.04 | 0.197 | **0.386** | 0.145 | whitespace |
| L1H3 | 1.706 | 4.96 | 0.169 | 0.220 | 0.167 | no clear pattern |
| uniform attention | – | 16.00 | 0.059 | 0.190 | 0.179 | reference |

What the numbers say: one head (L0H2) is a clean previous-character head, 0.888
of its weight on `i − 1`, and the offset profile in the doc shows L0H3 puts 0.652
on `i − 2`. Layer 0 is local (look-back 1.06–3.24 characters);
layer 1 is broader (entropy 1.56–1.85 nats) and looks 5–7 characters back, with
one head on word starts (2.13× uniform) and one on spaces/newlines (2.03×
uniform). Three of the eight heads have no clear pattern under these
statistics. No head acts as a first-position sink (0.016–0.050 vs 0.059
uniform) and none copies earlier occurrences of the same character.

`scripts/export_attention.py` writes the maps for three prompts to
[`results/day3_attention.json`](results/day3_attention.json) (80,784 bytes:
causal rows only, weights as integers in thousandths; layout and a JavaScript
decoder in [docs/attention-export-format.md](docs/attention-export-format.md))
and one heatmap per prompt to `docs/attention/`:

![attention maps for the ROMEO prompt](docs/attention/prompt0.png)

## Sampling

At each step the model gives logits `z` over the 65 characters. Generation
turns them into one character:

- **Temperature** `p_i ∝ exp(z_i / T)`. It scales every log-probability gap by
  `1/T`. With `β = 1/T`, the entropy satisfies `dH/dβ = −β · Var_p(z) ≤ 0`, so
  entropy rises monotonically with `T`: 0 at `T → 0` (argmax; `T = 0` is
  implemented as exact greedy decoding) and `ln 65 = 4.17` nats at `T → ∞`
  (uniform). The measured entropies above (0 → 0.82 → 1.35 → 1.78) show it.
- **Top-k**: keep the `k` largest logits, renormalise. Ratios among the kept
  tokens stay the same. Fixed `k` is too loose when the model is confident and
  too tight when it is not.
- **Top-p (nucleus)**: sort, keep the smallest prefix whose mass reaches `p`,
  renormalise. The kept set grows and shrinks with the model's uncertainty.
  The top token is always kept.
- Order: temperature, then top-k, then top-p. The draw is an inverse CDF
  (`u ~ U(0,1)`, first index with cumulative probability > `u`), clamped so
  round-off can never pick a removed token.

The derivation of `dH/dβ`, why greedy decoding loops, and the edge cases of
top-p are written out in [`docs/sampling-and-schedules.md`](docs/sampling-and-schedules.md).

## Learning-rate schedule

`η = η_max (t+1)/W` for the first `W` steps, then
`η = η_max (r + (1−r) · ½(1 + cos πt))` with `t` going from 0 to 1 over the
remaining steps and floor `r = 0.1`. Warmup protects the first updates, when
Adam's second-moment estimate rests on only a few gradients. The cosine keeps
the rate near its peak for a long time, then lowers it smoothly. Late in
training the loss is limited by gradient noise, and a smaller step settles
lower. More in [`docs/sampling-and-schedules.md`](docs/sampling-and-schedules.md#learning-rate-warmup-then-cosine).

## Limitations

- CPU NumPy only, single process: ~44–49 ms per step at this size, so models stay small.
- One training run per day, one seed; the checkpoint is the final weights, not the best-val ones.
- Character-level tokens only (65-symbol vocabulary), no BPE.
- No dropout, no KV cache for generation (each new character re-runs the full context).
- The browser forward pass is scalar TypeScript: ~15 ms per character in headless Chrome,
  about 16× slower than NumPy on the same machine.
- The loss curve uses 20 random windows; only the final number is also computed on the full validation split.

## Roadmap

- **Day 1:** model core, hand-written backprop for every layer, gradient
  checks, Adam, a short CPU training run with baselines.
- **Day 2:** 10k-step run (val 1.6020), temperature / top-k / top-p sampling,
  warmup + cosine schedule, float16 `.npz` checkpoints, `generate.py` / `evaluate.py`.
- **Day 3:** per-layer/per-head attention maps (`return_attn=True`), JSON + PNG export,
  measured head statistics and [docs/attention-heads.md](docs/attention-heads.md).
- **Day 4 (this):** [in-browser demo](https://tiny-transformer-beige.vercel.app): the checkpoint as a float16 blob, a TypeScript
  forward pass matching NumPy to 4.4e-14 per logit, sampling controls and attention heatmaps.

## License

MIT
