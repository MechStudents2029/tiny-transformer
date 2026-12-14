# Changelog

## 0.4.0 — 2026-12-14

### Added
- In-browser demo, deployed at https://tiny-transformer-beige.vercel.app (`web/`, Vite +
  plain TypeScript, no backend or ML library): generate from a prompt with temperature /
  top-k / top-p / seed controls, see the next-character distribution, and inspect every
  attention head as a heatmap over the generated text (plus the three Day 3 prompts from
  `results/day3_attention.json`, labelled with their measured head statistics).
- `web/src/model.ts`: the forward pass in float64 TypeScript, operation for operation
  as in `tiny_transformer/model.py`; `web/src/sampling.ts`: the same temperature → top-k →
  top-p order as `tiny_transformer/sampling.py`, inverse-CDF draws, a seeded PRNG.
- `scripts/export_web.py`: the checkpoint as a raw float16 blob (225,154 bytes, lossless)
  plus a JSON manifest (`tiny-transformer-web/1`), a copy of the Day 3 attention file, and
  a NumPy parity fixture.
- Parity measured by vitest against a float64 NumPy model with the same weights: max
  logit difference 4.4e-14 over 3,055 logits, max attention difference 2.4e-15, sampling
  distributions within 1e-9, identical greedy continuations. Last-position gap to the
  float32 model used by `generate.py`: 3.6e-6.
- Speed measured in headless Chrome on the dev box: 15.4 ms per character (about 65
  characters/s) for 500 characters, vs 0.98 ms per character for NumPy float32 on the
  same machine. `web/scripts/check-demo.mjs` is the dependency-free headless check
  (loads the page, generates, checks the attention panel, reports timing).
- Tests: 85 pytest (5 new: the web assets regenerate byte-for-byte, the blob decodes to
  the checkpoint, the fixture matches a fresh NumPy run) and 25 vitest, including the
  three precomputed Day 3 prompts against live TypeScript attention (within the 0.5/1000
  rounding of the stored maps). CI has a `web` job: typecheck, vitest, build, then a headless
  Chrome smoke test of the built page (loads the weights, generates 200 characters, checks
  the attention panel, fails on any page error).

## 0.3.0 — 2026-12-13

### Added
- `TinyTransformer.forward(idx, return_attn=True)` returns `(logits, attn)`, one
  `(B, H, T, T)` copy of the attention probabilities per layer. Logits are identical to
  `forward(idx)`.
- `tiny_transformer/attention.py`: per-row entropy, mean look-back, mass on self /
  previous / first / same-character / whitespace / word-start keys, each with its
  uniform-attention baseline; `head_stats`, threshold-based `describe_head` (reports
  "no clear pattern" when nothing clears a threshold); `export_maps` / `expand_map`.
- `scripts/head_stats.py`: statistics over all 1,742 validation windows
  (`results/day3_head_stats.*`). `scripts/export_attention.py`: maps for three prompts
  to `results/day3_attention.json` (80,784 bytes, format `tiny-transformer-attention/1`)
  and heatmaps to `docs/attention/*.png` when matplotlib is installed (optional extra `viz`).
- `docs/attention-heads.md`: attention-map math, how the statistics are computed,
  measured table and observations. Measured on the Day 2 checkpoint: L0H2 puts 0.888 of
  its weight on the previous character; L1H1 0.381 on word starts (uniform 0.179);
  L1H2 0.386 on whitespace (uniform 0.190); the other five heads have no clear pattern
  under the thresholds.
- `offset_profile`: mean weight on the key exactly `d` characters back. It shows L0H3
  puts 0.652 on `i − 2` (uniform 0.052), so `describe_head` now also labels a fixed
  offset `d ≥ 2` that reaches 0.5; three heads remain without a clear pattern.
- Tests: 76 in total (12 new): rows sum to 1, zero above the diagonal, `return_attn`
  leaves logits unchanged and returns copies, export schema and rounding bound, stats
  on hand-built identity / previous / uniform maps and hand-checked key sets.

## 0.2.0 — 2026-12-12

### Added
- `tiny_transformer/sampling.py`: temperature (T = 0 is exact greedy decoding), top-k,
  top-p (nucleus), vectorised inverse-CDF sampling that never draws a truncated token,
  and `entropy`. `TinyTransformer.generate` takes `temperature`, `top_k`, `top_p`.
- `tiny_transformer/checkpoint.py`: `save_checkpoint` / `load_checkpoint`, weights +
  config + vocabulary in one `.npz` with no pickled objects, optional float16 storage.
- `tiny_transformer/schedule.py`: `cosine_lr` (linear warmup, cosine decay to a floor),
  moved out of `scripts/train.py`; `--min-lr-ratio` flag.
- `tiny_transformer/evaluate.py`: `full_split_loss`, exact loss over every
  non-overlapping window of a split.
- `scripts/generate.py` (with `--show-entropy`) and `scripts/evaluate.py`;
  `train.py --checkpoint --temperatures --top-k --top-p`.
- `checkpoints/day2_shakespeare.npz` (217,036 bytes) for the browser demo.
- Measured Day 2 run (`results/day2_shakespeare.*`): same 112,577-parameter model,
  10,000 steps in 493.1 s on CPU, val loss 1.6020 (Day 1: 1.7255), 1.6001 on the full
  validation split and 1.6000 after the float16 round trip. Samples at T = 0 / 0.5 /
  0.8 / 1.0 / 1.5 and with top-k / top-p in `results/day2_samples.log`.
- `docs/sampling-and-schedules.md`: entropy vs temperature (`dH/dβ = −β Var_p(z)`),
  top-k vs top-p, why warmup + cosine.
- Tests: 64 in total (27 new): normalisation, T → 0 equals argmax, entropy monotone in
  T, top-k support, top-p prefix, empirical sampling frequencies, checkpoint round trip
  with identical logits, the committed checkpoint's shape and greedy output, exact
  full-split loss, schedule shape. CI also generates from the checkpoint.

### Notes
- Greedy (T = 0) samples loop quickly ("the seat of the seat of the seas"), which is
  why the README shows T = 0.5–1.0 and truncated sampling instead.

## 0.1.0 — 2026-12-11

### Added
- Decoder-only transformer in NumPy (`TinyTransformer`): token embeddings, learned or
  sinusoidal positions, pre-norm blocks (causal multi-head self-attention, GELU MLP,
  residuals), final LayerNorm, linear head, softmax cross-entropy, autoregressive
  `generate`, `attention_maps`, `state_dict` / `load_state_dict`.
- Hand-written `backward` for every layer: `Linear`, `Embedding` (scatter-add via one-hot
  matmul), `LayerNorm`, `GELU`, `CausalSelfAttention`, `MLP`, `Block`.
- `Adam` (bias-corrected, optional decoupled weight decay on 2-D tensors) and global-norm
  gradient clipping.
- Finite-difference gradient checks per module and for the full model + loss, using
  per-tensor relative error `‖a − n‖ / (‖a‖ + ‖n‖)`. The key bias has an exactly-zero
  gradient, so entry-wise relative error isn't meaningful there.
- Tiny Shakespeare downloader (data not committed), char tokenizer, contiguous 90/10
  split, random-window batches, unigram/bigram baselines.
- `scripts/train.py`, `scripts/gradcheck_report.py`, `scripts/download_data.py`.
- Measured Day 1 run (`results/day1_shakespeare.*`): 112,577 params, 3000 steps on CPU in
  131.0 s; val loss 4.1874 at step 0 (ln 65 = 4.1744) → 1.7255, against 2.4819 for the
  bigram baseline and 3.3473 for the unigram.
- `docs/attention-gradients.md`: the attention backward pass step by step, with shapes.
- Tests (37, offline): gradient checks, causality of outputs and input gradients, the
  softmax Jacobian identity, layer-norm projection and invariance, √D scaling, Adam,
  data utilities. CI on Python 3.10 and 3.12.

### Fixed during Day 1
- Float32 runs were silently upcast to float64 by NumPy-scalar constants (GELU's
  √(2/π), the 1/√D attention scale). Python floats keep the array dtype, and with
  the one-hot embedding backward this took a training step from ~164 ms to ~44 ms.
