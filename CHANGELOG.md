# Changelog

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
