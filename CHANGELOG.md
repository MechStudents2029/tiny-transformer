# Changelog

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
