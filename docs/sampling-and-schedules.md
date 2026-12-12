# Sampling and the learning-rate schedule

The model outputs logits `z ∈ ℝ^V` for the next character (V = 65). Training only
ever uses `softmax(z)` inside the cross-entropy; generation has to turn the same
logits into a single choice. This note covers how `tiny_transformer/sampling.py`
does that, and why training uses a warmup + cosine learning rate
(`tiny_transformer/schedule.py`).

## Temperature

    p_i(T) = exp(z_i / T) / Σ_j exp(z_j / T)

Dividing the logits by `T` scales every log-probability *difference*:
`log p_i − log p_j = (z_i − z_j) / T`. So

- `T = 1` is the model's own distribution (the one the loss was measured on).
- `T < 1` stretches the gaps: likely characters get likelier, the tail shrinks.
- `T → 0` puts all the mass on `argmax z` (greedy decoding). The code treats
  `T = 0` as exactly that rather than dividing by zero.
- `T → ∞` flattens everything to uniform, `p_i = 1/V`.

**Entropy is monotone in T.** Write `β = 1/T` and `H(β) = −Σ p_i log p_i`. With
`p_i ∝ exp(β z_i)`, a short calculation gives

    dH/dβ = −β · Var_p(z)

The variance of the logits under `p` is ≥ 0 (and > 0 unless all logits that
have mass are equal), so entropy falls as β rises, i.e. **entropy rises with
temperature**, from 0 at `T → 0` to `ln V` (4.17 nats here) at `T → ∞`.
`tests/test_sampling.py::test_entropy_increases_with_temperature` checks
this on random logits, and `scripts/generate.py --show-entropy` prints the mean
per-character entropy of what is actually sampled.

Intuition for text: the validation loss is the average of `−log p(correct char)`
at `T = 1`. Sampling at `T = 1` reproduces the model's mistakes at the rate it
makes them, including low-probability characters that each look harmless but
compound over hundreds of steps into misspellings. Lowering `T` trades
diversity for fewer of those; too low and greedy decoding falls into loops
(the same high-probability phrase forever), because it never takes the
second-best branch that would leave the loop.

**Measured on the Day 2 checkpoint** (`results/day2_samples.log`, prompt
`ROMEO:`, seed 0, 200 characters): mean entropy of the sampled distribution was
0 at T = 0, 0.82 nats at T = 0.5, 1.16 at T = 0.8, 1.35 at T = 1.0 and 1.78 at
T = 1.5. The greedy sample repeats "the seat of the seat of the seas" within
two lines. The T = 1.0 entropy (1.35) is below the validation loss (1.60). That
fits: on its own samples the model is never wrong about which text "really"
came next, while on real text it pays for every surprise.

## Top-k

Keep the `k` largest logits, set the rest to `−∞`, then softmax:

    p_i = exp(z_i/T) / Σ_{j ∈ K} exp(z_j/T)   for i ∈ K (the top k),   0 otherwise

Ratios between kept tokens are unchanged; the removed tail's mass is spread
proportionally over the survivors. `k = 1` is greedy; `k = V` is no-op. The
weakness is that `k` is fixed: when the model is sure (after `"th"`, `"e"` may
have 0.9 of the mass) `k = 20` still admits 19 bad options, and when it is
unsure (start of a word) `k = 20` may cut plausible ones.

## Top-p (nucleus)

Sort the probabilities in decreasing order and keep the **smallest prefix whose
total mass reaches p**, then renormalise. The kept set adapts to the shape of
the distribution: one or two characters in a confident spot, many at a word
boundary. The most likely token is always kept, so `p → 0` becomes greedy. In
the code a token is kept if the mass of the tokens *before* it is still `< p`,
which is exactly that smallest prefix; ties are broken by index (stable sort).

Order of operations in `probs_from_logits`: temperature, then top-k, then
top-p. Applying temperature first matters for top-p, since temperature changes
how much mass the head holds and therefore how many tokens make the nucleus.

## Drawing the sample

`sample` uses inverse-CDF sampling: draw `u ~ U(0, 1)`, return the first index
whose cumulative probability exceeds `u`. It is vectorised over the batch and
clamps to the last non-zero-probability index, so float round-off at the end of
the CDF can never select a token that top-k / top-p removed.

## Learning rate: warmup, then cosine

    warmup (step < W):  η = η_max · (step + 1) / W
    decay:              η = η_max · (r + (1 − r) · ½ (1 + cos(π t))),  t = (step − W) / (S − W)

with `r = 0.1` (the floor is 10% of the peak). Why each part:

- **Warmup.** Adam divides by `√v̂`, its running estimate of the squared
  gradient. In the first steps that estimate rests on only a handful of
  gradients, so update sizes are noisy; at initialisation the attention is also
  near-uniform and the residual stream is tiny, so large first steps can push
  the LayerNorms and logits into a bad region. A short linear ramp (200 of
  10,000 steps on Day 2) costs almost nothing.
- **Cosine decay.** Late in training the loss is limited by gradient *noise*
  (batch of 32 × 64 characters) rather than by distance to a good region. A
  step of size η with noisy gradients settles in a region whose width scales
  with η, so lowering η lets the parameters settle lower. Cosine keeps η near
  the peak for a long time (it is flat at t = 0), then lowers it smoothly, and
  is flat again at the end, with no step changes for Adam's moments to adapt
  to. It also has no extra knobs beyond the floor.
- **Why the floor.** Decaying to exactly 0 wastes the last few hundred steps;
  10% keeps them useful.

`tests/test_sampling.py::test_cosine_schedule_shape` pins the warmup endpoints,
the monotone decay, the midpoint value `η_max (1 + r) / 2` and the floor.
