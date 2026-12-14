# TypeScript vs NumPy: how close the browser model is, and why

The demo ([tiny-transformer-beige.vercel.app](https://tiny-transformer-beige.vercel.app))
runs `web/src/model.ts`, a second implementation of the forward pass. This note explains
what has to be identical between the two, where the remaining differences come from,
and what the tests measure. All numbers are from `web/test/fixtures/parity.json` and
the vitest run on the committed checkpoint.

## Same inputs: weights are exact

`checkpoints/day2_shakespeare.npz` stores float16. `scripts/export_web.py` copies those
16-bit patterns unchanged into `web/public/model/day2_shakespeare.bin` and the browser
decodes each one to a JavaScript number (float64). Every float16 value is exactly
representable in float64, so both sides start from bit-identical weights (pytest checks
the decoded blob equals the checkpoint, vitest checks the decoder on known bit patterns,
including subnormals and ±∞).

## Same arithmetic: float64 on both sides

The reference in the fixture is the same float16 weights loaded into a float64 NumPy
model (`Config(dtype="float64")`), not the float32 model `scripts/generate.py` uses.
JavaScript has no float32 arithmetic for plain numbers, so float64 is the natural match.
With identical inputs and precision, what can still differ:

1. **Summation order.** NumPy's `x @ W` goes to BLAS, which blocks and vectorises the
   dot products; `linear()` in TypeScript adds the 64 (or 256) products in index order.
   Floating-point addition isn't associative, so results differ in the last bits. As a
   scale: for a random 64 × 64 by 64 × 192 product, NumPy's `@` and a row-by-row
   accumulation differ by up to 1.2e-14.
2. **Elementary functions.** `Math.exp`, `Math.tanh` and `Math.sqrt` vs NumPy's
   versions. `sqrt` is correctly rounded everywhere; `exp` and `tanh` can differ by an
   ulp or so between libraries.

Nothing else differs: same operation order per layer (pre-norm blocks, scale `1/√16`
applied after the dot product, max-subtracted softmax, tanh GELU, `ε = 1e-5` inside the
square root, population variance).

## Measured agreement

| quantity | max abs difference |
|---|---|
| logits, all 47 positions × 65 characters of `"ROMEO:\nWhat light through yonder window breaks?"` | 4.4e-14 |
| attention probabilities, 2 layers × 4 heads × lower triangle | 2.4e-15 |
| sampling distributions (5 temperature / top-k / top-p settings) | < 1e-9 (test limit), same support |
| greedy continuations, 80 and 40 characters | identical text |

The logits span −17.8 to 21.7, and float64 machine epsilon times the largest logit is
4.8e-15, so 4.4e-14 is about 9 units of the last place after two transformer blocks of
reordered sums. The vitest limit is 1e-9, which leaves room for other JavaScript engines
and BLAS builds while still catching any real bug: a wrong scale, a missing bias or an
off-by-one in the causal mask moves logits by 1e-3 or more.

## The float32 model is the bigger gap

`generate.py` computes in float32 (the checkpoint's training dtype). Against it, the
browser's logits differ by up to 1.07e-5 over all positions of the same prompt (3.6e-6 at
the last position), about 2.5 × 10⁸ times the TypeScript–NumPy float64 gap. In
probabilities that is 1.1e-7 at the last position, far below anything sampling can
notice. So for a given set of random numbers, the browser, the float64 NumPy model and the
float32 CLI pick the same character except in near-ties.

The demo's sampled text still differs from `generate.py` for the same seed, because the
browser draws its uniforms from mulberry32 rather than NumPy's PCG64. Greedy decoding uses
no random numbers, and there the outputs are identical (tested).

## Regenerating the fixture

```bash
python scripts/export_web.py      # weights blob + manifest + parity.json
pytest tests/test_web_export.py   # blob is byte-identical, fixture matches a fresh NumPy run
cd web && npm test                # TypeScript vs the fixture
```

The fixture is regenerated rather than hand-edited. pytest compares a fresh NumPy run to
the committed file within 1e-10, so a change to the Python model that isn't carried over
to `model.ts` fails one suite or the other.
