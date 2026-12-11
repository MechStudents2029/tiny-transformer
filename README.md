# tiny-transformer

![Python 3.10 | 3.12](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A decoder-only (GPT-style) transformer written from scratch in Python + NumPy,
built to understand attention end to end. No PyTorch, no autograd: every
layer's backward pass is derived by hand and checked against finite
differences.

**Status: Day 1 in progress.**

## Plan

- Token + positional embeddings, causal multi-head self-attention, layer norm,
  MLP, residual connections, softmax cross-entropy
- Hand-written backprop for every layer, verified with gradient checks
- Adam optimizer, character-level training on Tiny Shakespeare (public, downloaded
  by a script, not committed)
- Measured results only: loss vs. unigram/bigram baselines and generated samples

## License

MIT
