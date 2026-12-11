"""Print analytic-vs-numerical relative errors for every layer and the full model.

Relative error per tensor: ||a - n|| / (||a|| + ||n||), central differences, eps = 1e-5,
float64. Runs offline in a few seconds.
"""

import numpy as np

from tiny_transformer import (
    GELU, MLP, Block, CausalSelfAttention, Config, LayerNorm, Linear, TinyTransformer,
    check_model, check_module,
)


def row(name, errors):
    worst = max(errors, key=errors.get)
    print(f"| {name} | {len(errors)} | {errors[worst]:.2e} ({worst}) |")


def main():
    rng = np.random.default_rng(0)
    print("| module | tensors checked | max rel. error (tensor) |")
    print("|---|---|---|")
    row("Linear", check_module(Linear(5, 4, rng, std=0.5), rng.standard_normal((2, 3, 5))))
    ln = LayerNorm(6)
    ln.params["gamma"][:] = rng.standard_normal(6)
    ln.params["beta"][:] = rng.standard_normal(6)
    row("LayerNorm", check_module(ln, rng.standard_normal((2, 3, 6))))
    row("GELU", check_module(GELU(), rng.standard_normal((3, 7)) * 2))
    row("CausalSelfAttention (2 heads)", check_module(CausalSelfAttention(8, 2, rng, std=0.5), rng.standard_normal((2, 5, 8))))
    row("MLP", check_module(MLP(6, rng, std=0.5), rng.standard_normal((2, 3, 6))))
    row("Block (pre-norm, residual)", check_module(Block(8, 2, rng, std=0.3), rng.standard_normal((2, 4, 8))))
    for pos in ("learned", "sinusoidal"):
        cfg = Config(vocab_size=7, block_size=6, n_layer=2, n_head=2, n_embd=8, init_std=0.3, pos=pos)
        model = TinyTransformer(cfg)
        r = np.random.default_rng(0)
        idx, tgt = r.integers(0, 7, (2, 5)), r.integers(0, 7, (2, 5))
        row(f"full model + CE loss ({pos} pos, {model.num_params()} params)", check_model(model, idx, tgt))


if __name__ == "__main__":
    main()
