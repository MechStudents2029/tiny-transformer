import numpy as np
import pytest

from tiny_transformer import (
    GELU, MLP, Block, CausalSelfAttention, Embedding, LayerNorm, Linear,
    check_module, numerical_grad, rel_error, sinusoidal_positions, softmax,
)

TOL = 1e-7


def assert_grads_ok(errors, tol=TOL):
    bad = {k: v for k, v in errors.items() if not v < tol}
    assert not bad, f"gradient check failed: {bad}"


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def test_numerical_grad_matches_known_function():
    x = np.array([1.0, -2.0, 3.0])
    g = numerical_grad(lambda: float(np.sum(x**3)), x)
    np.testing.assert_allclose(g, 3 * x**2, rtol=1e-8)


def test_linear_gradients(rng):
    assert_grads_ok(check_module(Linear(5, 4, rng, std=0.5), rng.standard_normal((2, 3, 5))))


def test_layernorm_gradients(rng):
    ln = LayerNorm(6)
    ln.params["gamma"][:] = rng.standard_normal(6)  # non-trivial gain/shift
    ln.params["beta"][:] = rng.standard_normal(6)
    assert_grads_ok(check_module(ln, rng.standard_normal((2, 3, 6))))


def test_layernorm_output_is_normalised(rng):
    y = LayerNorm(16).forward(rng.standard_normal((4, 16)) * 7 + 3)
    np.testing.assert_allclose(y.mean(-1), 0, atol=1e-12)
    np.testing.assert_allclose(y.var(-1), 1, atol=1e-4)  # eps = 1e-5 shrinks it slightly


def test_gelu_gradients(rng):
    assert_grads_ok(check_module(GELU(), rng.standard_normal((3, 7)) * 2))


def test_attention_gradients(rng):
    attn = CausalSelfAttention(8, 2, rng, std=0.5)
    assert_grads_ok(check_module(attn, rng.standard_normal((2, 5, 8))))


def test_mlp_gradients(rng):
    assert_grads_ok(check_module(MLP(6, rng, std=0.5), rng.standard_normal((2, 3, 6))))


def test_block_gradients(rng):
    assert_grads_ok(check_module(Block(8, 2, rng, std=0.3), rng.standard_normal((2, 4, 8))))


def test_embedding_gradient_accumulates_repeated_ids(rng):
    emb = Embedding(5, 3, rng)
    idx = np.array([[0, 2, 2], [4, 2, 0]])
    r = rng.standard_normal((2, 3, 3))
    emb.forward(idx)
    emb.backward(r)

    def f():
        return float(np.sum(emb.forward(idx) * r))

    assert rel_error(emb.grads["W"], numerical_grad(f, emb.params["W"])) < TOL
    np.testing.assert_allclose(emb.grads["W"][2], r[0, 1] + r[0, 2] + r[1, 1])
    np.testing.assert_allclose(emb.grads["W"][[1, 3]], 0.0)


def test_attention_is_causal(rng):
    attn = CausalSelfAttention(8, 2, rng, std=0.5)
    x = rng.standard_normal((1, 6, 8))
    y1 = attn.forward(x)
    P = attn.att
    np.testing.assert_allclose(P.sum(-1), 1.0, atol=1e-12)
    assert np.all(P[..., np.triu_indices(6, k=1)[0], np.triu_indices(6, k=1)[1]] == 0)
    x2 = x.copy()
    x2[:, 4:] = rng.standard_normal((1, 2, 8))  # change the future
    y2 = attn.forward(x2)
    np.testing.assert_allclose(y1[:, :4], y2[:, :4], atol=1e-12)
    assert not np.allclose(y1[:, 4:], y2[:, 4:])


def test_first_position_attends_only_to_itself(rng):
    attn = CausalSelfAttention(8, 4, rng)
    attn.forward(rng.standard_normal((2, 5, 8)))
    np.testing.assert_allclose(attn.att[:, :, 0, 0], 1.0)


def test_softmax_is_stable_for_huge_logits():
    p = softmax(np.array([[1000.0, 1001.0, -np.inf]]))
    assert np.all(np.isfinite(p))
    np.testing.assert_allclose(p, [[1 / (1 + np.e), np.e / (1 + np.e), 0.0]])


def test_sinusoidal_positions_shape_and_values():
    pe = sinusoidal_positions(10, 8)
    assert pe.shape == (10, 8)
    np.testing.assert_allclose(pe[0, 0::2], 0.0)
    np.testing.assert_allclose(pe[0, 1::2], 1.0)
    np.testing.assert_allclose(pe[3, 0], np.sin(3.0))


def test_key_bias_gradient_is_zero(rng):
    # b_k adds q . b_k to every score in a row; softmax is shift-invariant per row
    attn = CausalSelfAttention(8, 2, rng, std=0.5)
    attn.forward(rng.standard_normal((2, 5, 8)))
    attn.backward(rng.standard_normal((2, 5, 8)))
    db = attn.qkv.grads["b"]
    np.testing.assert_allclose(db[8:16], 0.0, atol=1e-12)
    assert np.abs(db[:8]).max() > 1e-3 and np.abs(db[16:]).max() > 1e-3
