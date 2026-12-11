"""Tests that pin down the identities used in the README / docs derivations."""

import numpy as np
import pytest

from tiny_transformer import CausalSelfAttention, LayerNorm, softmax


@pytest.fixture
def rng():
    return np.random.default_rng(42)


def test_softmax_backward_matches_explicit_jacobian(rng):
    s = rng.standard_normal(6)
    dp = rng.standard_normal(6)
    p = softmax(s)
    J = np.diag(p) - np.outer(p, p)  # dp_j / ds_k = p_j (delta_jk - p_k)
    fast = p * (dp - np.dot(p, dp))
    np.testing.assert_allclose(fast, J.T @ dp, atol=1e-14)
    np.testing.assert_allclose(J, J.T)  # symmetric
    assert abs(fast.sum()) < 1e-14  # no gradient along (1, ..., 1)


def test_attention_score_gradient_rows_sum_to_zero_and_respect_mask(rng):
    attn = CausalSelfAttention(8, 2, rng, std=0.5)
    attn.forward(rng.standard_normal((2, 5, 8)))
    dy = rng.standard_normal((2, 5, 8))
    # recompute dS exactly as backward does, from the cached forward state
    dout = attn._split_heads(attn.proj.backward(dy))
    P = attn.att
    dP = dout @ attn.v.transpose(0, 1, 3, 2)
    dS = P * (dP - (dP * P).sum(-1, keepdims=True))
    np.testing.assert_allclose(dS.sum(-1), 0.0, atol=1e-12)
    iu = np.triu_indices(5, k=1)
    assert np.all(dS[..., iu[0], iu[1]] == 0.0)


def test_attention_input_gradient_is_causal(rng):
    # dL/dx_j may only depend on upstream gradients at positions i >= j
    attn = CausalSelfAttention(8, 2, rng, std=0.5)
    x = rng.standard_normal((1, 6, 8))
    attn.forward(x)
    dy = np.zeros((1, 6, 8))
    dy[0, 2] = rng.standard_normal(8)  # loss only looks at position 2
    dx = attn.backward(dy)
    np.testing.assert_allclose(dx[0, 3:], 0.0, atol=1e-15)
    assert np.abs(dx[0, :3]).max() > 1e-4


def test_layernorm_is_invariant_to_input_shift_and_scale(rng):
    ln = LayerNorm(10, eps=0.0)
    x = rng.standard_normal((3, 10))
    np.testing.assert_allclose(ln.forward(x), ln.forward(5.0 * x - 2.0), atol=1e-12)


def test_layernorm_input_gradient_is_projected(rng):
    # dx has zero mean and is orthogonal to xhat, per row (README: layer norm backward).
    # Orthogonality is exact only for eps = 0, since mean(xhat^2) = var / (var + eps).
    ln = LayerNorm(10, eps=0.0)
    ln.params["gamma"][:] = rng.standard_normal(10)
    ln.forward(rng.standard_normal((4, 10)) * 3 + 1)
    dx = ln.backward(rng.standard_normal((4, 10)))
    np.testing.assert_allclose(dx.mean(-1), 0.0, atol=1e-12)
    np.testing.assert_allclose((dx * ln.xhat).sum(-1), 0.0, atol=1e-10)


def test_sqrt_d_scaling_keeps_score_variance_near_one(rng):
    D = 256
    q = rng.standard_normal((4000, D))
    k = rng.standard_normal((4000, D))
    raw = (q * k).sum(-1)
    assert raw.var() == pytest.approx(D, rel=0.1)
    assert (raw / np.sqrt(D)).var() == pytest.approx(1.0, rel=0.1)
