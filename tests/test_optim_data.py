import numpy as np
import pytest

from tiny_transformer import (
    Adam, CharTokenizer, Linear, bigram_loss, clip_grad_norm, get_batch, train_val_split, unigram_loss,
)


def test_adam_first_step_is_lr_times_sign():
    # after one step the bias-corrected update is lr * g / (|g| + eps) ~ lr * sign(g)
    lin = Linear(2, 2, np.random.default_rng(0))
    before = lin.params["W"].copy()
    lin.grads["W"][...] = np.array([[3.0, -0.5], [1e-3, -7.0]])
    Adam(lin.named_parameters(), lr=0.1).step()
    np.testing.assert_allclose(before - lin.params["W"], 0.1 * np.sign(lin.grads["W"]), rtol=1e-4)


def test_adam_minimises_a_quadratic():
    lin = Linear(3, 1, np.random.default_rng(0), std=1.0, bias=False)
    opt = Adam(lin.named_parameters(), lr=0.05)
    for _ in range(500):
        lin.grads["W"][...] = 2 * (lin.params["W"] - 1.5)
        opt.step()
    np.testing.assert_allclose(lin.params["W"], 1.5, atol=1e-3)


def test_clip_grad_norm():
    lin = Linear(2, 2, np.random.default_rng(0))
    lin.grads["W"][...] = 3.0
    lin.grads["b"][...] = 4.0
    norm = clip_grad_norm(list(lin.named_parameters()), 1.0)
    assert norm == pytest.approx(np.sqrt(4 * 9 + 2 * 16))
    total = np.sqrt((lin.grads["W"] ** 2).sum() + (lin.grads["b"] ** 2).sum())
    assert total == pytest.approx(1.0)


def test_tokenizer_round_trip():
    text = "hello, world!\n"
    tok = CharTokenizer(text)
    assert tok.vocab_size == len(set(text))
    assert tok.decode(tok.encode(text)) == text
    assert tok.chars == sorted(tok.chars)


def test_get_batch_targets_are_shifted_inputs():
    ids = np.arange(100)
    x, y = get_batch(ids, 4, 8, np.random.default_rng(0))
    assert x.shape == y.shape == (4, 8)
    np.testing.assert_array_equal(y, x + 1)


def test_train_val_split_is_contiguous():
    tr, va = train_val_split(np.arange(10), 0.2)
    np.testing.assert_array_equal(tr, np.arange(8))
    np.testing.assert_array_equal(va, [8, 9])


def test_baselines_on_synthetic_text():
    # deterministic cycle a->b->c->a: bigram is near-perfect, unigram is ln 3
    ids = np.tile([0, 1, 2], 1000)
    assert unigram_loss(ids, ids, 3) == pytest.approx(np.log(3), abs=1e-3)
    assert bigram_loss(ids, ids, 3) < 0.01
