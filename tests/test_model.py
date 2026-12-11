import numpy as np
import pytest

from tiny_transformer import Adam, Config, TinyTransformer, check_model, cross_entropy, numerical_grad, rel_error

TOL = 1e-7


def tiny_config(**kw):
    base = dict(vocab_size=7, block_size=6, n_layer=2, n_head=2, n_embd=8, init_std=0.3, seed=0)
    base.update(kw)
    return Config(**base)


def test_cross_entropy_gradient():
    rng = np.random.default_rng(1)
    z = rng.standard_normal((2, 3, 5))
    t = rng.integers(0, 5, size=(2, 3))
    _, dz = cross_entropy(z, t)
    assert rel_error(dz, numerical_grad(lambda: cross_entropy(z, t)[0], z)) < 1e-7


def test_cross_entropy_of_uniform_logits_is_log_vocab():
    loss, _ = cross_entropy(np.zeros((4, 3, 11)), np.zeros((4, 3), dtype=int))
    assert loss == pytest.approx(np.log(11))


@pytest.mark.parametrize("pos", ["learned", "sinusoidal"])
def test_full_model_gradients(pos):
    model = TinyTransformer(tiny_config(pos=pos))
    rng = np.random.default_rng(0)
    idx = rng.integers(0, 7, size=(2, 5))
    tgt = rng.integers(0, 7, size=(2, 5))
    errors = check_model(model, idx, tgt)
    bad = {k: v for k, v in errors.items() if not v < TOL}
    assert not bad, bad
    names = set(errors)
    assert ("pos.W" in names) == (pos == "learned")
    assert "blocks.1.attn.qkv.W" in names and "head.W" in names


def test_initial_loss_is_close_to_log_vocab():
    model = TinyTransformer(Config(vocab_size=65, block_size=16, seed=0))
    rng = np.random.default_rng(0)
    idx = rng.integers(0, 65, size=(8, 16))
    loss, _ = model.loss(idx, rng.integers(0, 65, size=(8, 16)))
    assert abs(loss - np.log(65)) < 0.05


def test_param_count_and_names():
    c = Config(vocab_size=65, block_size=64, n_layer=2, n_head=4, n_embd=64)
    m = TinyTransformer(c)
    C, V, T = 64, 65, 64
    per_block = 2 * 2 * C + (C * 3 * C + 3 * C) + (C * C + C) + (C * 4 * C + 4 * C) + (4 * C * C + C)
    expected = V * C + T * C + 2 * per_block + 2 * C + (C * V + V)
    assert m.num_params() == expected


def test_overfits_a_single_batch():
    model = TinyTransformer(Config(vocab_size=5, block_size=8, n_layer=1, n_head=2, n_embd=16, seed=0))
    rng = np.random.default_rng(0)
    x = rng.integers(0, 5, size=(4, 8))
    y = rng.integers(0, 5, size=(4, 8))
    opt = Adam(model.named_parameters(), lr=1e-2)
    first = None
    for _ in range(200):
        loss, d = model.loss(x, y)
        first = loss if first is None else first
        model.backward(d)
        opt.step()
    assert first > 1.5 and loss < 0.05


def test_generate_shape_and_range():
    model = TinyTransformer(tiny_config())
    out = model.generate([1, 2], 10, np.random.default_rng(0))
    assert out.shape == (1, 12)
    assert out.min() >= 0 and out.max() < 7


def test_state_dict_round_trip():
    a = TinyTransformer(tiny_config(seed=0))
    b = TinyTransformer(tiny_config(seed=1))
    b.load_state_dict(a.state_dict())
    idx = np.array([[0, 1, 2, 3]])
    np.testing.assert_array_equal(a.forward(idx), b.forward(idx))


def test_float32_forward_matches_float64():
    a = TinyTransformer(tiny_config(dtype="float64"))
    b = TinyTransformer(tiny_config(dtype="float32"))
    idx = np.array([[0, 1, 2, 3, 4]])
    np.testing.assert_allclose(a.forward(idx), b.forward(idx), atol=1e-5)
