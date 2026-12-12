import numpy as np
import pytest

from tiny_transformer import (
    CharTokenizer, Config, TinyTransformer, entropy, load_checkpoint, probs_from_logits, sample,
    save_checkpoint, top_k_mask, top_p_filter,
)


def random_logits(shape=(4, 13), seed=0, scale=2.0):
    return np.random.default_rng(seed).standard_normal(shape) * scale


@pytest.mark.parametrize("temperature,top_k,top_p", [
    (1.0, None, None), (0.3, None, None), (2.5, None, None), (1.0, 5, None),
    (0.7, None, 0.9), (0.7, 3, 0.5), (1.0, 1, None), (1.0, None, 1e-9),
])
def test_probabilities_normalise(temperature, top_k, top_p):
    p = probs_from_logits(random_logits(), temperature, top_k, top_p)
    assert np.all(p >= 0)
    np.testing.assert_allclose(p.sum(axis=-1), 1.0, atol=1e-12)


def test_temperature_one_is_plain_softmax():
    z = random_logits()
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    np.testing.assert_allclose(probs_from_logits(z), e / e.sum(-1, keepdims=True), atol=1e-12)


def test_temperature_to_zero_approaches_argmax():
    z = random_logits(seed=1)
    onehot = probs_from_logits(z, temperature=0)
    assert np.array_equal(onehot.argmax(-1), z.argmax(-1)) and np.all(onehot.max(-1) == 1.0)
    # the limit: as T -> 0 the softmax mass concentrates on the argmax
    np.testing.assert_allclose(probs_from_logits(z, temperature=1e-3), onehot, atol=1e-9)
    rng = np.random.default_rng(0)
    for _ in range(20):
        assert np.array_equal(sample(z, rng, temperature=0), z.argmax(-1))


def test_entropy_increases_with_temperature():
    z = random_logits((1, 30), seed=2)[0]
    temps = [0.25, 0.5, 1.0, 2.0, 4.0, 100.0]
    H = [entropy(probs_from_logits(z, t)) for t in temps]
    assert all(a < b for a, b in zip(H, H[1:]))
    assert H[-1] == pytest.approx(np.log(30), abs=1e-3)  # T -> inf: uniform, H = ln V


@pytest.mark.parametrize("k", [1, 2, 5, 12])
def test_top_k_only_samples_among_top_k(k):
    z = random_logits((3, 12), seed=3)
    allowed = np.argsort(-z, axis=-1)[:, :k]
    p = probs_from_logits(z, top_k=k)
    assert np.all((p > 0).sum(-1) == k)
    rng = np.random.default_rng(1)
    draws = np.stack([sample(z, rng, top_k=k) for _ in range(500)])  # (500, 3)
    for row in range(3):
        assert set(draws[:, row]) <= set(allowed[row])
    if k > 1:  # and it does use more than one of them
        assert all(len(set(draws[:, r])) > 1 for r in range(3))


def test_top_k_keeps_relative_probabilities():
    z = random_logits((1, 10), seed=4)
    p_full = probs_from_logits(z)[0]
    p_k = probs_from_logits(z, top_k=4)[0]
    keep = p_k > 0
    np.testing.assert_allclose(p_k[keep], p_full[keep] / p_full[keep].sum(), rtol=1e-12)
    assert np.all(np.isneginf(top_k_mask(z, 4)[0][~keep]))


def test_top_p_keeps_smallest_prefix_reaching_p():
    probs = np.array([[0.5, 0.05, 0.3, 0.15]])
    np.testing.assert_allclose(top_p_filter(probs, 0.5), [[1, 0, 0, 0]])
    np.testing.assert_allclose(top_p_filter(probs, 0.8), [[0.625, 0, 0.375, 0]])  # 0.5+0.3 = 0.8
    np.testing.assert_allclose(top_p_filter(probs, 0.81), [[0.5, 0, 0.3, 0.15]] / np.float64(0.95))
    np.testing.assert_allclose(top_p_filter(probs, 1.0), probs)


def test_sample_matches_distribution():
    z = np.log(np.array([[0.1, 0.6, 0.3]]))
    rng = np.random.default_rng(5)
    draws = np.array([sample(z, rng)[0] for _ in range(20000)])
    freq = np.bincount(draws, minlength=3) / len(draws)
    np.testing.assert_allclose(freq, [0.1, 0.6, 0.3], atol=0.015)


def test_invalid_arguments():
    z = random_logits()
    with pytest.raises(ValueError):
        probs_from_logits(z, temperature=-1)
    with pytest.raises(ValueError):
        probs_from_logits(z, top_k=0)
    with pytest.raises(ValueError):
        probs_from_logits(z, top_p=0.0)


def small_model(**kw):
    cfg = dict(vocab_size=9, block_size=8, n_layer=2, n_head=2, n_embd=16, seed=3, dtype="float32")
    cfg.update(kw)
    return TinyTransformer(Config(**cfg))


def test_checkpoint_round_trip_gives_identical_logits(tmp_path):
    tok = CharTokenizer("abc defgh")
    model = small_model()
    for _, p, _ in model.named_parameters():  # move away from the init so the test means something
        p += np.random.default_rng(0).standard_normal(p.shape).astype(p.dtype) * 0.1
    path = tmp_path / "ckpt.npz"
    save_checkpoint(path, model, tok, extra={"note": "hi"})
    loaded, tok2, meta = load_checkpoint(path)
    x = np.random.default_rng(1).integers(0, 9, size=(3, 8))
    assert np.array_equal(model.forward(x), loaded.forward(x))
    assert tok2.chars == tok.chars and tok2.decode(tok.encode("bad cafe")) == "bad cafe"
    assert meta["note"] == "hi" and meta["config"] == model.config_dict()
    # same weights + same rng -> same generated text
    a = model.generate([0, 1], 10, np.random.default_rng(7), temperature=0.8, top_k=5)
    b = loaded.generate([0, 1], 10, np.random.default_rng(7), temperature=0.8, top_k=5)
    assert np.array_equal(a, b)


def test_float16_checkpoint_is_smaller_and_close(tmp_path):
    tok = CharTokenizer("abc defgh")
    model = small_model()
    save_checkpoint(tmp_path / "f32.npz", model, tok)
    save_checkpoint(tmp_path / "f16.npz", model, tok, param_dtype="float16")
    assert (tmp_path / "f16.npz").stat().st_size < (tmp_path / "f32.npz").stat().st_size
    loaded, _, _ = load_checkpoint(tmp_path / "f16.npz")
    assert all(p.dtype == np.float32 for _, p, _ in loaded.named_parameters())
    x = np.random.default_rng(2).integers(0, 9, size=(2, 8))
    np.testing.assert_allclose(loaded.forward(x), model.forward(x), atol=1e-3)


def test_checkpoint_has_no_pickled_objects(tmp_path):
    path = tmp_path / "ckpt.npz"
    save_checkpoint(path, small_model(), CharTokenizer("abc defgh"))
    with np.load(path, allow_pickle=False) as f:  # would raise if any array were an object array
        assert all(f[k].dtype != object for k in f.files)



def test_cosine_schedule_shape():
    from tiny_transformer import cosine_lr
    lrs = [cosine_lr(s, 1000, 1e-3, warmup=100, min_ratio=0.1) for s in range(1000)]
    assert lrs[0] == pytest.approx(1e-5) and lrs[99] == pytest.approx(1e-3)
    assert all(a < b for a, b in zip(lrs[:100], lrs[1:100]))          # warmup: increasing
    assert all(a >= b for a, b in zip(lrs[100:], lrs[101:]))           # decay: non-increasing
    assert lrs[100 + 450] == pytest.approx(0.55e-3, rel=1e-6)          # halfway: mean of max and floor
    assert lrs[-1] == pytest.approx(1e-4, rel=1e-3)                    # ends at the floor
