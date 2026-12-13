"""Attention maps: shape and normalisation, the causal mask, return_attn, export, statistics."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from tiny_transformer import Config, TinyTransformer, load_checkpoint
from tiny_transformer.attention import (
    EXPORT_FORMAT, describe_head, expand_map, export_maps, head_stats, key_masks, mass_on,
    mean_distance, row_entropy, uniform_mass,
)

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "checkpoints" / "day2_shakespeare.npz"


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def small():
    model = TinyTransformer(Config(vocab_size=11, block_size=12, n_layer=2, n_head=3, n_embd=12, init_std=0.5))
    idx = np.random.default_rng(1).integers(0, 11, size=(2, 12))
    return model, idx


@pytest.fixture(scope="module")
def day2():
    return load_checkpoint(CKPT)


def test_attention_rows_sum_to_one(small):
    model, idx = small
    _, attn = model.forward(idx, return_attn=True)
    assert len(attn) == 2
    for P in attn:
        assert P.shape == (2, 3, 12, 12)
        assert np.all(P >= 0)
        np.testing.assert_allclose(P.sum(axis=-1), 1.0, atol=1e-12)


def test_attention_is_zero_above_the_diagonal(small):
    model, idx = small
    _, attn = model.forward(idx, return_attn=True)
    upper = np.triu(np.ones((12, 12), dtype=bool), k=1)
    for P in attn:
        assert np.all(P[..., upper] == 0.0)
        assert np.all(P[..., 0, 0] == 1.0)       # the first query can only see itself
        assert np.all(np.diagonal(P, axis1=-2, axis2=-1) > 0)


def test_return_attn_does_not_change_logits(small, day2):
    model, idx = small
    np.testing.assert_array_equal(model.forward(idx), model.forward(idx, return_attn=True)[0])
    m, tok, _ = day2
    x = tok.encode("ROMEO:\nWhat light through yonder window breaks?")[None, :]
    plain = m.forward(x)
    logits, attn = m.forward(x, return_attn=True)
    np.testing.assert_array_equal(plain, logits)
    assert [a.shape for a in attn] == [(1, 4, x.shape[1], x.shape[1])] * 2


def test_returned_maps_are_copies(small):
    model, idx = small
    _, attn = model.forward(idx, return_attn=True)
    snapshot = [a.copy() for a in attn]
    model.forward(idx[:, ::-1].copy())
    for a, s in zip(attn, snapshot):
        np.testing.assert_array_equal(a, s)
    # attention_maps() still gives the cache of the latest pass
    _, again = model.forward(idx, return_attn=True)
    for a, b in zip(again, model.attention_maps()):
        np.testing.assert_array_equal(a, b)


def test_export_schema_and_shapes(day2):
    model, tok, _ = day2
    exp = _load_script("export_attention")
    prompts = ["ROMEO:\nO", "To be, or not to be"]
    data = exp.build_export(model, tok, prompts, "ckpt.npz")
    data = json.loads(json.dumps(data))                     # must survive a JSON round trip
    assert data["format"] == EXPORT_FORMAT
    assert (data["n_layer"], data["n_head"], data["block_size"], data["scale"]) == (2, 4, 64, 1000)
    assert [p["text"] for p in data["prompts"]] == prompts
    for p in data["prompts"]:
        T = len(p["text"])
        assert p["tokens"] == list(p["text"])
        assert len(p["maps"]) == 2 and all(len(layer) == 4 for layer in p["maps"])
        for layer in p["maps"]:
            for rows in layer:
                assert [len(r) for r in rows] == list(range(1, T + 1))
                assert all(isinstance(v, int) and 0 <= v <= 1000 for r in rows for v in r)
                # each row sums to 1 up to rounding (at most 0.5 per stored entry)
                for i, r in enumerate(rows):
                    assert abs(sum(r) - 1000) <= 0.5 * (i + 1) + 1e-9


def test_export_rejects_bad_prompts(day2):
    model, tok, _ = day2
    exp = _load_script("export_attention")
    with pytest.raises(ValueError, match="vocabulary"):
        exp.build_export(model, tok, ["hello {world}"])
    with pytest.raises(ValueError, match="block_size"):
        exp.build_export(model, tok, ["a" * 65])


def test_export_round_trip_error_is_bounded(small):
    model, idx = small
    _, attn = model.forward(idx, return_attn=True)
    entry = export_maps("abcdefghijkl", [a[0] for a in attn], scale=1000)
    for l in range(2):
        for h in range(3):
            P = expand_map(entry["maps"][l][h], 1000)
            assert np.max(np.abs(P - attn[l][0, h])) <= 0.5 / 1000 + 1e-12


# --- statistics on hand-crafted attention -----------------------------------

CHARS = ["\n", " ", "a", "b"]


def _ids(s):
    return np.array([[CHARS.index(c) for c in s]])


def _uniform(T):
    P = np.tril(np.ones((T, T)))
    return P / P.sum(axis=-1, keepdims=True)


def _prev(T):
    P = np.zeros((T, T))
    P[0, 0] = 1
    P[np.arange(1, T), np.arange(T - 1)] = 1
    return P


def test_entropy_and_distance_on_simple_maps():
    T = 6
    np.testing.assert_allclose(row_entropy(np.eye(T)), 0.0, atol=1e-9)
    np.testing.assert_allclose(row_entropy(_uniform(T)), np.log(np.arange(1, T + 1)))
    np.testing.assert_allclose(mean_distance(np.eye(T)), 0.0)
    np.testing.assert_allclose(mean_distance(_prev(T)), [0, 1, 1, 1, 1, 1])
    np.testing.assert_allclose(mean_distance(_uniform(T)), np.arange(T) / 2)


def test_key_masks_by_hand():
    ids = _ids("ab a\nb")
    m = key_masks(ids, CHARS)
    # same character strictly before: position 3 ('a') matches position 0
    assert m["same_char"][0, 3].tolist() == [True, False, False, False, False, False]
    assert m["same_char"][0, 5].tolist() == [False, True, False, False, False, False]
    # whitespace keys visible from query 5: positions 2 (' ') and 4 ('\n')
    assert m["whitespace"][0, 5].tolist() == [False, False, True, False, True, False]
    # word starts (key right after whitespace): positions 3 and 5
    assert m["after_whitespace"][0, 5].tolist() == [False, False, False, True, False, True]
    assert not m["after_whitespace"][0, 2].any()     # causal: query 2 can't see key 3
    np.testing.assert_allclose(uniform_mass(m["whitespace"])[0], [0, 0, 1 / 3, 1 / 4, 2 / 5, 2 / 6])


def test_stats_of_identity_prev_and_uniform_heads():
    s = "ab ab\nba ab"
    ids = _ids(s)
    T = len(s)
    P = np.stack([np.eye(T), _prev(T), _uniform(T)])[None]   # (1, 3 heads, T, T)
    (ident, prev, unif), = head_stats([P], ids, CHARS)
    assert ident["self"] == pytest.approx(1) and ident["entropy"] == pytest.approx(0, abs=1e-9)
    assert ident["distance"] == 0 and ident["max_weight"] == pytest.approx(1)
    assert prev["prev"] == pytest.approx(1) and prev["distance"] == pytest.approx(1)
    assert prev["self"] == 0
    # uniform attention reproduces every uniform baseline exactly
    assert unif["entropy_norm"] == pytest.approx(1)
    assert unif["distance"] == pytest.approx(unif["distance_uniform"])
    for k in ("self", "prev", "first", "same_char", "whitespace", "after_whitespace"):
        assert unif[k] == pytest.approx(unif[k + "_uniform"])
    assert describe_head(prev) == ["previous character (1.00)"]
    assert describe_head(ident) == ["current character (1.00)"]
    assert describe_head(unif)[0].startswith("broad, near-uniform")


def test_same_char_and_whitespace_mass():
    s = "ab a b"
    ids = _ids(s)
    T = len(s)
    # query 3 ('a') puts everything on key 0 ('a'); query 5 ('b') on key 2 (' ')
    P = np.eye(T)
    P[3] = 0
    P[3, 0] = 1
    P[5] = 0
    P[5, 2] = 1
    m = key_masks(ids, CHARS)
    same = mass_on(P[None, None], m["same_char"])[0, 0]
    ws = mass_on(P[None, None], m["whitespace"])[0, 0]
    assert same.tolist() == [0, 0, 0, 1, 0, 0]
    assert ws.tolist() == [0, 0, 1, 0, 1, 1]          # queries 2 and 4 attend to themselves (spaces)


def test_unclear_head_is_reported_as_such():
    s = {"prev": 0.2, "self": 0.2, "first": 0.1, "same_char": 0.1, "same_char_uniform": 0.05,
         "whitespace": 0.3, "whitespace_uniform": 0.2, "after_whitespace": 0.2,
         "after_whitespace_uniform": 0.18, "entropy_norm": 0.5}
    assert describe_head(s) == ["no clear pattern"]


def test_offset_profile_and_offset_label():
    from tiny_transformer.attention import offset_profile
    T = 8
    two_back = np.zeros((T, T))
    two_back[0, 0] = 1
    two_back[1, 0] = 1
    two_back[np.arange(2, T), np.arange(T - 2)] = 1
    P = np.stack([_prev(T), two_back, _uniform(T)])[None]
    prof = offset_profile(P, max_offset=3)
    assert prof.shape == (3, 4)
    np.testing.assert_allclose(prof[0], [0, 1, 0, 0])
    np.testing.assert_allclose(prof[1], [0, 1 / 7, 1, 0])          # row 1 can only reach 1 back
    i = np.arange(1, T)
    np.testing.assert_allclose(prof[2, 0], (1 / (i + 1)).mean())
    s = {"prev": 1 / 7, "self": 0, "first": 1 / 7, "same_char": 0, "same_char_uniform": 0.05,
         "whitespace": 0, "whitespace_uniform": 0.2, "after_whitespace": 0,
         "after_whitespace_uniform": 0.2, "entropy_norm": 0.0, "offsets": prof[1].tolist()}
    assert describe_head(s) == ["2 characters back (1.00)"]
