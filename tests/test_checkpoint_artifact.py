"""Pin the committed Day 2 checkpoint and the exact full-split evaluation.

The checkpoint is the input to the browser demo, so these tests fail if it is
replaced by something with a different shape, vocabulary or behaviour.
"""

from pathlib import Path

import numpy as np
import pytest

from tiny_transformer import CharTokenizer, Config, TinyTransformer, load_checkpoint
from tiny_transformer.evaluate import full_split_loss

CKPT = Path(__file__).resolve().parents[1] / "checkpoints" / "day2_shakespeare.npz"


@pytest.fixture(scope="module")
def day2():
    return load_checkpoint(CKPT)


def test_day2_checkpoint_shape_and_vocab(day2):
    model, tok, meta = day2
    assert CKPT.stat().st_size < 2_000_000
    assert model.num_params() == 112_577
    assert (model.config.n_layer, model.config.n_head, model.config.n_embd, model.config.block_size) == (2, 4, 64, 64)
    assert tok.vocab_size == 65 and tok.chars[0] == "\n" and tok.chars[1] == " "
    assert meta["steps"] == 10_000 and meta["full_val_loss"] == pytest.approx(1.6001, abs=1e-4)


def test_day2_checkpoint_greedy_output_is_stable(day2):
    model, tok, _ = day2
    out = tok.decode(model.generate(tok.encode("ROMEO:"), 40, np.random.default_rng(0), temperature=0)[0])
    assert out == "ROMEO:\nWhat she was the seas that shall be so "


def test_day2_checkpoint_beats_uniform_on_shakespeare_like_text(day2):
    model, tok, _ = day2
    text = "ROMEO:\nWhat light through yonder window breaks?\n\nJULIET:\nO Romeo, Romeo! wherefore art thou Romeo?\n"
    ids = tok.encode(text)
    assert full_split_loss(model, ids, 32) < 2.0  # uniform is ln 65 = 4.17; measured 1.23


def test_full_split_loss_covers_every_window_once():
    """With windows of length T over n*T+1 tokens, the result is the mean over all n*T predictions."""
    model = TinyTransformer(Config(vocab_size=5, block_size=4, n_layer=1, n_head=1, n_embd=8, init_std=0.5))
    ids = np.random.default_rng(0).integers(0, 5, size=4 * 7 + 1)
    expected = np.mean([model.loss(ids[i:i + 4][None], ids[i + 1:i + 5][None])[0] for i in range(0, 28, 4)])
    assert full_split_loss(model, ids, 4, batch_size=3) == pytest.approx(expected, rel=1e-12)
