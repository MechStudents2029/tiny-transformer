"""Save / load a trained model plus its tokenizer in one compressed .npz file.

Layout (all plain arrays, so the file can also be read from JavaScript for the
browser demo without pickle):

    meta        0-d unicode array holding JSON: {"format", "config", "vocab", ...extra}
    p.<name>    one array per parameter, e.g. p.blocks.0.attn.qkv.W

Parameters can be stored as float16 to halve the file size; they are cast back
to the model dtype on load.
"""

import json

import numpy as np

from .data import CharTokenizer
from .model import Config, TinyTransformer

FORMAT = "tiny-transformer/1"


def save_checkpoint(path, model, tokenizer, extra=None, param_dtype=None):
    meta = {"format": FORMAT, "config": model.config_dict(), "vocab": "".join(tokenizer.chars)}
    if extra:
        meta.update(extra)
    arrays = {"meta": np.array(json.dumps(meta))}
    for name, p in model.state_dict().items():
        arrays[f"p.{name}"] = p.astype(param_dtype) if param_dtype else p
    np.savez_compressed(path, **arrays)


def tokenizer_from_vocab(vocab):
    tok = CharTokenizer("")
    tok.chars = list(vocab)
    tok.stoi = {c: i for i, c in enumerate(tok.chars)}
    tok.itos = {i: c for c, i in tok.stoi.items()}
    return tok


def load_checkpoint(path):
    """Returns (model, tokenizer, meta)."""
    with np.load(path, allow_pickle=False) as f:
        meta = json.loads(str(f["meta"]))
        if meta.get("format") != FORMAT:
            raise ValueError(f"unknown checkpoint format {meta.get('format')!r}")
        state = {k[2:]: f[k] for k in f.files if k.startswith("p.")}
    model = TinyTransformer(Config(**meta["config"]))
    missing = {n for n, _, _ in model.named_parameters()} - state.keys()
    if missing:
        raise KeyError(f"checkpoint is missing parameters: {sorted(missing)}")
    model.load_state_dict(state)
    return model, tokenizer_from_vocab(meta["vocab"]), meta
