"""Decoder-only transformer language model (GPT-style), NumPy only."""

from dataclasses import asdict, dataclass

import numpy as np

from .layers import Block, Embedding, LayerNorm, Linear, Module, sinusoidal_positions
from .losses import cross_entropy
from .sampling import sample


@dataclass
class Config:
    vocab_size: int
    block_size: int = 64      # max context length T
    n_layer: int = 2
    n_head: int = 4
    n_embd: int = 64
    pos: str = "learned"      # "learned" or "sinusoidal"
    init_std: float = 0.02
    seed: int = 0
    dtype: str = "float64"


class TinyTransformer(Module):
    """
    idx (B, T) -> token emb + pos emb -> N x Block -> LayerNorm -> Linear -> logits (B, T, V)
    """

    def __init__(self, config: Config):
        super().__init__()
        self.config = c = config
        dtype = np.dtype(c.dtype)
        rng = np.random.default_rng(c.seed)
        # GPT-2 style: scale the residual-branch output projections by 1/sqrt(2 * n_layer)
        proj_std = c.init_std / np.sqrt(2 * c.n_layer)
        self.tok = Embedding(c.vocab_size, c.n_embd, rng, std=c.init_std, dtype=dtype)
        if c.pos == "learned":
            self.pos = Embedding(c.block_size, c.n_embd, rng, std=c.init_std, dtype=dtype)
        elif c.pos == "sinusoidal":
            self.pos = None
            self.pe = sinusoidal_positions(c.block_size, c.n_embd, dtype=dtype)
        else:
            raise ValueError(f"unknown pos encoding {c.pos!r}")
        self.blocks = [
            Block(c.n_embd, c.n_head, rng, std=c.init_std, proj_std=proj_std, dtype=dtype)
            for _ in range(c.n_layer)
        ]
        self.ln_f = LayerNorm(c.n_embd, dtype=dtype)
        self.head = Linear(c.n_embd, c.vocab_size, rng, std=c.init_std, dtype=dtype)

    def children(self):
        ch = {"tok": self.tok}
        if self.pos is not None:
            ch["pos"] = self.pos
        ch.update({f"blocks.{i}": b for i, b in enumerate(self.blocks)})
        ch.update({"ln_f": self.ln_f, "head": self.head})
        return ch

    def num_params(self):
        return sum(p.size for _, p, _ in self.named_parameters())

    def forward(self, idx, return_attn=False):
        """Logits (B, T, V). With return_attn=True, returns (logits, attn) where attn is a
        list with one (B, H, T, T) array of attention probabilities per layer (copies, so a
        later forward pass does not overwrite them). The logits are the same either way."""
        B, T = idx.shape
        assert T <= self.config.block_size, f"sequence length {T} > block_size"
        x = self.tok.forward(idx)
        if self.pos is not None:
            x = x + self.pos.forward(np.arange(T)[None, :].repeat(B, axis=0))
        else:
            x = x + self.pe[:T]
        for blk in self.blocks:
            x = blk.forward(x)
        logits = self.head.forward(self.ln_f.forward(x))
        if return_attn:
            return logits, [blk.attn.att.copy() for blk in self.blocks]
        return logits

    def backward(self, dlogits):
        dx = self.ln_f.backward(self.head.backward(dlogits))
        for blk in reversed(self.blocks):
            dx = blk.backward(dx)
        if self.pos is not None:
            self.pos.backward(dx)
        self.tok.backward(dx)

    def loss(self, idx, targets):
        """Forward + cross-entropy. Returns (loss, dlogits); call backward(dlogits) next."""
        return cross_entropy(self.forward(idx), targets)

    def attention_maps(self):
        """Per-layer attention probabilities from the last forward: list of (B, H, T, T).

        These are views of the layer caches and change on the next forward; use
        forward(idx, return_attn=True) to get copies."""
        return [b.attn.att for b in self.blocks]

    def generate(self, idx, n_new, rng, temperature=1.0, top_k=None, top_p=None):
        """Autoregressive sampling: crop to block_size, take last-position logits, sample.

        temperature=0 is greedy (argmax); top_k / top_p truncate the distribution
        (see tiny_transformer.sampling).
        """
        idx = np.array(idx, dtype=np.int64)
        if idx.ndim == 1:
            idx = idx[None, :]
        for _ in range(n_new):
            ctx = idx[:, -self.config.block_size:]
            logits = self.forward(ctx)[:, -1, :]
            nxt = sample(logits, rng, temperature=temperature, top_k=top_k, top_p=top_p)
            idx = np.concatenate([idx, nxt[:, None]], axis=1)
        return idx

    def state_dict(self):
        return {name: p.copy() for name, p, _ in self.named_parameters()}

    def load_state_dict(self, state):
        for name, p, _ in self.named_parameters():
            p[...] = state[name]

    def config_dict(self):
        return asdict(self.config)
