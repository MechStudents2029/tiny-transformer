"""tiny-transformer: a decoder-only transformer from scratch in NumPy."""

from .baselines import bigram_loss, unigram_loss
from .data import CharTokenizer, download_shakespeare, get_batch, train_val_split
from .gradcheck import check_model, check_module, numerical_grad, rel_error
from .layers import (
    GELU, Block, CausalSelfAttention, Embedding, LayerNorm, Linear, MLP, Module,
    sinusoidal_positions, softmax,
)
from .losses import cross_entropy, log_softmax
from .model import Config, TinyTransformer
from .optim import Adam, clip_grad_norm

__version__ = "0.1.0"

__all__ = [
    "Adam", "Block", "CausalSelfAttention", "CharTokenizer", "Config", "Embedding", "GELU",
    "LayerNorm", "Linear", "MLP", "Module", "TinyTransformer", "bigram_loss", "check_model",
    "check_module", "clip_grad_norm", "cross_entropy", "download_shakespeare", "get_batch",
    "log_softmax", "numerical_grad", "rel_error", "sinusoidal_positions", "softmax",
    "train_val_split", "unigram_loss",
]
