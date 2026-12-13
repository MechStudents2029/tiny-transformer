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
from .sampling import entropy, probs_from_logits, sample, top_k_mask, top_p_filter
from .schedule import cosine_lr
from .checkpoint import load_checkpoint, save_checkpoint
from .attention import describe_head, head_stats

__version__ = "0.3.0"

__all__ = [
    "Adam", "Block", "CausalSelfAttention", "CharTokenizer", "Config", "Embedding", "GELU",
    "LayerNorm", "Linear", "MLP", "Module", "TinyTransformer", "bigram_loss", "check_model",
    "check_module", "clip_grad_norm", "cosine_lr", "cross_entropy", "describe_head", "download_shakespeare", "entropy",
    "get_batch", "head_stats", "load_checkpoint", "log_softmax", "numerical_grad", "probs_from_logits",
    "rel_error", "sample", "save_checkpoint", "sinusoidal_positions", "softmax", "top_k_mask",
    "top_p_filter", "train_val_split", "unigram_loss",
]
