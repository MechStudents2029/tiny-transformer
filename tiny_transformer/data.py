"""Character-level dataset utilities and the Tiny Shakespeare downloader."""

import hashlib
import os
import urllib.request
from pathlib import Path

import numpy as np

SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)
DEFAULT_DATA_DIR = Path(os.environ.get("TINY_TRANSFORMER_DATA", "data"))


def download_shakespeare(data_dir=DEFAULT_DATA_DIR, url=SHAKESPEARE_URL):
    """Download Tiny Shakespeare (~1.1 MB, public) to data_dir/input.txt if missing."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / "input.txt"
    if not path.exists():
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(path)
    return path


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class CharTokenizer:
    """Maps each distinct character to an integer id (sorted for determinism)."""

    def __init__(self, text):
        self.chars = sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.itos = {i: c for c, i in self.stoi.items()}

    @property
    def vocab_size(self):
        return len(self.chars)

    def encode(self, s):
        return np.array([self.stoi[c] for c in s], dtype=np.int64)

    def decode(self, ids):
        return "".join(self.itos[int(i)] for i in ids)


def train_val_split(ids, val_frac=0.1):
    """Contiguous split: first (1 - val_frac) for training, the tail for validation."""
    n = int(len(ids) * (1 - val_frac))
    return ids[:n], ids[n:]


def get_batch(ids, batch_size, block_size, rng):
    """Random windows: x = ids[i : i+T], y = ids[i+1 : i+T+1] (next-char targets)."""
    starts = rng.integers(0, len(ids) - block_size - 1, size=batch_size)
    offs = np.arange(block_size)
    x = ids[starts[:, None] + offs]
    y = ids[starts[:, None] + offs + 1]
    return x, y
