"""Transformer building blocks with hand-written backward passes.

Every module follows the same contract:

* ``params``  dict name -> ndarray (trainable, updated in place by the optimizer)
* ``grads``   dict name -> ndarray, same shapes, *overwritten* by ``backward``
* ``forward(x)`` caches whatever ``backward`` needs
* ``backward(dout)`` returns dL/dx and fills ``grads``

Composite modules expose children via ``children()`` so the model can walk
every parameter with a dotted name (``blocks.0.attn.qkv.W``).
Derivations: README "The math" and docs/attention-gradients.md.
"""

import numpy as np


class Module:
    def __init__(self):
        self.params = {}
        self.grads = {}

    def children(self):
        return {}

    def named_parameters(self, prefix=""):
        for name, p in self.params.items():
            yield prefix + name, p, self.grads[name]
        for cname, child in self.children().items():
            yield from child.named_parameters(prefix + cname + ".")

    def zero_grad(self):
        for _, _, g in self.named_parameters():
            g[...] = 0.0


class Linear(Module):
    """y = x W + b over the last axis.  x: (..., n_in) -> (..., n_out).

    Backward (flattening leading axes into N rows):
      dW = X^T dY,  db = sum_rows dY,  dX = dY W^T
    """

    def __init__(self, n_in, n_out, rng, std=0.02, bias=True, dtype=np.float64):
        super().__init__()
        self.params["W"] = (rng.standard_normal((n_in, n_out)) * std).astype(dtype)
        self.grads["W"] = np.zeros_like(self.params["W"])
        self.bias = bias
        if bias:
            self.params["b"] = np.zeros(n_out, dtype=dtype)
            self.grads["b"] = np.zeros_like(self.params["b"])

    def forward(self, x):
        self.x = x
        y = x @ self.params["W"]
        if self.bias:
            y = y + self.params["b"]
        return y

    def backward(self, dy):
        n_in, n_out = self.params["W"].shape
        x2 = self.x.reshape(-1, n_in)
        dy2 = dy.reshape(-1, n_out)
        self.grads["W"][...] = x2.T @ dy2
        if self.bias:
            self.grads["b"][...] = dy2.sum(axis=0)
        return dy @ self.params["W"].T


class Embedding(Module):
    """Lookup table: idx (B, T) int -> (B, T, C).

    Backward is a scatter-add: rows used several times accumulate gradient
    (fancy-index ``+=`` would drop duplicates). For small tables it is done as
    onehot(idx)^T @ dY, a single matmul and much faster than np.add.at.
    """

    def __init__(self, n, dim, rng, std=0.02, dtype=np.float64):
        super().__init__()
        self.params["W"] = (rng.standard_normal((n, dim)) * std).astype(dtype)
        self.grads["W"] = np.zeros_like(self.params["W"])

    def forward(self, idx):
        self.idx = idx
        return self.params["W"][idx]

    def backward(self, dy):
        g = self.grads["W"]
        n, dim = g.shape
        flat = self.idx.reshape(-1)
        dy2 = dy.reshape(-1, dim)
        if flat.size * n <= 1 << 24:
            onehot = np.zeros((flat.size, n), dtype=g.dtype)
            onehot[np.arange(flat.size), flat] = 1.0
            g[...] = onehot.T @ dy2
        else:
            g[...] = 0.0
            np.add.at(g, flat, dy2)
        return None  # integer inputs have no gradient


def sinusoidal_positions(T, dim, dtype=np.float64):
    """Fixed positional encoding from "Attention Is All You Need".

    PE[t, 2i] = sin(t / 10000^(2i/d)),  PE[t, 2i+1] = cos(t / 10000^(2i/d))
    """
    pos = np.arange(T)[:, None]
    i = np.arange(0, dim, 2)[None, :]
    angle = pos / np.power(10000.0, i / dim)
    pe = np.zeros((T, dim), dtype=dtype)
    pe[:, 0::2] = np.sin(angle)
    pe[:, 1::2] = np.cos(angle[:, : dim // 2])
    return pe


class LayerNorm(Module):
    """y = gamma * xhat + beta,  xhat = (x - mu) / sqrt(var + eps), over the last axis.

    Backward with g = dy * gamma and sigma = sqrt(var + eps), means over the
    feature axis:
      dx = (g - mean(g) - xhat * mean(g * xhat)) / sigma
      dgamma = sum(dy * xhat),  dbeta = sum(dy)
    """

    def __init__(self, dim, eps=1e-5, dtype=np.float64):
        super().__init__()
        self.eps = eps
        self.params["gamma"] = np.ones(dim, dtype=dtype)
        self.params["beta"] = np.zeros(dim, dtype=dtype)
        self.grads["gamma"] = np.zeros(dim, dtype=dtype)
        self.grads["beta"] = np.zeros(dim, dtype=dtype)

    def forward(self, x):
        mu = x.mean(axis=-1, keepdims=True)
        var = x.var(axis=-1, keepdims=True)
        self.rstd = 1.0 / np.sqrt(var + self.eps)
        self.xhat = (x - mu) * self.rstd
        return self.params["gamma"] * self.xhat + self.params["beta"]

    def backward(self, dy):
        dim = dy.shape[-1]
        self.grads["gamma"][...] = (dy * self.xhat).reshape(-1, dim).sum(axis=0)
        self.grads["beta"][...] = dy.reshape(-1, dim).sum(axis=0)
        g = dy * self.params["gamma"]
        return self.rstd * (
            g
            - g.mean(axis=-1, keepdims=True)
            - self.xhat * (g * self.xhat).mean(axis=-1, keepdims=True)
        )


class GELU(Module):
    """GELU, tanh approximation (as in GPT-2):

    y = 0.5 x (1 + tanh(u)),  u = c (x + 0.044715 x^3),  c = sqrt(2/pi)
    dy/dx = 0.5 (1 + tanh u) + 0.5 x (1 - tanh^2 u) c (1 + 3 * 0.044715 x^2)
    """

    C = float(np.sqrt(2.0 / np.pi))  # Python float, so float32 inputs stay float32

    def forward(self, x):
        self.x = x
        self.t = np.tanh(self.C * (x + 0.044715 * x * x * x))
        return 0.5 * x * (1.0 + self.t)

    def backward(self, dy):
        x, t = self.x, self.t
        local = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * self.C * (1.0 + 3 * 0.044715 * x * x)
        return dy * local


def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


class CausalSelfAttention(Module):
    """Multi-head causal self-attention.  x: (B, T, C) -> (B, T, C).

    Per head h (dimension D = C / H):
      Q, K, V = split(x W_qkv + b_qkv)
      S = Q K^T / sqrt(D) + M        M[i, j] = -inf for j > i (no peeking ahead)
      P = softmax(S) row-wise
      O = P V,   y = concat_h(O) W_proj + b_proj

    Backward:
      dV = P^T dO,   dP = dO V^T
      dS = P * (dP - rowsum(dP * P))          softmax Jacobian, applied per row
      dQ = dS K / sqrt(D),   dK = dS^T Q / sqrt(D)
    Masked entries have P = 0, so dS = 0 there automatically.
    """

    def __init__(self, dim, n_head, rng, std=0.02, proj_std=None, dtype=np.float64):
        super().__init__()
        assert dim % n_head == 0, "n_embd must be divisible by n_head"
        self.n_head = n_head
        self.head_dim = dim // n_head
        self.qkv = Linear(dim, 3 * dim, rng, std=std, dtype=dtype)
        self.proj = Linear(dim, dim, rng, std=std if proj_std is None else proj_std, dtype=dtype)

    def children(self):
        return {"qkv": self.qkv, "proj": self.proj}

    def _split_heads(self, x):  # (B, T, C) -> (B, H, T, D)
        B, T, _ = x.shape
        return x.reshape(B, T, self.n_head, self.head_dim).transpose(0, 2, 1, 3)

    def _merge_heads(self, x):  # (B, H, T, D) -> (B, T, C)
        B, H, T, D = x.shape
        return x.transpose(0, 2, 1, 3).reshape(B, T, H * D)

    def forward(self, x):
        B, T, C = x.shape
        qkv = self.qkv.forward(x)
        q, k, v = np.split(qkv, 3, axis=-1)
        self.q, self.k, self.v = (self._split_heads(a) for a in (q, k, v))
        scale = 1.0 / float(np.sqrt(self.head_dim))
        s = (self.q @ self.k.transpose(0, 1, 3, 2)) * scale
        mask = np.triu(np.ones((T, T), dtype=bool), k=1)
        s = np.where(mask, -np.inf, s)
        self.att = softmax(s, axis=-1)  # (B, H, T, T); kept for visualisation too
        out = self.att @ self.v
        return self.proj.forward(self._merge_heads(out))

    def backward(self, dy):
        scale = 1.0 / float(np.sqrt(self.head_dim))
        dout = self._split_heads(self.proj.backward(dy))  # dO: (B, H, T, D)
        P = self.att
        dv = P.transpose(0, 1, 3, 2) @ dout
        dP = dout @ self.v.transpose(0, 1, 3, 2)
        dS = P * (dP - (dP * P).sum(axis=-1, keepdims=True))
        dq = (dS @ self.k) * scale
        dk = (dS.transpose(0, 1, 3, 2) @ self.q) * scale
        dqkv = np.concatenate([self._merge_heads(a) for a in (dq, dk, dv)], axis=-1)
        return self.qkv.backward(dqkv)


class MLP(Module):
    """Position-wise feed-forward: Linear(C, 4C) -> GELU -> Linear(4C, C)."""

    def __init__(self, dim, rng, hidden_mult=4, std=0.02, proj_std=None, dtype=np.float64):
        super().__init__()
        self.fc = Linear(dim, hidden_mult * dim, rng, std=std, dtype=dtype)
        self.act = GELU()
        self.proj = Linear(hidden_mult * dim, dim, rng, std=std if proj_std is None else proj_std, dtype=dtype)

    def children(self):
        return {"fc": self.fc, "proj": self.proj}

    def forward(self, x):
        return self.proj.forward(self.act.forward(self.fc.forward(x)))

    def backward(self, dy):
        return self.fc.backward(self.act.backward(self.proj.backward(dy)))


class Block(Module):
    """Pre-norm transformer block:
      x = x + attn(ln1(x))
      x = x + mlp(ln2(x))
    A residual y = x + f(x) backpropagates as dx = dy + df/dx^T dy, so the
    gradient has an identity path straight through every block.
    """

    def __init__(self, dim, n_head, rng, std=0.02, proj_std=None, dtype=np.float64):
        super().__init__()
        self.ln1 = LayerNorm(dim, dtype=dtype)
        self.attn = CausalSelfAttention(dim, n_head, rng, std=std, proj_std=proj_std, dtype=dtype)
        self.ln2 = LayerNorm(dim, dtype=dtype)
        self.mlp = MLP(dim, rng, std=std, proj_std=proj_std, dtype=dtype)

    def children(self):
        return {"ln1": self.ln1, "attn": self.attn, "ln2": self.ln2, "mlp": self.mlp}

    def forward(self, x):
        x = x + self.attn.forward(self.ln1.forward(x))
        x = x + self.mlp.forward(self.ln2.forward(x))
        return x

    def backward(self, dy):
        dx = dy + self.ln2.backward(self.mlp.backward(dy))
        dx = dx + self.ln1.backward(self.attn.backward(dx))
        return dx
