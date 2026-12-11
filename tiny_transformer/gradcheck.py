"""Finite-difference gradient checking.

Central differences:  df/dx_i ~ (f(x + eps e_i) - f(x - eps e_i)) / (2 eps)
with O(eps^2) truncation error.

Relative error is measured per tensor, ||a - n|| / (||a|| + ||n||) with L2
norms, rather than entry by entry. Entry-wise ratios blow up on gradients that
are exactly zero in theory: e.g. the key bias b_k shifts every score in a
softmax row by the same q . b_k, so dL/db_k = 0 and the ratio of two ~1e-12
round-off values is meaningless.
"""

import numpy as np


def rel_error(a, b, tiny=1e-12):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(a) + np.linalg.norm(b), tiny))


def numerical_grad(f, x, eps=1e-5, indices=None):
    """Numerical gradient of scalar f() w.r.t. array x (perturbed in place).

    ``indices``: optional list of multi-indices to check (others left 0),
    useful for large parameter tensors.
    """
    grad = np.zeros_like(x, dtype=float)
    if indices is None:
        indices = list(np.ndindex(x.shape))
    for i in indices:
        old = x[i]
        x[i] = old + eps
        fp = f()
        x[i] = old - eps
        fm = f()
        x[i] = old
        grad[i] = (fp - fm) / (2.0 * eps)
    return grad


def check_module(module, x, rng=None, eps=1e-5):
    """Compare analytic vs numerical grads for a module's input and params.

    Objective L = sum(module(x) * R) for a fixed random R, so dL/dout = R.
    Returns {name: relative error}; "x" is the input gradient.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    x = np.array(x, dtype=np.float64)
    out = module.forward(x)
    r = rng.standard_normal(out.shape)

    def f():
        return float(np.sum(module.forward(x) * r))

    module.forward(x)
    dx = module.backward(r)
    analytic = {name: g.copy() for name, _, g in module.named_parameters()}
    errors = {"x": rel_error(dx, numerical_grad(f, x, eps))}
    for name, p, _ in module.named_parameters():
        errors[name] = rel_error(analytic[name], numerical_grad(f, p, eps))
    return errors


def check_model(model, idx, targets, eps=1e-5):
    """Gradient check of the full LM loss w.r.t. every parameter tensor."""
    model.zero_grad()
    _, dlogits = model.loss(idx, targets)
    model.backward(dlogits)
    analytic = {name: g.copy() for name, _, g in model.named_parameters()}

    def f():
        return model.loss(idx, targets)[0]

    return {
        name: rel_error(analytic[name], numerical_grad(f, p, eps))
        for name, p, _ in model.named_parameters()
    }
