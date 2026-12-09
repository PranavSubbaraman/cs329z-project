"""Plain-PyTorch reference for the PolyNorm op described in task.md.

Same signature and output structure as entry.kernel(). Differentiable with respect to `X`, `W` and `B` through
ordinary autograd. Arithmetic runs in the promoted dtype of the inputs, so float64 inputs give a float64 result and
float64 gradients.
"""

import torch


def _norm(u, eps):
    return u * torch.rsqrt((u * u).mean(dim=-1, keepdim=True) + eps)


def reference(X, W, B, eps=1e-6, in_place=True):
    del in_place  # only selects where the backward stores dX; no effect on values
    if W.shape != (3,):
        raise ValueError(f"W must have shape (3,), got {tuple(W.shape)}")
    if B.dim() != 0:
        raise ValueError(f"B must be a 0-d tensor, got shape {tuple(B.shape)}")
    if X.dim() < 1 or X.shape[-1] < 1:
        raise ValueError(f"X must have a non-empty last dimension, got shape {tuple(X.shape)}")
    return W[0] * _norm(X * X * X, eps) + W[1] * _norm(X * X, eps) + W[2] * _norm(X, eps) + B
