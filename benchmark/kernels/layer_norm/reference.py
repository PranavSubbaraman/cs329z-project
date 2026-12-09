"""Plain-PyTorch reference for the layer-norm op described in task.md.

Same signature and output structure as entry.kernel(). Differentiable with respect to X, W and B through ordinary
autograd. All arithmetic runs in the (promoted) dtype of the inputs, so float64 inputs give a float64 result and float64
gradients; that float64 autograd is the trusted oracle.
"""

import torch


def reference(X, W, B, eps=1e-6):
    if X.dim() < 1 or X.shape[-1] != W.shape[0] or W.shape != B.shape:
        raise ValueError(f"need X (..., H), W (H,), B (H,); got {tuple(X.shape)}, {tuple(W.shape)}, {tuple(B.shape)}")
    mean = X.mean(dim=-1, keepdim=True)
    xc = X - mean
    var = (xc * xc).mean(dim=-1, keepdim=True)  # biased variance over the last dimension
    return xc * torch.rsqrt(var + eps) * W + B
