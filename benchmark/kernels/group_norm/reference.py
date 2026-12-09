"""Plain-PyTorch reference for the group-norm op described in task.md.

Same signature and output structure as entry.kernel(). Differentiable with respect to X, W and B through ordinary
autograd. All arithmetic runs in the (promoted) dtype of the inputs, so float64 inputs give a float64 result and float64
gradients; that float64 autograd is the trusted oracle.
"""

import torch


def reference(X, W, B, num_channels, num_groups, eps=1e-6):
    if X.dim() < 3 or X.shape[1] != num_channels:
        raise ValueError(f"X must have shape (N, num_channels, *) with at least one trailing dimension, got {tuple(X.shape)}")
    if num_groups < 1 or num_channels % num_groups != 0:
        raise ValueError(f"num_channels ({num_channels}) must be a positive multiple of num_groups ({num_groups})")
    if tuple(W.shape) != (num_channels,) or tuple(B.shape) != (num_channels,):
        raise ValueError(f"W and B must have shape ({num_channels},), got {tuple(W.shape)} and {tuple(B.shape)}")
    N = X.shape[0]
    Xg = X.reshape(N, num_groups, -1)  # each group: its channels_per_group channels times all trailing positions
    mean = Xg.mean(dim=-1, keepdim=True)
    xc = Xg - mean
    var = (xc * xc).mean(dim=-1, keepdim=True)  # biased variance over the group
    xhat = (xc * torch.rsqrt(var + eps)).reshape(X.shape)
    affine_shape = (1, num_channels) + (1,) * (X.dim() - 2)
    return xhat * W.reshape(affine_shape) + B.reshape(affine_shape)
