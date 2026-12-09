"""Plain-PyTorch reference for the RMS-norm op described in task.md.

Same signature and output structure as entry.kernel(). Differentiable with respect to X and W through ordinary
autograd. `casting_mode` and `in_place` do not change the mathematical function (they select where the op rounds and
where it stores the input gradient), so the reference ignores them. All arithmetic runs in the (promoted) dtype of the
inputs; with float64 inputs its autograd is the trusted oracle.
"""

import torch

_CASTING_MODES = ("llama", "gemma", "none")


def reference(X, W, eps=1e-6, offset=0.0, casting_mode="llama", in_place=True):
    if casting_mode not in _CASTING_MODES:
        raise ValueError(f"casting_mode must be one of {_CASTING_MODES}, got {casting_mode!r}")
    if X.dim() < 1 or X.shape[-1] != W.shape[0] or W.dim() != 1:
        raise ValueError(f"need X (..., H) and W (H,); got {tuple(X.shape)}, {tuple(W.shape)}")
    rstd = torch.rsqrt((X * X).mean(dim=-1, keepdim=True) + eps)
    return X * rstd * (offset + W)
