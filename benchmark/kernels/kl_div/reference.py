"""Plain-PyTorch reference for the KL-divergence loss described in task.md.

Same signature and output structure as entry.kernel(). Differentiable with respect to `input` through ordinary
autograd; `target` is treated as a constant. Arithmetic runs in the (promoted) dtype of the inputs, so float64
inputs give a float64 result and float64 gradients.
"""

import torch

_REDUCTIONS = ("none", "sum", "mean", "batchmean")


def reference(input, target, reduction="batchmean", log_target=False, eps=1e-10):
    if reduction not in _REDUCTIONS:
        raise ValueError(f"reduction must be one of {_REDUCTIONS}, got {reduction!r}")
    if input.dim() != 2 or target.shape != input.shape:
        raise ValueError(f"input and target must both have shape (BT, V), got {tuple(input.shape)} and {tuple(target.shape)}")
    BT, V = input.shape
    t = target.detach()  # constant target: no gradient flows to it

    if log_target:
        loss = torch.exp(t) * (t - input)  # (BT, V)
    else:
        loss = t * (torch.log(torch.clamp(t, min=eps)) - input)  # (BT, V); 0 where t == 0

    if reduction == "none":
        return loss
    total = loss.sum()
    if reduction == "sum":
        return total
    if reduction == "mean":
        return total / (BT * V)
    return total / BT  # batchmean
