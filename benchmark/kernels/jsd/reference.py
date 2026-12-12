"""Plain-PyTorch reference for the generalized Jensen-Shannon divergence loss described in task.md.

Same signature and output structure as entry.kernel(). Differentiable with respect to `input` through ordinary
autograd; `target` is treated as a constant. All arithmetic runs in the dtype of the inputs, so float64 inputs give
a float64 result and float64 gradients.
"""

import math

import torch


def reference(input, target, shift_labels=None, beta=0.5, ignore_index=-100):
    if input.dim() != 2 or target.shape != input.shape:
        raise ValueError(f"input and target must both have shape (BT, V), got {tuple(input.shape)} and {tuple(target.shape)}")
    beta = float(beta)
    if not 0.0 <= beta <= 1.0:
        raise ValueError(f"beta must be in [0, 1], got {beta}")
    log_q = input  # student log-probabilities, Q = exp(log_q)
    log_p = target.detach()  # teacher log-probabilities, P = exp(log_p); constant

    if beta == 0.0:
        # forward KL: KL(P || Q)
        per_elem = log_p.exp() * (log_p - log_q)
    elif beta == 1.0:
        # reverse KL: KL(Q || P)
        per_elem = log_q.exp() * (log_q - log_p)
    else:
        # log M, where M = beta * P + (1 - beta) * Q (elementwise)
        log_m = torch.logaddexp(log_p + math.log(beta), log_q + math.log1p(-beta))
        per_elem = beta * log_p.exp() * (log_p - log_m) + (1.0 - beta) * log_q.exp() * (log_q - log_m)
    per_row = per_elem.sum(dim=-1)  # (BT,)

    if shift_labels is None:
        n_rows = per_row.shape[0]
        total = per_row.sum()
    else:
        keep = shift_labels != ignore_index
        n_rows = int(keep.sum().item())
        total = torch.where(keep, per_row, torch.zeros_like(per_row)).sum()
    # n_rows == 0 (every row ignored) gives a loss of 0 and zero gradients
    return total / max(n_rows, 1)
