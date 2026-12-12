"""Plain-PyTorch reference for the sparsemax op described in task.md.

Same signature and output structure as entry.kernel(). Differentiable with respect to `input` through ordinary
autograd. All arithmetic runs in the dtype of `input`, so a float64 `input` gives a float64 result and float64
gradients.
"""

import torch


def _threshold(z, d):
    """tau(z) along dim d for an already shifted z (see task.md)."""
    n = z.shape[d]
    z_sorted = torch.sort(z, dim=d, descending=True).values
    shape = [1] * z.dim()
    shape[d] = n
    r = torch.arange(1, n + 1, dtype=z.dtype, device=z.device).view(shape)  # 1, 2, ..., n
    in_support = (1 + r * z_sorted) > z_sorted.cumsum(dim=d)  # sorted positions 1..k(z) (a prefix)
    k = in_support.sum(dim=d, keepdim=True)
    return (torch.where(in_support, z_sorted, torch.zeros_like(z_sorted)).sum(dim=d, keepdim=True) - 1) / k


def _check_domain(input, d):
    """task.md, Scope: no entry may lie within float32 rounding of the threshold without being exactly on it.
    Checked in float64 whatever the dtype of the call."""
    x = input.detach().to(torch.float64)
    z = x - x.amax(dim=d, keepdim=True)
    gap = (z - _threshold(z, d)).abs()
    width = torch.clamp(-z.amin(dim=d, keepdim=True), min=1.0)  # max(1, z_(1) - z_(n))
    if bool(((gap > 0) & (gap <= 2.0 ** -22 * width)).any()):
        raise ValueError("input outside the documented domain: an entry lies within float32 rounding of the "
                         "threshold tau (task.md, Scope)")


def reference(input, dim=-1):
    if input.dim() == 0:
        raise ValueError("input must have at least one dimension")
    d = dim if dim >= 0 else dim + input.dim()
    if not 0 <= d < input.dim():
        raise ValueError(f"dim {dim} out of range for a {input.dim()}-D input")
    _check_domain(input, d)

    # z = x - max(x) along `dim`: a per-slice constant shift, which leaves the result unchanged (no gradient flows
    # through it)
    z = input - input.amax(dim=d, keepdim=True).detach()

    tau = _threshold(z, d)

    # relu: an entry with z_i == tau exactly (output 0) is outside the support, also for the gradient
    return torch.relu(z - tau)
