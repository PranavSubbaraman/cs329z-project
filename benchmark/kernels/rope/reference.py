"""Plain-PyTorch reference for the RoPE op described in task.md.

Same signature and output structure as entry.kernel(). Differentiable with respect to `q` and `k` through ordinary
autograd; `cos` and `sin` are constants. Arithmetic runs in the promoted dtype of the inputs, so float64 inputs give
float64 results and float64 gradients.
"""

import torch


def _rotate(x, c, s, rd):
    # x: (B, H, S, D); c, s: (B or 1, 1, S, rd // 2)
    half = rd // 2
    x1, x2, rest = x[..., :half], x[..., half:rd], x[..., rd:]
    return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s, rest), dim=-1)


def reference(q, k, cos, sin, rotary_dim=None):
    if q.dim() != 4 or k.dim() != 4:
        raise ValueError("q and k must be 4-D (B, H, S, D)")
    B, Hq, S, D = q.shape
    if k.shape[0] != B or k.shape[2] != S or k.shape[3] != D:
        raise ValueError(f"k must be (B, H_kv, S, D) with q's B, S, D; got q {tuple(q.shape)}, k {tuple(k.shape)}")
    if cos.shape != sin.shape:
        raise ValueError("cos and sin must have the same shape")
    if cos.dim() == 2:
        cos, sin = cos.unsqueeze(0), sin.unsqueeze(0)
    if cos.dim() != 3 or cos.shape[1] != S or cos.shape[0] not in (1, B):
        raise ValueError(f"cos/sin must be (S, W), (1, S, W) or (B, S, W); got {tuple(cos.shape)}")
    W = cos.shape[-1]
    rd = min(W, D) if rotary_dim is None else rotary_dim
    if rd % 2 != 0 or not 0 < rd <= D or W < rd // 2:
        raise ValueError(f"rotary width {rd} must be even, in (0, D={D}], with cos/sin width >= {rd // 2}")

    cos, sin = cos.detach(), sin.detach()  # constants: no gradient flows to cos / sin
    c = cos[..., : rd // 2].unsqueeze(1)  # (B or 1, 1, S, rd // 2)
    s = sin[..., : rd // 2].unsqueeze(1)
    return _rotate(q, c, s, rd), _rotate(k, c, s, rd)
