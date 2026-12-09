"""Plain-PyTorch reference for the tiled SwiGLU MLP described in task.md.

Same signature and output structure as entry.kernel(). Differentiable with respect to `x` and the three weights
through ordinary autograd. Tiling does not change the math (every position is processed independently), so the
reference applies the MLP to the whole input at once. float64 inputs give a float64 result and float64 gradients.
"""

import torch
import torch.nn.functional as F


def reference(x, gate_weight, up_weight, down_weight, num_shards=None):
    if x.dim() not in (2, 3):
        raise ValueError(f"x must be (S, H) or (B, S, H), got shape {tuple(x.shape)}")
    I, H = gate_weight.shape
    if x.shape[-1] != H or up_weight.shape != (I, H) or down_weight.shape != (H, I):
        raise ValueError("expected gate_weight, up_weight (I, H), down_weight (H, I) and x (..., H)")
    if num_shards is not None and num_shards < 1:
        raise ValueError("num_shards must be None or >= 1")
    gate = F.linear(x, gate_weight)
    up = F.linear(x, up_weight)
    return F.linear(F.silu(gate) * up, down_weight)
