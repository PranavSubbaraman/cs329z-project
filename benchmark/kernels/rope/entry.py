"""Entry point under test. Same signature and outputs as reference.reference()."""

import torch


def _private_copy(t):
    # Same shape, strides, dtype and device as t, in fresh memory; differentiable (gradient flows back to t).
    # Liger's RoPE may write its results into the memory of the q / k it receives (see task.md, "Side effects"), so the
    # op gets these copies and the caller's tensors stay unchanged.
    return torch.empty_strided(t.size(), t.stride(), dtype=t.dtype, device=t.device).copy_(t)


def kernel(q, k, cos, sin, rotary_dim=None):
    from liger_kernel.transformers.functional import liger_rope

    return liger_rope(
        _private_copy(q),
        _private_copy(k),
        cos,
        sin,
        position_ids=None,
        unsqueeze_dim=1,
        rotary_dim=rotary_dim,
    )
