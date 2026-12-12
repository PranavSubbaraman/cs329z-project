# Kernel `rope`: rotary position embedding (Liger-Kernel)

Liger-Kernel's Triton rotary position embedding (RoPE) for attention: the query and key heads are rotated by
position-dependent angles, in the HuggingFace Llama / Mistral (`rotate_half`) convention, optionally on only the
leading part of each head (partial rotary). Tensors are on CPU (Triton interpreter, `TRITON_INTERPRET=1`) or CUDA.

## Entry point and implementation
- `task/entry.py: kernel(q, k, cos, sin, rotary_dim=None)` calls
  `liger_kernel.transformers.functional.liger_rope(q2, k2, cos, sin, position_ids=None, unsqueeze_dim=1,
  rotary_dim=rotary_dim)`, which calls the autograd function `LigerRopeFunction`. `q2` and `k2` are private copies
  of `q` and `k` with the same shape, strides, dtype and device (`torch.empty_strided(...).copy_(...)`, which is
  differentiable, so gradients flow back to `q` and `k`); see "Side effects" for why.
- Source: `liger/src/liger_kernel/ops/rope.py` (Triton kernel `_triton_rope`, host code `rope_forward` /
  `rope_backward` / `_resolve_rotary_dim`, `LigerRopeFunction`) and
  `liger/src/liger_kernel/transformers/functional.py` (`liger_rope`). The model-facing wrapper
  `liger_rotary_pos_emb` (`liger/src/liger_kernel/transformers/rope.py`) reaches the same op through the
  implementation registry in `liger/src/liger_kernel/backends`.

## What it computes
`q` has shape (B, H_q, S, D) and `k` has shape (B, H_kv, S, D) (batch, heads, sequence positions, head dimension).
`cos` and `sin` have shape (S, W), (1, S, W) or (B, S, W); a 2-D `cos` / `sin` is treated as (1, S, W).

The rotary width is R = `rotary_dim` if it is given, otherwise R = min(W, D). Let h = R / 2. For batch b and
position t, let c_j = cos[b', t, j] and s_j = sin[b', t, j] for j < h, where b' = b if `cos` has a batch dimension
of size B and b' = 0 if it has size 1. For every head of q and of k, with x = that head's vector at (b, t):

    y[j]     = x[j] * c_j  -  x[j + h] * s_j        (0 <= j < h)
    y[j + h] = x[j + h] * c_j  +  x[j] * s_j        (0 <= j < h)
    y[i]     = x[i]                                 (R <= i < D: not rotated)

The same c, s are used for q and k. Only the first h entries of the last dimension of `cos` and `sin` are read.
In HuggingFace's layout (`cos = cat(freqs, freqs).cos()`, width W = R) the second half of the last dimension
repeats the first, so the result equals HuggingFace's `apply_rotary_pos_emb` (with partial rotary when R < D).
With `rotary_dim = R` given, `cos` / `sin` may instead have width W = R / 2 (the GPT-OSS layout).

## Arguments
| name | shape / type | dtype | domain | differentiable |
|---|---|---|---|---|
| `q` | tensor (B, H_q, S, D); B >= 1, H_q >= 1, S >= 1, D >= 2 | float32, float16 or bfloat16 | finite values; any strides (contiguous tensors, views with an offset, strided slices); elements must not overlap in memory | yes (when it requires grad) |
| `k` | tensor (B, H_kv, S, D) with q's B, S, D; H_kv >= 1 (need not equal H_q) | same dtype as `q` | as for `q` | yes (when it requires grad) |
| `cos` | tensor (S, W), (1, S, W) or (B, S, W) | float32 | finite values (typically cosines of angles); any strides | no (constant) |
| `sin` | same shape as `cos` | float32 | finite values (typically sines of angles); any strides | no (constant) |
| `rotary_dim` | int or None | - | None (default: R = min(W, D), which must then be even) or an even R with 2 <= R <= D and W >= R / 2 | - |

## Output
A tuple `(q_out, k_out)`: `q_out` has `q`'s shape, dtype and device, `k_out` has `k`'s. Arithmetic runs in the
dtype of `cos` / `sin` (float32), and results are stored in `q`'s / `k`'s dtype.

## Scope
In scope: every combination of argument values allowed by the table above: any B, H_q, H_kv, S, D, full (R = D)
and partial (R < D) rotation, all three `cos` / `sin` shapes and both widths, `q` and `k` each requiring grad or
not, and any upstream gradients for `q_out` and `k_out` (any finite values, contiguous or strided). The input
spec's single `upstream` is applied to each output at that output's shape, so an explicit `values` upstream needs
`q_out` and `k_out` to have the same shape (H_q == H_kv); with H_q != H_kv use `randn`, `ones`, `scalar` or `zeros`.
Out of scope (not exercised by this benchmark): `cos` / `sin` in float16 or bfloat16 (the kernel then computes in
that dtype; with bfloat16 the Triton CPU interpreter computes bfloat16-with-bfloat16 arithmetic incorrectly, at
every commit), float64 inputs, `q` and `k` with different dtypes, 4-D `cos` / `sin` and `unsqueeze_dim`,
`position_ids` (accepted and ignored by Liger), non-finite values, gradients with respect to `cos` / `sin`, double
backward, the other rotary ops (`liger_rotary_pos_emb_vision`, `ops/llama4_rope.py`, `ops/qwen2vl_mrope.py`), other
devices' implementations (`liger_kernel/ops/backends/_ascend`) and alternative implementations selected through
`LIGER_KERNEL_IMPL`.

## How gradients flow
`q_out` depends only on `q` and `k_out` only on `k`; the map is linear. With g the upstream gradient of `q_out`
(resp. `k_out`) at one head, (b, t):

    dx[j]     = g[j] * c_j  +  g[j + h] * s_j       (0 <= j < h)
    dx[j + h] = g[j + h] * c_j  -  g[j] * s_j       (0 <= j < h)
    dx[i]     = g[i]                                (R <= i < D)

`cos` and `sin` receive no gradient (`LigerRopeFunction.backward` returns None for them).
Side effects (intended behaviour): `LigerRopeFunction` may write the rotated values into the memory of the `q` and
`k` tensors it receives and return views of that memory, and its backward may likewise overwrite the incoming
gradient tensors. That is intended. Because entry.py hands the Function private copies, the caller's `q`, `k`,
`cos` and `sin` must be unchanged after a call.

## Reference (oracle)
`task/reference.py: reference(...)` has the same signature and output structure as `kernel(...)` and is plain
PyTorch, differentiable through autograd. Evaluated with float64 inputs, its outputs and its autograd gradients
with respect to `q` and `k` are the trusted ground truth.
