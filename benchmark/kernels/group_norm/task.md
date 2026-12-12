# Kernel `group_norm`: group normalization (Liger-Kernel)

Liger-Kernel's Triton group normalization with a per-channel affine transform (weight and bias). Tensors are on CPU
(Triton interpreter, `TRITON_INTERPRET=1`) or CUDA.

## Entry point and implementation
- `task/entry.py: kernel(X, W, B, num_channels, num_groups, eps=1e-6)` calls
  `liger_kernel.transformers.functional.liger_group_norm(X, W, B, num_channels, num_groups, eps)`, which calls the
  autograd function `LigerGroupNormFunction.apply(X, W, B, num_channels, num_groups, eps)` (imported through
  `liger_kernel.ops`; on CPU and CUDA it is the one in `ops/group_norm.py`).
- Source: `liger/src/liger_kernel/ops/group_norm.py` (Triton kernels `_group_norm_forward_kernel` and
  `_group_norm_backward_kernel`, host code `group_norm_forward` / `group_norm_backward`, and `LigerGroupNormFunction`,
  whose forward and backward are wrapped by `ensure_contiguous` from `liger/src/liger_kernel/ops/utils.py`), and
  `liger/src/liger_kernel/transformers/functional.py` (`liger_group_norm`).
- CPU interpreter only: before the first call, `entry.py` bridges two gaps of the Triton 3.9 interpreter so that the
  unchanged Liger source runs as compiled Triton would run it (see the comment in `entry.py`): Python-float kernel
  arguments are passed as fp32 scalars, and the op module's `rsqrt` (a libdevice function, which the interpreter does
  not implement) is pointed at `tl.math.rsqrt`. On CUDA nothing is patched.

## What it computes
X has shape (N, C, *) with C = `num_channels` and one or more trailing dimensions (e.g. (N, C, L), (N, C, H, W),
(N, C, D, H, W)). The C channels are split into G = `num_groups` consecutive groups of C/G channels. For sample n and
group g, let S_ng be the set of all elements X[n, c, ...] with channel c in group g (C/G channels times every trailing
position), and M = |S_ng| = (C/G) * prod(trailing dimensions):

    mu_ng   = (1/M) * sum_{x in S_ng} x
    var_ng  = (1/M) * sum_{x in S_ng} (x - mu_ng)^2              (biased variance)
    Y[n, c, ...] = (X[n, c, ...] - mu_ng) / sqrt(var_ng + eps) * W[c] + B[c]      (g = group of channel c)

This is `torch.nn.functional.group_norm(X, num_groups, W, B, eps)`.

## Arguments
| name | shape / type | dtype | domain | differentiable |
|---|---|---|---|---|
| `X` | tensor (N, C, *), N >= 1, C >= 1, at least one trailing dimension (X.dim() >= 3), every size >= 1 | float32 or float16 | any finite values; any strides (contiguous tensors, views, strided slices, offsets) | yes (when it requires grad) |
| `W` | tensor (C,) | X's dtype | any finite values; any stride | yes (when it requires grad) |
| `B` | tensor (C,) | X's dtype | any finite values; any stride | yes (when it requires grad) |
| `num_channels` | int | - | equal to X.shape[1] | - |
| `num_groups` | int | - | G >= 1 and C divisible by G | - |
| `eps` | float | - | eps > 0 (default 1e-6) | - |

The element budget N * C * prod(trailing dimensions) <= 262144 keeps every call fast on the CPU interpreter; any
shape allowed by the table within that budget is in scope.

## Output
`Y`, a tensor with X's shape, dtype and device. In scope only where the exact result (and, for the backward, the exact
gradients) are representable in that dtype.

## Scope
In scope: every combination of argument values allowed by the table above, with any subset of `X`, `W`, `B`
requiring grad, and any finite upstream gradient of X's shape (any strides).
Out of scope (not exercised by this benchmark):
- bfloat16 `X`: the Triton 3.9 CPU interpreter stores bfloat16 as raw 16-bit integers and computes
  bfloat16-with-bfloat16 arithmetic on those bit patterns incorrectly, and this op performs such arithmetic at every
  commit.
- `W`/`B` in a dtype other than X's (e.g. float32 parameters with a float16 `X`): the upstream gradient reaches the op
  in Y's dtype, already rounded, while the reference receives it unrounded, so float32 parameter gradients cannot be
  compared at float32 precision.
- 2-D inputs (N, C) (the module wrapper requires X.dim() >= 3), float64 inputs, non-finite values, double backward,
  the `nn.Module` wrapper `LigerGroupNorm`, and other implementations of the op (`liger_kernel/ops/backends`,
  implementations selected through `LIGER_KERNEL_IMPL`).

## How gradients flow
Gradients flow to `X`, `W` and `B` (each that requires grad). With upstream gradient dY (X's shape) they are the
gradients of `sum dY * Y`. With xhat = (x - mu_ng) / sqrt(var_ng + eps), rstd_ng = 1 / sqrt(var_ng + eps) and
g = dY * W[c] (per element):

    dB[c] = sum over n and trailing positions of dY[n, c, ...]
    dW[c] = sum over n and trailing positions of dY[n, c, ...] * xhat[n, c, ...]
    dX    = rstd_ng * ( g - mean_{S_ng}(g) - xhat * mean_{S_ng}(g * xhat) )    (means over the element's group)

`X.grad` has X's dtype; `W.grad` and `B.grad` have the parameters' dtype. Side effects: none; the op does not modify
`X`, `W`, `B` or the upstream gradient.

## Reference (oracle)
`task/reference.py: reference(...)` has the same signature and output as `kernel(...)` and is plain PyTorch,
differentiable through autograd. Evaluated with float64 inputs (every floating input cast to float64), its value and its
autograd gradients with respect to `X`, `W` and `B` are the trusted ground truth. `reference()` returns the inputs'
(promoted) floating dtype, so compare values, not dtypes. The comparison rule is in `oracle/tolerances.py`.
